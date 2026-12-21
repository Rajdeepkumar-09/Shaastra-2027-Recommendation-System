"""Strict allowlist CLI anonymizer for Shaastra 2027 production exports.

Reads a `.zip` archive (without extracting raw PII to disk) or a local directory
of raw CSVs, hashes join keys (`email`, `shaastraID`, and `WorkshopPurchase.id`),
enforces a STRICT per-table column allowlist (default-deny: drops every column
not explicitly listed), applies regex email/phone redaction on kept text columns,
skips unused operational and `*Sequence` tables, and refuses to run if
`ANONYMIZE_SALT` is empty or matches common placeholder values.

Usage:
    python -m src.etl.anonymize --input prod_data_export.zip --output data/anonymized/
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import os
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import settings

EMAIL_HASH_COL = "email_hash"
SHAASTRA_ID_HASH_COL = "shaastra_id_hash"
PURCHASE_ID_HASH_COL = "purchase_id_hash"

# Placeholder salts that must be rejected to avoid weak/deterministic hashing
INVALID_SALT_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        "change-me-locally",
        "pick-a-long-random-secret-here",
        "changeme",
        "placeholder",
        "your-salt-here",
        "secret",
    }
)

# Unused operational tables to skip entirely (lowercased compact stem)
SKIP_TABLE_STEMS: frozenset[str] = frozenset(
    {
        "accommodationguest",
        "accommodationstay",
        "socialcampaignregistration",
    }
)

# Canonical output filenames for known tables
CATALOG_TABLE_STEMS: dict[str, str] = {
    "masterevents": "MasterEvents.csv",
    "labs": "labs.csv",
}

USER_DATA_TABLE_STEMS: dict[str, str] = {
    "user": "User.csv",
    "workshoppurchase": "WorkshopPurchase.csv",
    "workshoppurchaseitem": "WorkshopPurchaseItem.csv",
    "passport": "Passport.csv",
    "accommodation": "Accommodation.csv",
    "unstopregistration": "UnstopRegistration.csv",
    "iohreg": "IOHReg.csv",
}

# STRICT per-table column allowlist (default-deny: any column not listed is DROPPED)
TABLE_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "MasterEvents.csv": (
        "eventID",
        "eventCategory",
        "name",
        "location",
        "description",
        "image",
        "session1Timings",
        "session2Timings",
        "actualPrice",
        "contentDocumentUrl",
        "registrationLink",
        "description2",
        "eventDate",
        "originalPrice",
        "domain",
        "locationLink",
        "registrationStatus",
        "scheduleDate",
        "showCategory",
        "showDays",
    ),
    "labs.csv": (
        "id",
        "labName",
        "department",
        "building",
        "floor",
        "room",
        "startTime",
        "startMeridiem",
        "endTime",
        "endMeridiem",
        "startTime2",
        "startMeridiem2",
        "endTime2",
        "endMeridiem2",
        "capacity",
        "gmapLink",
        "description",
        "image",
        "createdAt",
        "updatedAt",
        "crowdLevel",
        "crowdUpdatedAt",
        "latitude",
        "longitude",
        "departmentWebsite",
    ),
    "User.csv": (
        "shaastra_id_hash",
        "email_hash",
        "role",
        "isIITM",
        "type",
        "class",
        "course",
        "specialization",
        "yearOfGraduation",
        "profession",
        "referralSource",
        "schoolClass",
        "createdAt",
        "updatedAt",
    ),
    "WorkshopPurchase.csv": (
        "purchase_id_hash",
        "shaastra_id_hash",
        "combo",
        "amount",
        "paymentState",
        "paid",
        "createdAt",
        "updatedAt",
    ),
    "WorkshopPurchaseItem.csv": (
        "purchase_id_hash",
        "eventID",
    ),
    "Passport.csv": (
        "shaastra_id_hash",
        "passportType",
        "passportGroup",
        "amount",
        "paymentState",
        "paid",
        "onlinePurchase",
        "createdAt",
        "updatedAt",
    ),
    "Accommodation.csv": (
        "shaastra_id_hash",
        "email_hash",
        "arrivalDate",
        "departureDate",
        "eventName",
        "amount",
        "couponCode",
        "couponDiscountPercent",
        "paid",
        "paymentState",
        "accommodationDates",
        "numberOfPeople",
        "createdAt",
        "updatedAt",
    ),
    "UnstopRegistration.csv": (
        "email_hash",
        "eventID",
        "importedAt",
    ),
    "IOHReg.csv": (
        "email_hash",
        "verificationStatus",
        "isPresent",
        "registeredAt",
        "verifiedAt",
        "isPersonWithDisability",
        "selectedSlot",
        "registerType",
        "individualCategory",
        "companySector",
        "departmentName",
        "otherProfession",
        "groupType",
        "adultCount",
        "childCount",
        "instituteCategory",
        "studentCount",
        "teacherCount",
    ),
}

# Raw source column names mapped to hashed join keys (case-insensitive compact match)
EMAIL_KEY_COLS: frozenset[str] = frozenset(
    {"email", "emailid", "useremail", "registeredemail"}
)
SHAASTRA_ID_KEY_COLS: frozenset[str] = frozenset(
    {"shaastraid", "shaastra"}
)
PURCHASE_ID_KEY_COLS: frozenset[str] = frozenset(
    {"purchaseid", "workshoppurchaseid"}
)

EMAIL_VALUE_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_VALUE_RE = re.compile(r"(?<!\w)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\w)")


@dataclass
class TableReport:
    """PII-free summary of how a single CSV table was processed."""

    table_name: str
    action: str  # "anonymized" | "copied_catalog" | "skipped"
    rows: int = 0
    kept_columns: list[str] | None = None
    dropped_columns: list[str] | None = None
    redacted_cells: int = 0
    reason: str = ""


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.strip().lower())


def validate_salt(salt: str | None) -> str:
    """Refuse to run if ANONYMIZE_SALT is empty or matches a common placeholder."""
    if salt is None or not str(salt).strip():
        raise ValueError(
            "ANONYMIZE_SALT is empty. Set a strong random local secret before running anonymize.py."
        )
    cleaned = str(salt).strip()
    if cleaned.lower() in INVALID_SALT_PLACEHOLDERS:
        raise ValueError(
            f"ANONYMIZE_SALT matches a placeholder value ({cleaned!r}). "
            "Set a strong random local secret before running anonymize.py."
        )
    return cleaned


def hmac_hash(value: object, salt: str) -> str:
    """Deterministically HMAC-SHA256 hash a lowercase-trimmed identifier."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""
    normalized = str(value).strip().lower()
    if not normalized or normalized in {"nan", "null", "none"}:
        return ""
    return hmac.new(
        salt.encode("utf-8"),
        normalized.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def should_skip_table(stem: str) -> bool:
    """Return True for unused operational tables and *Sequence tables."""
    norm = _norm_col(stem)
    return norm in SKIP_TABLE_STEMS or norm.endswith("sequence")


def _sanitize_text_column_leak(series: pd.Series) -> tuple[pd.Series, int]:
    """Redact any email or 10-digit phone number substrings in a kept text column."""
    leak_count = 0

    def _clean(val: object) -> object:
        nonlocal leak_count
        if not isinstance(val, str) or not val:
            return val
        new_val = EMAIL_VALUE_RE.sub("[REDACTED_EMAIL]", val)
        new_val = PHONE_VALUE_RE.sub("[REDACTED_PHONE]", new_val)
        if new_val != val:
            leak_count += 1
        return new_val

    if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
        cleaned = series.map(_clean)
        return cleaned, leak_count
    return series, 0


def anonymize_dataframe(
    df: pd.DataFrame,
    table_name: str,
    salt: str,
    *,
    is_catalog: bool,
) -> tuple[pd.DataFrame, list[str], list[str], int]:
    """Anonymize a DataFrame using a strict per-table column allowlist.

    1. Derives hashed join keys (`email_hash`, `shaastra_id_hash`, `purchase_id_hash`)
       only when permitted by the table's allowlist.
    2. Drops EVERY column not explicitly listed in `TABLE_ALLOWLIST[table_name]`.
    3. Applies regex email/phone redaction across all kept non-hash text columns.

    Returns `(anonymized_df, kept_columns, dropped_columns, redacted_cell_count)`.
    """
    if table_name not in TABLE_ALLOWLIST:
        raise ValueError(f"No allowlist defined for table: {table_name!r}")

    allowlist = TABLE_ALLOWLIST[table_name]
    allow_set = set(allowlist)
    allow_lower_map = {col.lower(): col for col in allowlist}
    norm_stem = _norm_col(Path(table_name).stem)

    staged: dict[str, pd.Series] = {}
    dropped_cols: list[str] = []
    redacted_cells = 0

    hash_derived_cols: set[str] = {
        EMAIL_HASH_COL,
        SHAASTRA_ID_HASH_COL,
        PURCHASE_ID_HASH_COL,
    }

    for col in df.columns:
        compact = _norm_col(col)
        col_lower = col.strip().lower()

        # 1. Join-key hashing on non-catalog tables (only retained if in allowlist)
        if not is_catalog:
            if compact in EMAIL_KEY_COLS:
                if EMAIL_HASH_COL in allow_set and EMAIL_HASH_COL not in staged:
                    staged[EMAIL_HASH_COL] = df[col].map(lambda v: hmac_hash(v, salt))
                dropped_cols.append(col)
                continue

            if compact in SHAASTRA_ID_KEY_COLS:
                if SHAASTRA_ID_HASH_COL in allow_set and SHAASTRA_ID_HASH_COL not in staged:
                    staged[SHAASTRA_ID_HASH_COL] = df[col].map(lambda v: hmac_hash(v, salt))
                dropped_cols.append(col)
                continue

            if (norm_stem == "workshoppurchase" and compact == "id") or (
                norm_stem == "workshoppurchaseitem" and compact in PURCHASE_ID_KEY_COLS
            ):
                if PURCHASE_ID_HASH_COL in allow_set and PURCHASE_ID_HASH_COL not in staged:
                    staged[PURCHASE_ID_HASH_COL] = df[col].map(lambda v: hmac_hash(v, salt))
                dropped_cols.append(col)
                continue

        # 2. Strict allowlist check (exact match, or case-insensitive match mapped to canonical name)
        canonical = col if col in allow_set else allow_lower_map.get(col_lower)
        if canonical is None:
            dropped_cols.append(col)
            continue

        # Avoid raw pre-hashed column colliding with freshly hashed key column
        if not is_catalog and canonical in hash_derived_cols:
            staged[canonical] = df[col]
            continue

        # 3. Apply regex email/phone redaction on kept text columns
        series, col_redactions = _sanitize_text_column_leak(df[col])
        redacted_cells += col_redactions
        staged[canonical] = series

    # Emit kept columns in deterministic allowlist order
    kept_cols = [c for c in allowlist if c in staged]
    out = pd.DataFrame({c: staged[c] for c in kept_cols}, index=df.index)
    return out, kept_cols, dropped_cols, redacted_cells


def _iter_csv_sources(input_path: Path) -> list[tuple[str, io.BytesIO]]:
    """Load CSV byte streams from a zip archive or directory without extracting raw PII."""
    sources: list[tuple[str, io.BytesIO]] = []
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(input_path, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                if info.is_dir():
                    continue
                if "__MACOSX" in info.filename or Path(info.filename).name.startswith("._"):
                    continue
                if not info.filename.lower().endswith(".csv"):
                    continue
                sources.append((Path(info.filename).name, io.BytesIO(zf.read(info.filename))))
    elif input_path.is_dir():
        for csv_path in sorted(input_path.rglob("*.csv")):
            sources.append((csv_path.name, io.BytesIO(csv_path.read_bytes())))
    else:
        raise FileNotFoundError(f"Input path must be a .zip file or directory: {input_path}")
    return sources


def run_anonymization(
    input_path: Path,
    output_dir: Path,
    salt: str,
) -> list[TableReport]:
    """Run strict allowlist anonymization on all supported tables in `input_path`."""
    validated_salt = validate_salt(salt)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[TableReport] = []

    for filename, buf in _iter_csv_sources(input_path):
        stem = Path(filename).stem
        norm_stem = _norm_col(stem)

        if should_skip_table(stem):
            reports.append(
                TableReport(
                    table_name=filename,
                    action="skipped",
                    reason="unused operational or sequence table",
                )
            )
            continue

        if norm_stem in CATALOG_TABLE_STEMS:
            out_name = CATALOG_TABLE_STEMS[norm_stem]
            is_catalog = True
            action = "copied_catalog"
        elif norm_stem in USER_DATA_TABLE_STEMS:
            out_name = USER_DATA_TABLE_STEMS[norm_stem]
            is_catalog = False
            action = "anonymized"
        else:
            reports.append(
                TableReport(
                    table_name=filename,
                    action="skipped",
                    reason="unrecognized table (fail-closed)",
                )
            )
            continue

        df = pd.read_csv(buf, dtype=str, keep_default_na=False)
        anon_df, kept_cols, dropped_cols, redacted_cells = anonymize_dataframe(
            df,
            table_name=out_name,
            salt=validated_salt,
            is_catalog=is_catalog,
        )
        anon_df.to_csv(output_dir / out_name, index=False)
        reports.append(
            TableReport(
                table_name=out_name,
                action=action,
                rows=len(anon_df),
                kept_columns=kept_cols,
                dropped_columns=dropped_cols,
                redacted_cells=redacted_cells,
            )
        )

    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Strict allowlist anonymizer: drop all non-allowlisted columns, hash "
            "email/shaastraID/purchaseId, and redact leaked email/phone strings."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to prod_data_export.zip or directory of raw CSVs.",
    )
    parser.add_argument(
        "--output",
        default=Path("data/anonymized"),
        type=Path,
        help="Output directory for anonymized CSVs (default: data/anonymized).",
    )
    parser.add_argument(
        "--salt",
        default=None,
        help="Optional HMAC-SHA256 salt override (defaults to ANONYMIZE_SALT env var).",
    )
    args = parser.parse_args(argv)

    salt = args.salt if args.salt is not None else (os.environ.get("ANONYMIZE_SALT") or settings.anonymize_salt)
    try:
        reports = run_anonymization(args.input, args.output, salt)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Anonymization complete -> {args.output}")
    for rep in reports:
        if rep.action == "skipped":
            print(f"  [SKIP] {rep.table_name} ({rep.reason})")
        else:
            dropped = ", ".join(rep.dropped_columns or []) or "(none)"
            kept = ", ".join(rep.kept_columns or []) or "(none)"
            print(
                f"  [{rep.action.upper()}] {rep.table_name} ({rep.rows} rows, "
                f"redacted_cells={rep.redacted_cells}) | kept=[{kept}] | dropped=[{dropped}]"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
