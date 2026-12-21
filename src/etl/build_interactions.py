"""Build unified weighted interactions & user profiles from anonymized CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PASSPORT_TIERS, SIGNAL_WEIGHTS
from src.schemas.common import (
    ComboEnum,
    EventType,
    GroupType,
    IndividualCategory,
    PassportType,
    PaymentState,
    RegisterType,
    SelectedSlot,
    UserClass,
    map_user_class_to_role,
    parse_pg_bool_optional,
)
from src.schemas.events import InteractionRecord, UserProfile


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and val != val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in {"nan", "null", "none"} else s


def _parse_enum_opt(enum_cls: type, val: Any, *, lower: bool = False, upper: bool = False) -> Any:
    s = _clean_str(val)
    if not s:
        return None
    if lower:
        s = s.lower()
    elif upper:
        s = s.upper()
    try:
        return enum_cls(s)
    except ValueError:
        return None


def _build_email_to_user_id_map(input_dir: Path) -> dict[str, str]:
    """Build email_hash -> shaastra_id_hash lookup from anonymized User.csv."""
    user_path = input_dir / "User.csv"
    if not user_path.exists():
        return {}
    df = pd.read_csv(user_path, dtype=str, keep_default_na=False)
    mapping: dict[str, str] = {}
    if "email_hash" in df.columns and "shaastra_id_hash" in df.columns:
        for _, row in df.iterrows():
            eh = _clean_str(row.get("email_hash"))
            sh = _clean_str(row.get("shaastra_id_hash"))
            if eh and sh:
                mapping[eh] = sh
    return mapping


def _parse_accommodation_dates(raw: str) -> list[str]:
    if not raw:
        return []
    return sorted({part.strip() for part in raw.split(",") if part.strip()})


def build_interactions(input_dir: Path) -> list[InteractionRecord]:
    """Combine paid WorkshopPurchaseItem, UnstopRegistration, Passport, and PENDING signals.

    Join rules (AGENTS.md):
    - WorkshopPurchase & Passport join to User via `shaastra_id_hash`.
    - UnstopRegistration joins to User via `email_hash`.
    - PENDING rows are preserved as weight-5.0 `add_to_cart` signals (`is_confirmed_ownership=False`).
    """
    records: list[InteractionRecord] = []
    email_to_user = _build_email_to_user_id_map(input_dir)

    # 1. WorkshopPurchase + WorkshopPurchaseItem
    wp_path = input_dir / "WorkshopPurchase.csv"
    wpi_path = input_dir / "WorkshopPurchaseItem.csv"
    if wp_path.exists() and wpi_path.exists():
        wp_df = pd.read_csv(wp_path, dtype=str, keep_default_na=False)
        wpi_df = pd.read_csv(wpi_path, dtype=str, keep_default_na=False)

        purchase_meta: dict[str, dict[str, Any]] = {}
        for _, row in wp_df.iterrows():
            pid = _clean_str(row.get("purchase_id_hash") or row.get("id"))
            if not pid:
                continue
            paid = parse_pg_bool_optional(row.get("paid"), default=False)
            pstate = _parse_enum_opt(PaymentState, row.get("paymentState"), upper=True)
            combo = _parse_enum_opt(ComboEnum, row.get("combo"), upper=True)
            user_id = _clean_str(row.get("shaastra_id_hash")) or _clean_str(row.get("email_hash"))
            ts = _clean_str(row.get("updatedAt") or row.get("createdAt")) or None
            purchase_meta[pid] = {
                "user_id": user_id,
                "paid": paid,
                "payment_state": pstate,
                "combo": combo,
                "timestamp_iso": ts,
            }

        for _, item_row in wpi_df.iterrows():
            pid = _clean_str(
                item_row.get("purchase_id_hash")
                or item_row.get("purchaseId")
                or item_row.get("workshopPurchaseId")
            )
            event_id = _clean_str(item_row.get("eventID") or item_row.get("workshopId"))
            if not pid or not event_id:
                continue
            meta = purchase_meta.get(pid)
            if not meta or not meta["user_id"]:
                continue

            is_success = meta["paid"] or meta["payment_state"] == PaymentState.SUCCESS
            if is_success:
                records.append(
                    InteractionRecord(
                        user_id=meta["user_id"],
                        item_id=event_id,
                        event_type=EventType.PURCHASE,
                        weight=SIGNAL_WEIGHTS["purchase"],
                        is_confirmed_ownership=True,
                        source_table="WorkshopPurchaseItem",
                        payment_state=PaymentState.SUCCESS,
                        combo=meta["combo"],
                        timestamp_iso=meta["timestamp_iso"],
                    )
                )
            elif meta["payment_state"] == PaymentState.PENDING:
                records.append(
                    InteractionRecord(
                        user_id=meta["user_id"],
                        item_id=event_id,
                        event_type=EventType.ADD_TO_CART,
                        weight=SIGNAL_WEIGHTS["add_to_cart"],
                        is_confirmed_ownership=False,
                        source_table="WorkshopPurchaseItem",
                        payment_state=PaymentState.PENDING,
                        combo=meta["combo"],
                        timestamp_iso=meta["timestamp_iso"],
                    )
                )

    # 2. UnstopRegistration (matched via hashed lowercase email)
    unstop_path = input_dir / "UnstopRegistration.csv"
    if unstop_path.exists():
        unstop_df = pd.read_csv(unstop_path, dtype=str, keep_default_na=False)
        for _, row in unstop_df.iterrows():
            email_hash = _clean_str(row.get("email_hash"))
            user_id = email_to_user.get(email_hash, email_hash)
            item_id = _clean_str(row.get("eventID") or row.get("workshopId"))
            if not user_id or not item_id:
                continue
            records.append(
                InteractionRecord(
                    user_id=user_id,
                    item_id=item_id,
                    event_type=EventType.REGISTER,
                    weight=SIGNAL_WEIGHTS["register"],
                    is_confirmed_ownership=True,
                    source_table="UnstopRegistration",
                    timestamp_iso=_clean_str(row.get("createdAt")) or None,
                )
            )

    # 3. Passport (paid == 't' -> confirmed ownership; PENDING -> weight-5 add_to_cart nudge)
    passport_path = input_dir / "Passport.csv"
    if passport_path.exists():
        pass_df = pd.read_csv(passport_path, dtype=str, keep_default_na=False)
        for _, row in pass_df.iterrows():
            user_id = _clean_str(row.get("shaastra_id_hash"))
            ptype = _parse_enum_opt(PassportType, row.get("passportType"), upper=True)
            if not user_id or ptype is None:
                continue
            tier_item_id = str(PASSPORT_TIERS[ptype.value]["item_id"])
            paid = parse_pg_bool_optional(row.get("paid"), default=False)
            pstate = _parse_enum_opt(PaymentState, row.get("paymentState"), upper=True)
            ts = _clean_str(row.get("updatedAt") or row.get("createdAt")) or None

            if paid or pstate == PaymentState.SUCCESS:
                records.append(
                    InteractionRecord(
                        user_id=user_id,
                        item_id=tier_item_id,
                        event_type=EventType.PURCHASE,
                        weight=SIGNAL_WEIGHTS["purchase"],
                        is_confirmed_ownership=True,
                        source_table="Passport",
                        payment_state=PaymentState.SUCCESS,
                        passport_type=ptype,
                        timestamp_iso=ts,
                    )
                )
            elif pstate == PaymentState.PENDING:
                records.append(
                    InteractionRecord(
                        user_id=user_id,
                        item_id=tier_item_id,
                        event_type=EventType.ADD_TO_CART,
                        weight=SIGNAL_WEIGHTS["add_to_cart"],
                        is_confirmed_ownership=False,
                        source_table="Passport",
                        payment_state=PaymentState.PENDING,
                        passport_type=ptype,
                        timestamp_iso=ts,
                    )
                )

    return records


def build_user_profiles(input_dir: Path) -> dict[str, UserProfile]:
    """Assemble anonymized UserProfile objects using correct join keys."""
    profiles: dict[str, UserProfile] = {}
    email_to_user: dict[str, str] = {}

    user_path = input_dir / "User.csv"
    if user_path.exists():
        df = pd.read_csv(user_path, dtype=str, keep_default_na=False)
        for _, row in df.iterrows():
            sid = _clean_str(row.get("shaastra_id_hash"))
            eh = _clean_str(row.get("email_hash")) or None
            if not sid:
                continue
            uclass = _parse_enum_opt(UserClass, row.get("class"), upper=True)
            profiles[sid] = UserProfile(
                user_id=sid,
                email_hash=eh,
                user_class=uclass,
                role=map_user_class_to_role(uclass),
                course=_clean_str(row.get("course")) or None,
                specialization=_clean_str(row.get("specialization")) or None,
                profession=_clean_str(row.get("profession")) or None,
                is_iitm=parse_pg_bool_optional(row.get("isIITM"), default=False),
            )
            if eh:
                email_to_user[eh] = sid

    # Accommodation.csv -> attending_days (paid == 't')
    acc_path = input_dir / "Accommodation.csv"
    if acc_path.exists():
        acc_df = pd.read_csv(acc_path, dtype=str, keep_default_na=False)
        for _, row in acc_df.iterrows():
            sid = _clean_str(row.get("shaastra_id_hash"))
            if sid not in profiles:
                continue
            if parse_pg_bool_optional(row.get("paid"), default=False):
                dates = _parse_accommodation_dates(_clean_str(row.get("accommodationDates")))
                merged = sorted(set(profiles[sid].attending_days) | set(dates))
                profiles[sid].attending_days = merged

    # IOHReg.csv -> join via email_hash ONLY (never userId)
    ioh_path = input_dir / "IOHReg.csv"
    if ioh_path.exists():
        ioh_df = pd.read_csv(ioh_path, dtype=str, keep_default_na=False)
        for _, row in ioh_df.iterrows():
            eh = _clean_str(row.get("email_hash"))
            sid = email_to_user.get(eh)
            if not sid or sid not in profiles:
                continue
            slot = _parse_enum_opt(SelectedSlot, row.get("selectedSlot"), lower=True)
            if slot is not None:
                profiles[sid].ioh_selected_slot = slot
            if parse_pg_bool_optional(row.get("isPersonWithDisability"), default=False):
                profiles[sid].is_person_with_disability = True
            profiles[sid].ioh_register_type = _parse_enum_opt(
                RegisterType, row.get("registerType"), upper=True
            )
            profiles[sid].ioh_individual_category = _parse_enum_opt(
                IndividualCategory, row.get("individualCategory"), upper=True
            )
            profiles[sid].ioh_group_type = _parse_enum_opt(
                GroupType, row.get("groupType"), upper=True
            )

    # Fold interaction records into confirmed/pending ownership state
    for rec in build_interactions(input_dir):
        profile = profiles.get(rec.user_id)
        if profile is None:
            continue
        if rec.source_table == "Passport" and rec.passport_type is not None:
            rank = int(PASSPORT_TIERS[rec.passport_type.value]["tier_rank"])
            if rec.is_confirmed_ownership:
                profile.passport_tier_rank = max(profile.passport_tier_rank, rank)
            elif rec.payment_state == PaymentState.PENDING and profile.passport_tier_rank == 0:
                profile.pending_passport_type = rec.passport_type
        elif rec.source_table in {"WorkshopPurchaseItem", "UnstopRegistration"}:
            if rec.is_confirmed_ownership:
                if rec.item_id not in profile.registered_item_ids:
                    profile.registered_item_ids.append(rec.item_id)
                # Never treat an already-confirmed item as an active PENDING cart item
                if rec.item_id in profile.pending_workshop_ids:
                    profile.pending_workshop_ids.remove(rec.item_id)
            elif (
                rec.payment_state == PaymentState.PENDING
                and rec.item_id not in profile.registered_item_ids
                and rec.item_id not in profile.pending_workshop_ids
            ):
                profile.pending_workshop_ids.append(rec.item_id)

    # Final pass: guarantee confirmed passports clear pending_passport_type
    for profile in profiles.values():
        if profile.passport_tier_rank > 0:
            profile.pending_passport_type = None
        confirmed = set(profile.registered_item_ids)
        profile.pending_workshop_ids = [
            iid for iid in profile.pending_workshop_ids if iid not in confirmed
        ]

    return profiles


def interactions_to_dataframe(records: list[InteractionRecord]) -> pd.DataFrame:
    """Convert validated InteractionRecord objects to a pandas DataFrame."""
    if not records:
        return pd.DataFrame(
            columns=[
                "user_id",
                "item_id",
                "event_type",
                "weight",
                "is_confirmed_ownership",
                "source_table",
                "payment_state",
                "combo",
                "passport_type",
                "timestamp_iso",
            ]
        )
    return pd.DataFrame([r.model_dump(mode="json") for r in records])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build interactions.parquet from anonymized CSVs.")
    parser.add_argument("--input", type=Path, default=Path("data/anonymized"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/interactions.parquet"))
    args = parser.parse_args(argv)

    records = build_interactions(args.input)
    df = interactions_to_dataframe(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(f"Built {len(df)} interaction records -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
