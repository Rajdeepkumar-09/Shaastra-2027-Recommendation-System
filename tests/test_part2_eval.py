"""Unit tests for Phase 2.1 evaluation harness, CIs, leakage guards & graded_personas.json."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_part2 import (
    DEFAULT_NOW_ISO,
    GRADED_PERSONAS_PATH,
    _score_slice_a_all_items_loo,
    bootstrap_ci,
    paired_bootstrap_pvalue,
)
from src.config import IST, Settings
from src.models.build_cf import compute_cf_and_stats
from src.models.embedder import l2_normalize
from src.models.retriever import SemanticRetriever
from src.ranking.constraints import evaluate_item
from src.schemas.api import HomeRecommendRequest
from src.schemas.catalog import CatalogItem
from src.schemas.common import RegistrationStatus, Vertical


class _TinyEmbedder:
    dimension = 3

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 3), dtype=np.float32)
        for i, t in enumerate(texts):
            low = t.lower()
            if "ai" in low:
                out[i, 0] += 1.0
            if "bio" in low:
                out[i, 1] += 1.0
            if "cad" in low:
                out[i, 2] += 1.0
            if float(np.linalg.norm(out[i])) == 0.0:
                out[i] = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        return l2_normalize(out)


def test_accuracy_profile_config_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ACCURACY_PROFILE", raising=False)
    monkeypatch.delenv("MAX_USE_CROSS_ENCODER", raising=False)
    default_cfg = Settings()
    assert default_cfg.accuracy_profile == "max"
    assert default_cfg.max_use_cross_encoder is True
    monkeypatch.setenv("ACCURACY_PROFILE", "fast")
    monkeypatch.setenv("MAX_USE_CROSS_ENCODER", "false")
    fast_cfg = Settings()
    assert fast_cfg.accuracy_profile == "fast"
    assert fast_cfg.max_use_cross_encoder is False
    monkeypatch.setenv("ACCURACY_PROFILE", "max")
    assert Settings().accuracy_profile == "max"
    monkeypatch.setenv("ACCURACY_PROFILE", "invalid_mode")
    with pytest.raises(Exception):
        Settings()


def test_bootstrap_ci_and_paired_pvalue_determinism() -> None:
    vals = [0.0, 0.5, 1.0, 0.8, 0.3, 0.6, 0.9, 0.2, 0.7, 0.4]
    ci1 = bootstrap_ci(vals, n_samples=1000, seed=42)
    ci2 = bootstrap_ci(vals, n_samples=1000, seed=42)
    assert ci1 == ci2
    assert ci1["ci_low"] <= ci1["mean"] <= ci1["ci_high"]

    p1 = paired_bootstrap_pvalue(vals, [v * 0.5 for v in vals], n_samples=1000, seed=42)
    p2 = paired_bootstrap_pvalue(vals, [v * 0.5 for v in vals], n_samples=1000, seed=42)
    assert p1 == p2
    assert 0.0 < p1 <= 1.0
    assert paired_bootstrap_pvalue(vals, vals, n_samples=1000, seed=42) == 1.0


def test_zero_leakage_all_items_loo_and_zero_pii_output() -> None:
    now = datetime.fromisoformat(DEFAULT_NOW_ISO)
    catalog = [
        CatalogItem(item_id="ws-ai", vertical=Vertical.WORKSHOP, title="AI Workshop", category="ARTIFICIAL INTELLIGENCE"),
        CatalogItem(item_id="ws-bio", vertical=Vertical.WORKSHOP, title="Bio Workshop", category="AI & BIOTECHNOLOGIES"),
        CatalogItem(item_id="ws-cad", vertical=Vertical.WORKSHOP, title="CAD Workshop", category="DESIGN ENGINEERING"),
        CatalogItem(
            item_id="ws-closed",
            vertical=Vertical.WORKSHOP,
            title="Closed 3D Workshop",
            category="DESIGN ENGINEERING",
            registration_status=RegistrationStatus.CLOSED,
            is_active=False,
        ),
    ]
    retriever = SemanticRetriever.from_catalog(catalog, _TinyEmbedder())
    # Only user 'secret_u1' ever interacted with ws-bio, so dropping (secret_u1, ws-bio) MUST leave ws-bio with 0 confirmed users!
    df = pd.DataFrame(
        [
            {"user_id": "secret_u1", "item_id": "ws-ai", "weight": 10.0, "is_confirmed_ownership": True, "source_table": "WorkshopPurchaseItem", "timestamp_iso": "2026-12-10T10:00:00+05:30"},
            {"user_id": "secret_u1", "item_id": "ws-bio", "weight": 10.0, "is_confirmed_ownership": True, "source_table": "WorkshopPurchaseItem", "timestamp_iso": "2026-12-10T10:00:00+05:30"},
            {"user_id": "secret_u1", "item_id": "ws-closed", "weight": 10.0, "is_confirmed_ownership": True, "source_table": "WorkshopPurchaseItem", "timestamp_iso": "2026-12-10T10:00:00+05:30"},
            {"user_id": "secret_u2", "item_id": "ws-ai", "weight": 10.0, "is_confirmed_ownership": True, "source_table": "UnstopRegistration", "timestamp_iso": "2026-12-11T10:00:00+05:30"},
            {"user_id": "secret_u2", "item_id": "ws-cad", "weight": 10.0, "is_confirmed_ownership": True, "source_table": "UnstopRegistration", "timestamp_iso": "2026-12-11T10:00:00+05:30"},
        ]
    )

    # Confirm explicit removal leaves zero trace of (secret_u1, ws-bio)
    dropped = df[~((df["user_id"] == "secret_u1") & (df["item_id"] == "ws-bio"))]
    co, st, _ = compute_cf_and_stats(dropped, now=now)
    assert "ws-bio" not in st
    assert "ws-bio" not in co

    slice_a, misses = _score_slice_a_all_items_loo(catalog, retriever, df, now=now, n_bootstrap=200, seed=42)
    assert slice_a["evaluated_users"] == 2
    # secret_u1 has 2 OPEN targets (ws-ai, ws-bio; ws-closed skipped as target but kept as seed), secret_u2 has 2 -> 4 total pairs
    assert slice_a["evaluated_user_item_pairs"] == 4

    # Zero PII check on serialized output
    blob = json.dumps({"slice_a": slice_a, "misses": misses})
    assert "secret_u1" not in blob
    assert "secret_u2" not in blob
    assert "user_id" not in blob
    assert "email_hash" not in blob
    assert "shaastra_id_hash" not in blob


def test_graded_personas_schema_and_catalog_validity() -> None:
    catalog_path = Path("data/processed/unified_catalog.json")
    if not catalog_path.exists():
        pytest.skip("unified_catalog.json not built")

    raw_cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    cat_by_id = {r["item_id"]: CatalogItem.model_validate(r) for r in raw_cat}
    now = datetime.fromisoformat(DEFAULT_NOW_ISO)

    personas = json.loads(GRADED_PERSONAS_PATH.read_text(encoding="utf-8"))
    assert 25 <= len(personas) <= 30

    seen_ids: set[str] = set()
    for p in personas:
        pid = p["persona_id"]
        assert pid not in seen_ids
        seen_ids.add(pid)
        req = HomeRecommendRequest.model_validate(p["request"])

        for field_name, expected_vertical in (
            ("workshop_grades", Vertical.WORKSHOP),
            ("event_grades", Vertical.EVENT),
            ("ioh_grades", Vertical.IOH),
        ):
            grades = p.get(field_name, {})
            for item_id, grade in grades.items():
                assert grade in (0, 1, 2, 3), f"Invalid grade {grade} in {pid}.{field_name}"
                assert item_id in cat_by_id, f"Unknown item_id {item_id} in {pid}.{field_name}"
                item = cat_by_id[item_id]
                assert item.vertical == expected_vertical, f"Wrong vertical for {item_id} in {pid}"
                assert item.vertical != Vertical.PASSPORT
                if grade > 0:
                    assert item.registration_status != RegistrationStatus.CLOSED, f"CLOSED positive {item_id} in {pid}"
                    assert item.is_active is True
                    if item.registration_deadline_iso is not None and not item.spectator_open:
                        dl = datetime.fromisoformat(item.registration_deadline_iso)
                        if dl.tzinfo is None:
                            dl = dl.replace(tzinfo=IST)
                        assert dl > now, f"Expired positive {item_id} in {pid}"
                    if req.role.value in {"college_student", "industry"}:
                        assert item.audience.value != "school", f"School item positively graded for {req.role} in {pid}"
                    if req.attending_days:
                        ev = evaluate_item(
                            item,
                            role=req.role,
                            registered_item_ids=set(),
                            cart_or_pending_ids=set(),
                            confirmed_intervals=[],
                            catalog_by_id=cat_by_id,
                            attending_days=set(req.attending_days),
                            now=now,
                        )
                        assert ev.allowed, (
                            f"Positive item {item_id} ({item.title}) fails attending_days {req.attending_days} "
                            f"in {pid}: {ev.reject_reason}"
                        )
