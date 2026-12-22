"""Smoothed demographic priors P(workshop | branch) & P(workshop | branch, year_tier) (Phase 2.4).

SECURITY INVARIANT:
  Stores ONLY canonical branch names, year tiers, catalog item_ids, and aggregate
  smoothed probabilities — NEVER stores or prints user IDs, hashes, or PII.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import pandas as pd

from src.etl.normalize_profile import normalize_user_profile
from src.etl.taxonomy import CanonicalBranch, DifficultyLevel, YearTier

# Heuristic mapping of (YearTier, DifficultyLevel) -> match score in {0.0, 0.5, 1.0}
_YEAR_DIFFICULTY_TABLE: dict[tuple[str, str], float] = {
    (YearTier.SCHOOL.value, DifficultyLevel.BEGINNER.value): 1.0,
    (YearTier.SCHOOL.value, DifficultyLevel.INTERMEDIATE.value): 0.5,
    (YearTier.SCHOOL.value, DifficultyLevel.ADVANCED.value): 0.0,
    (YearTier.UG_JUNIOR.value, DifficultyLevel.BEGINNER.value): 1.0,
    (YearTier.UG_JUNIOR.value, DifficultyLevel.INTERMEDIATE.value): 1.0,
    (YearTier.UG_JUNIOR.value, DifficultyLevel.ADVANCED.value): 0.5,
    (YearTier.UG_SENIOR.value, DifficultyLevel.BEGINNER.value): 0.5,
    (YearTier.UG_SENIOR.value, DifficultyLevel.INTERMEDIATE.value): 1.0,
    (YearTier.UG_SENIOR.value, DifficultyLevel.ADVANCED.value): 1.0,
    (YearTier.PG_PHD.value, DifficultyLevel.BEGINNER.value): 0.5,
    (YearTier.PG_PHD.value, DifficultyLevel.INTERMEDIATE.value): 0.5,
    (YearTier.PG_PHD.value, DifficultyLevel.ADVANCED.value): 1.0,
    (YearTier.PROFESSIONAL.value, DifficultyLevel.BEGINNER.value): 0.5,
    (YearTier.PROFESSIONAL.value, DifficultyLevel.INTERMEDIATE.value): 1.0,
    (YearTier.PROFESSIONAL.value, DifficultyLevel.ADVANCED.value): 1.0,
}


def year_difficulty_match(year_tier: str | None, difficulty: str | None) -> float:
    """Return compatibility score in {0.0, 0.5, 1.0} between user year tier and item difficulty."""
    if not year_tier or not difficulty:
        return 0.5
    return _YEAR_DIFFICULTY_TABLE.get(
        (str(year_tier).strip().lower(), str(difficulty).strip().lower()),
        0.5,
    )


@dataclass
class DemographicPriors:
    """Aggregate Dirichlet-smoothed workshop priors (zero PII)."""

    global_prior: dict[str, float] = field(default_factory=dict)
    branch_prior: dict[str, dict[str, float]] = field(default_factory=dict)
    branch_tier_prior: dict[str, dict[str, float]] = field(default_factory=dict)
    branch_counts: dict[str, int] = field(default_factory=dict)
    branch_tier_counts: dict[str, int] = field(default_factory=dict)
    smoothing_m: float = 10.0

    def get_prior(
        self,
        item_id: str,
        branch: str | None = None,
        year_tier: str | None = None,
    ) -> float:
        """Return smoothed `P(item_id | branch, year_tier)` backing off cleanly."""
        if branch and year_tier:
            key = f"{branch}|{year_tier}"
            if key in self.branch_tier_prior:
                return float(self.branch_tier_prior[key].get(item_id, 0.0))
        if branch and branch in self.branch_prior:
            return float(self.branch_prior[branch].get(item_id, 0.0))
        return float(self.global_prior.get(item_id, 0.0))

    def to_dict(self) -> dict[str, object]:
        return {
            "smoothing_m": self.smoothing_m,
            "global_prior": self.global_prior,
            "branch_prior": self.branch_prior,
            "branch_tier_prior": self.branch_tier_prior,
            "branch_counts": self.branch_counts,
            "branch_tier_counts": self.branch_tier_counts,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> DemographicPriors:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            global_prior=dict(raw.get("global_prior", {})),
            branch_prior=dict(raw.get("branch_prior", {})),
            branch_tier_prior=dict(raw.get("branch_tier_prior", {})),
            branch_counts=dict(raw.get("branch_counts", {})),
            branch_tier_counts=dict(raw.get("branch_tier_counts", {})),
            smoothing_m=float(raw.get("smoothing_m", 10.0)),
        )


def build_user_norm_map(users_df: pd.DataFrame) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """Map anonymized `shaastra_id_hash -> (primary_branch, year_tier)` and `email_hash -> sid`."""
    norm_by_sid: dict[str, tuple[str, str]] = {}
    email_to_sid: dict[str, str] = {}
    for _, row in users_df.iterrows():
        sid = str(row.get("shaastra_id_hash", "")).strip()
        eh = str(row.get("email_hash", "")).strip()
        if not sid:
            continue
        if eh:
            email_to_sid[eh] = sid
        norm = normalize_user_profile(
            specialization=str(row.get("specialization", "")).strip() or None,
            course=str(row.get("course", "")).strip() or None,
            profession=str(row.get("profession", "")).strip() or None,
            user_class=str(row.get("class", "")).strip() or None,
            year_of_graduation=str(row.get("yearOfGraduation", "")).strip() or None,
            school_class=str(row.get("schoolClass", "")).strip() or None,
        )
        norm_by_sid[sid] = (norm.primary_branch, norm.year_tier)
    return norm_by_sid, email_to_sid


def fit_priors_from_counts(
    item_ids: list[str],
    global_counts: Mapping[str, int],
    branch_item_counts: Mapping[str, Mapping[str, int]],
    branch_tier_item_counts: Mapping[str, Mapping[str, int]],
    *,
    smoothing_m: float = 10.0,
) -> DemographicPriors:
    """Compute Dirichlet-smoothed distributions summing strictly to 1.0 over `item_ids`."""
    n_items = len(item_ids)
    if n_items == 0:
        return DemographicPriors(smoothing_m=smoothing_m)

    total_global = float(sum(global_counts.get(iid, 0) for iid in item_ids))
    # Mild Laplace smoothing on global prior so unseen open items have non-zero mass
    global_prior: dict[str, float] = {
        iid: (float(global_counts.get(iid, 0)) + 1.0) / (total_global + float(n_items))
        for iid in item_ids
    }

    m = max(0.0, float(smoothing_m))
    branch_prior: dict[str, dict[str, float]] = {}
    branch_counts: dict[str, int] = {}
    for branch in sorted({b.value for b in CanonicalBranch} | set(branch_item_counts.keys())):
        bc_map = branch_item_counts.get(branch, {})
        cb = float(sum(bc_map.get(iid, 0) for iid in item_ids))
        branch_counts[branch] = int(cb)
        denom = cb + m
        if denom <= 0.0:
            branch_prior[branch] = dict(global_prior)
        else:
            branch_prior[branch] = {
                iid: (float(bc_map.get(iid, 0)) + m * global_prior[iid]) / denom
                for iid in item_ids
            }

    branch_tier_prior: dict[str, dict[str, float]] = {}
    branch_tier_counts: dict[str, int] = {}
    for bt_key, btc_map in sorted(branch_tier_item_counts.items()):
        branch_name = bt_key.split("|", 1)[0]
        base_dist = branch_prior.get(branch_name, global_prior)
        cbt = float(sum(btc_map.get(iid, 0) for iid in item_ids))
        branch_tier_counts[bt_key] = int(cbt)
        denom = cbt + m
        if denom <= 0.0:
            branch_tier_prior[bt_key] = dict(base_dist)
        else:
            branch_tier_prior[bt_key] = {
                iid: (float(btc_map.get(iid, 0)) + m * base_dist[iid]) / denom
                for iid in item_ids
            }

    return DemographicPriors(
        global_prior=global_prior,
        branch_prior=branch_prior,
        branch_tier_prior=branch_tier_prior,
        branch_counts=branch_counts,
        branch_tier_counts=branch_tier_counts,
        smoothing_m=m,
    )


def fit_demographic_priors(
    interactions_df: pd.DataFrame,
    users_df: pd.DataFrame,
    workshop_item_ids: list[str],
    *,
    smoothing_m: float = 10.0,
) -> DemographicPriors:
    """Fit zero-PII priors on confirmed workshop registrations matched to anonymized User.csv."""
    norm_by_sid, email_to_sid = build_user_norm_map(users_df)
    ws_set = set(workshop_item_ids)

    conf = interactions_df[
        (interactions_df["is_confirmed_ownership"] == True)  # noqa: E712
        & (interactions_df["source_table"].isin(["WorkshopPurchaseItem", "UnstopRegistration"]))
        & (interactions_df["item_id"].isin(ws_set))
    ].copy()
    conf["resolved_uid"] = conf["user_id"].astype(str).map(lambda u: email_to_sid.get(u, u))
    conf = conf.drop_duplicates(subset=["resolved_uid", "item_id"])

    global_counts: Counter[str] = Counter()
    branch_counts: dict[str, Counter[str]] = defaultdict(Counter)
    bt_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for uid, iid in zip(conf["resolved_uid"].astype(str), conf["item_id"].astype(str)):
        global_counts[iid] += 1
        pair = norm_by_sid.get(uid)
        if pair is None:
            continue
        branch, tier = pair
        branch_counts[branch][iid] += 1
        bt_counts[f"{branch}|{tier}"][iid] += 1

    return fit_priors_from_counts(
        sorted(ws_set),
        global_counts,
        branch_counts,
        bt_counts,
        smoothing_m=smoothing_m,
    )
