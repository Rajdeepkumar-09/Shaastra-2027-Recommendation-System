"""Phase 2.6 Regime-Aware Regularized LTR Trainer & Zero-Pickle Weight Persistence.

Uses strictly user-grouped 5-fold `GroupKFold` CV (`0` user overlap between train/val)
and compares:
  - Pointwise L2-regularized `LogisticRegression` (class_weight="balanced")
  - Pairwise-difference L2 `LogisticRegression` (`x_pos - x_neg`, fit_intercept=False)
  - Shallow `HistGradientBoostingClassifier` (`max_depth=2`, high L2 regularization)

Persists winning linear weights as pure JSON (`data/artifacts/max/ltr_weights.json` —
NO pickle). Zero PII stored or printed.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

WARM_FEATURES: tuple[str, ...] = (
    "sim_dense_lse",
    "sim_dense_max",
    "sim_dense_mean",
    "sim_bm25_norm",
    "ce_large_cal",
    "cf_rp3beta_cal",
    "cf_ease_cal",
    "cf_ppmi_cal",
    "cf_cosine_cal",
    "log_pop",
    "same_domain_as_seed",
    "is_prereq_next",
)

ZEROCLICK_FEATURES: tuple[str, ...] = (
    "sim_dense_mean",
    "sim_bm25_norm",
    "ce_large_cal",
    "log_pop",
    "branch_prior_cal",
    "branch_match",
    "year_difficulty_match",
)

DEFAULT_LTR_PATH = Path("data/artifacts/max/ltr_weights.json")


@dataclass
class LinearLTRModel:
    """Pure-JSON standardized linear ranker (zero pickle)."""

    features: list[str]
    mean: list[float]
    std: list[float]
    coef: list[float]
    intercept: float = 0.0
    model_type: str = "pairwise_logreg"
    reg_c: float = 0.1

    def score_matrix(self, X: np.ndarray) -> np.ndarray:
        """Compute raw linear margin score for each row of `X` (`N x F`)."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        mu = np.asarray(self.mean, dtype=np.float64)
        sd = np.asarray(self.std, dtype=np.float64)
        sd = np.where(sd < 1e-8, 1.0, sd)
        z = (arr - mu[None, :]) / sd[None, :]
        w = np.asarray(self.coef, dtype=np.float64)
        return z @ w + float(self.intercept)

    def score_dict_list(self, feature_dicts: list[dict[str, float]]) -> list[float]:
        if not feature_dicts:
            return []
        X = np.asarray(
            [
                [
                    float(d[f]) if (f in d and d[f] is not None) else float(self.mean[i])
                    for i, f in enumerate(self.features)
                ]
                for d in feature_dicts
            ],
            dtype=np.float64,
        )
        raw = self.score_matrix(X)
        # Sigmoid map into clean (0, 1) preserving strict rank order
        clipped = np.clip(raw, -20.0, 20.0)
        return [float(1.0 / (1.0 + math.exp(-x))) for x in clipped.tolist()]

    def weights_by_feature(self) -> dict[str, float]:
        return {f: round(float(w), 4) for f, w in zip(self.features, self.coef)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": self.features,
            "mean": [round(float(x), 6) for x in self.mean],
            "std": [round(float(x), 6) for x in self.std],
            "coef": [round(float(x), 6) for x in self.coef],
            "intercept": round(float(self.intercept), 6),
            "model_type": self.model_type,
            "reg_c": self.reg_c,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LinearLTRModel:
        return cls(
            features=[str(f) for f in data["features"]],
            mean=[float(x) for x in data["mean"]],
            std=[float(x) for x in data["std"]],
            coef=[float(x) for x in data["coef"]],
            intercept=float(data.get("intercept", 0.0)),
            model_type=str(data.get("model_type", "pairwise_logreg")),
            reg_c=float(data.get("reg_c", 0.1)),
        )


@dataclass
class LTRBundle:
    """Complete Phase 2.6 JSON bundle (warm + zero-click linear weights + cross-vertical CE + MMR)."""

    warm: LinearLTRModel | None = None
    zeroclick: LinearLTRModel | None = None
    cross_vertical: dict[str, Any] = field(default_factory=dict)
    mmr_lambda: float = 0.75
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "warm": self.warm.to_dict() if self.warm is not None else None,
            "zeroclick": self.zeroclick.to_dict() if self.zeroclick is not None else None,
            "cross_vertical": self.cross_vertical,
            "mmr_lambda": float(self.mmr_lambda),
            "meta": self.meta,
        }

    def save(self, path: Path = DEFAULT_LTR_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path = DEFAULT_LTR_PATH) -> LTRBundle | None:
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            return cls(
                warm=LinearLTRModel.from_dict(raw["warm"]) if raw.get("warm") else None,
                zeroclick=LinearLTRModel.from_dict(raw["zeroclick"]) if raw.get("zeroclick") else None,
                cross_vertical=dict(raw.get("cross_vertical", {})),
                mmr_lambda=float(raw.get("mmr_lambda", 0.75)),
                meta=dict(raw.get("meta", {})),
            )
        except Exception:
            return None


def _fit_scaler(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def _ndcg5_from_scores(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    ranked_y = y_true[order[:5]]
    dcg = sum(float(g) / math.log2(i + 2) for i, g in enumerate(ranked_y))
    ideal = np.sort(y_true)[::-1][:5]
    idcg = sum(float(g) / math.log2(i + 2) for i, g in enumerate(ideal))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def _hr5_from_scores(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    return 1.0 if float(y_true[order[:5]].sum()) > 0.0 else 0.0


def _build_pairwise_diffs(
    X_z: np.ndarray,
    y: np.ndarray,
    qids: np.ndarray,
    *,
    max_neg_per_pos: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create balanced antisymmetric pairwise differences `(x_pos - x_neg, 1)` and `(x_neg - x_pos, 0)`."""
    rng = np.random.default_rng(seed)
    diffs: list[np.ndarray] = []
    labels: list[int] = []
    for q in np.unique(qids):
        mask = qids == q
        pos_idx = np.where(mask & (y > 0))[0]
        neg_idx = np.where(mask & (y == 0))[0]
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            continue
        for pi in pos_idx:
            if len(neg_idx) > max_neg_per_pos:
                chosen_neg = rng.choice(neg_idx, size=max_neg_per_pos, replace=False)
            else:
                chosen_neg = neg_idx
            for ni in chosen_neg:
                d = X_z[pi] - X_z[ni]
                diffs.append(d)
                labels.append(1)
                diffs.append(-d)
                labels.append(0)
    if not diffs:
        return np.zeros((0, X_z.shape[1]), dtype=np.float64), np.zeros(0, dtype=np.int32)
    return np.vstack(diffs), np.asarray(labels, dtype=np.int32)


def group_kfold_splits(user_ids: np.ndarray, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return strict user-grouped CV splits (`0` user overlap between train & val)."""
    gkf = GroupKFold(n_splits=n_splits)
    dummy = np.zeros(len(user_ids), dtype=np.int8)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for tr, va in gkf.split(dummy, dummy, groups=user_ids):
        assert len(set(user_ids[tr].tolist()) & set(user_ids[va].tolist())) == 0
        splits.append((tr, va))
    return splits


def train_and_cv_ranker(
    X: np.ndarray,
    y: np.ndarray,
    user_ids: np.ndarray,
    query_ids: np.ndarray,
    features: list[str],
    *,
    c_grid: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0),
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[LinearLTRModel, dict[str, Any]]:
    """Run strict 5-fold user-grouped CV comparing pointwise L2, pairwise L2 & shallow HGB.

    Returns `(best_linear_model_fit_on_all_data, cv_summary_dict)`.
    """
    X = np.where(np.isfinite(X), X, 0.0).astype(np.float64)
    y = np.asarray(y, dtype=np.int32)
    user_ids = np.asarray(user_ids, dtype=str)
    query_ids = np.asarray(query_ids, dtype=str)
    splits = group_kfold_splits(user_ids, n_splits=n_splits)

    def _eval_preds(val_scores: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
        _ = tr_idx
        u_ndcg: dict[str, list[float]] = {}
        u_hr5: dict[str, list[float]] = {}
        for q in np.unique(query_ids[va_idx]):
            qmask = query_ids[va_idx] == q
            yq = y[va_idx][qmask]
            if yq.sum() == 0:
                continue
            sq = val_scores[qmask]
            uid = str(user_ids[va_idx][qmask][0])
            u_ndcg.setdefault(uid, []).append(_ndcg5_from_scores(yq, sq))
            u_hr5.setdefault(uid, []).append(_hr5_from_scores(yq, sq))
        return (
            {u: float(np.mean(vs)) for u, vs in u_ndcg.items()},
            {u: float(np.mean(vs)) for u, vs in u_hr5.items()},
        )

    best_lin_key: tuple[str, float] = ("pairwise_logreg", 0.05)
    best_lin_ndcg = -1.0
    cv_rows: list[dict[str, Any]] = []
    oof_best_ndcg: dict[str, float] = {}
    oof_best_hr5: dict[str, float] = {}

    for mtype in ("pointwise_logreg", "pairwise_logreg"):
        for c_val in c_grid:
            all_u_ndcg: dict[str, float] = {}
            all_u_hr5: dict[str, float] = {}
            for fold_i, (tr_idx, va_idx) in enumerate(splits):
                mu, sd = _fit_scaler(X[tr_idx])
                X_tr_z = (X[tr_idx] - mu) / sd
                X_va_z = (X[va_idx] - mu) / sd
                if mtype == "pointwise_logreg":
                    clf = LogisticRegression(
                        C=c_val, class_weight="balanced", max_iter=1000, random_state=seed + fold_i
                    )
                    clf.fit(X_tr_z, y[tr_idx])
                    va_scores = clf.decision_function(X_va_z)
                else:
                    Xd, yd = _build_pairwise_diffs(
                        X_tr_z, y[tr_idx], query_ids[tr_idx], seed=seed + fold_i
                    )
                    clf = LogisticRegression(
                        C=c_val, fit_intercept=False, max_iter=1000, random_state=seed + fold_i
                    )
                    clf.fit(Xd, yd)
                    va_scores = clf.decision_function(X_va_z)
                un, uh = _eval_preds(va_scores, tr_idx, va_idx)
                all_u_ndcg.update(un)
                all_u_hr5.update(uh)

            mean_ndcg = float(np.mean(list(all_u_ndcg.values()))) if all_u_ndcg else 0.0
            mean_hr5 = float(np.mean(list(all_u_hr5.values()))) if all_u_hr5 else 0.0
            cv_rows.append(
                {
                    "model_type": mtype,
                    "C": c_val,
                    "cv_ndcg5": round(mean_ndcg, 4),
                    "cv_hr5": round(mean_hr5, 4),
                }
            )
            if mean_ndcg > best_lin_ndcg:
                best_lin_ndcg = mean_ndcg
                best_lin_key = (mtype, c_val)
                oof_best_ndcg = dict(all_u_ndcg)
                oof_best_hr5 = dict(all_u_hr5)

    # Benchmark shallow HistGradientBoosting (reference only; JSON-free linear model deployed)
    hgb_u_ndcg: dict[str, float] = {}
    hgb_u_hr5: dict[str, float] = {}
    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        hgb = HistGradientBoostingClassifier(
            max_depth=2,
            max_leaf_nodes=3,
            min_samples_leaf=20,
            l2_regularization=10.0,
            learning_rate=0.05,
            max_iter=60,
            random_state=seed + fold_i,
        )
        hgb.fit(X[tr_idx], y[tr_idx])
        va_scores = hgb.predict_proba(X[va_idx])[:, 1]
        un, uh = _eval_preds(va_scores, tr_idx, va_idx)
        hgb_u_ndcg.update(un)
        hgb_u_hr5.update(uh)
    cv_rows.append(
        {
            "model_type": "shallow_hgb_ref",
            "C": None,
            "cv_ndcg5": round(float(np.mean(list(hgb_u_ndcg.values()))) if hgb_u_ndcg else 0.0, 4),
            "cv_hr5": round(float(np.mean(list(hgb_u_hr5.values()))) if hgb_u_hr5 else 0.0, 4),
        }
    )

    # Fit winning linear model on full dataset
    win_type, win_c = best_lin_key
    mu_all, sd_all = _fit_scaler(X)
    X_all_z = (X - mu_all) / sd_all
    if win_type == "pointwise_logreg":
        clf_all = LogisticRegression(
            C=win_c, class_weight="balanced", max_iter=1000, random_state=seed
        )
        clf_all.fit(X_all_z, y)
        coef = clf_all.coef_[0].tolist()
        intercept = float(clf_all.intercept_[0])
    else:
        Xd_all, yd_all = _build_pairwise_diffs(X_all_z, y, query_ids, seed=seed)
        clf_all = LogisticRegression(
            C=win_c, fit_intercept=False, max_iter=1000, random_state=seed
        )
        clf_all.fit(Xd_all, yd_all)
        coef = clf_all.coef_[0].tolist()
        intercept = 0.0

    best_model = LinearLTRModel(
        features=list(features),
        mean=mu_all.tolist(),
        std=sd_all.tolist(),
        coef=coef,
        intercept=intercept,
        model_type=win_type,
        reg_c=win_c,
    )
    summary = {
        "winning_model_type": win_type,
        "winning_C": win_c,
        "cv_ndcg5": round(best_lin_ndcg, 4),
        "cv_hr5": round(float(np.mean(list(oof_best_hr5.values()))) if oof_best_hr5 else 0.0, 4),
        "oof_user_ndcg5": oof_best_ndcg,
        "oof_user_hr5": oof_best_hr5,
        "all_cv_candidates": cv_rows,
        "weights": best_model.weights_by_feature(),
    }
    return best_model, summary
