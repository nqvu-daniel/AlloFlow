"""Feature engineering helpers for AlloFlow-Lite (NMA).

Cluster-level features derived from DeepAllo pocket aggregates are central to
both the data export pipeline (Phase-0 autotune) and any data-driven ranking
models such as the LightGBM LambdaRank scorer. This module centralises the
feature computation so training and inference share the exact same logic.
"""

from __future__ import annotations

from statistics import fmean, pstdev
from typing import Dict, Iterable, List, Sequence

from .deepallo_api import FPOCKET_FEATURE_NAMES


_BASE_CLUSTER_FEATURES: List[str] = [
    "residue_count",
    "persistence",
    "vote_count",
    "vote_fraction",
    "member_count",
    "n_conformers",
    "probability_mean",
    "probability_max",
    "probability_min",
    "probability_std",
    "probability_range",
    "size_atoms_mean",
    "size_atoms_max",
    "size_atoms_min",
]

_FP_STATS: Sequence[str] = ("mean", "max", "min")


CLUSTER_FEATURE_NAMES: Sequence[str] = (
    *_BASE_CLUSTER_FEATURES,
    *(
        f"fpocket_{feature}_{stat}"
        for feature in FPOCKET_FEATURE_NAMES
        for stat in _FP_STATS
    ),
)


def _safe_fmean(values: Sequence[float]) -> float:
    return float(fmean(values)) if values else 0.0


def _safe_pstdev(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    try:
        return float(pstdev(values, mu=fmean(values)))
    except Exception:  # pragma: no cover - defensive
        return 0.0


def _summarise_fpocket_members(members: Sequence[dict]) -> Dict[str, float]:
    accum: Dict[str, List[float]] = {name: [] for name in FPOCKET_FEATURE_NAMES}
    for member in members:
        feats = member.get("fpocket")
        if not isinstance(feats, dict):
            continue
        for name, value in feats.items():
            if name not in accum:
                continue
            try:
                accum[name].append(float(value))
            except (TypeError, ValueError):
                continue

    summary: Dict[str, float] = {}
    for name, values in accum.items():
        if not values:
            continue
        summary[f"fpocket_{name}_mean"] = _safe_fmean(values)
        summary[f"fpocket_{name}_max"] = float(max(values))
        summary[f"fpocket_{name}_min"] = float(min(values))
    return summary


def cluster_feature_dict(cluster: dict) -> Dict[str, float]:
    """Compute inference-ready numeric features for a clustered pocket."""

    members: Sequence[dict] = cluster.get("members", []) or []
    residue_union: Iterable[str] = cluster.get("residue_union", []) or []
    residue_count = sum(1 for _ in residue_union)

    probs: List[float] = []
    size_atoms: List[float] = []
    for member in members:
        prob = member.get("probability")
        if prob is not None:
            try:
                probs.append(float(prob))
            except (TypeError, ValueError):
                pass
        size = member.get("size_atoms")
        if size is not None:
            try:
                size_atoms.append(float(size))
            except (TypeError, ValueError):
                pass

    prob_min = float(min(probs)) if probs else 0.0
    prob_max = float(max(probs)) if probs else 0.0
    prob_std = _safe_pstdev(probs)
    prob_mean = cluster.get("probability_mean")
    if prob_mean is None:
        prob_mean = _safe_fmean(probs)
    else:
        try:
            prob_mean = float(prob_mean)
        except (TypeError, ValueError):
            prob_mean = _safe_fmean(probs)

    n_conformers = int(cluster.get("n_conformers") or 0)
    vote_count = int(cluster.get("vote_count") or 0)
    vote_fraction = (vote_count / n_conformers) if n_conformers else 0.0

    features: Dict[str, float] = {
        "residue_count": float(residue_count),
        "persistence": float(cluster.get("persistence", 0.0) or 0.0),
        "vote_count": float(vote_count),
        "vote_fraction": float(vote_fraction),
        "member_count": float(cluster.get("member_count", len(members)) or len(members)),
        "n_conformers": float(n_conformers),
        "probability_mean": float(prob_mean),
        "probability_max": prob_max,
        "probability_min": prob_min,
        "probability_std": prob_std,
        "probability_range": float(prob_max - prob_min) if probs else 0.0,
        "size_atoms_mean": _safe_fmean(size_atoms),
        "size_atoms_max": float(max(size_atoms)) if size_atoms else 0.0,
        "size_atoms_min": float(min(size_atoms)) if size_atoms else 0.0,
    }

    features.update(_summarise_fpocket_members(members))

    for name in CLUSTER_FEATURE_NAMES:
        features.setdefault(name, 0.0)
    return features


def cluster_feature_vector(cluster: dict, feature_order: Sequence[str]) -> List[float]:
    """Return features in the exact order expected by downstream models."""

    feature_map = cluster_feature_dict(cluster)
    return [float(feature_map.get(name, 0.0)) for name in feature_order]
