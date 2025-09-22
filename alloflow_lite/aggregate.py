"""AlloFlow-Lite (NMA) — Cross-conformer pocket aggregation.

This module clusters pockets detected on multiple conformers into consensus
clusters using residue-set Jaccard overlap, and ranks them by persistence and
probability summaries. It consumes DeepAllo wrapper outputs and does not modify
vendor code.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .features import CLUSTER_FEATURE_NAMES, cluster_feature_vector


@dataclass
class Pocket:
    """Lightweight pocket record used for cross-conformer aggregation.

    Fields mirror what's returned by DeepAllo wrapper where relevant.
    """

    conformer_id: str
    index: int
    probability: float
    residue_indices: List[str]
    centroid: Optional[Tuple[float, float, float]] = None
    size_atoms: Optional[int] = None
    fpocket_features: Optional[Dict[str, float]] = None


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return 0.0 if union == 0 else inter / union


def pockets_from_deepallo_results(results_by_conformer: Dict[str, dict]) -> Dict[str, List[Pocket]]:
    """Convert DeepAllo JSON results into typed pockets grouped by conformer.

    Expects each result to contain a "pockets" list with keys:
    - index, probability, residue_indices, centroid (optional), size_atoms (optional)
    """
    pockets_by_conf: Dict[str, List[Pocket]] = {}
    for conf_id, res in results_by_conformer.items():
        pockets_by_conf[conf_id] = []
        for p in res.get("pockets", []):
            pockets_by_conf[conf_id].append(
                Pocket(
                    conformer_id=conf_id,
                    index=int(p.get("index", -1)),
                    probability=float(p.get("probability", 0.0)),
                    residue_indices=[str(x) for x in p.get("residue_indices", [])],
                    centroid=tuple(p["centroid"]) if p.get("centroid") else None,  # type: ignore[assignment]
                    size_atoms=int(p.get("size_atoms", 0)) if p.get("size_atoms") is not None else None,
                    fpocket_features={str(k): float(v) for k, v in p.get("fpocket_features", {}).items()}
                    if isinstance(p.get("fpocket_features"), dict)
                    else None,
                )
            )
    return pockets_by_conf


def _centroid_distance(a: Optional[Tuple[float, float, float]], b: Optional[Tuple[float, float, float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def cluster_pockets(
    pockets_by_conformer: Dict[str, List[Pocket]],
    jaccard_threshold: float = 0.4,
    center_distance_threshold: Optional[float] = None,
) -> List[dict]:
    """Greedy clustering of pockets across conformers by residue-set overlap.

    - Two pockets join the same cluster if J(residues) >= jaccard_threshold.
    - Optional centroid gating via ``center_distance_threshold`` filters merges that
      are geometrically distant despite residue overlap.
    - Persistence is the fraction of conformers represented in a cluster.
    - Cluster score is summarized by mean and max probability across members.
    - Cluster center is the mean of available member centroids (if any).
    """
    # Flatten pockets
    all_pockets: List[Pocket] = []
    for conf_id, plist in pockets_by_conformer.items():
        _ = conf_id  # not used directly here, kept for clarity
        all_pockets.extend(plist)

    clusters: List[dict] = []
    # Fixed reference residue sets per cluster (seeded by first member). Do not broaden.
    reference_sets: List[Set[str]] = []

    def _res_index_sort_key(x: str) -> tuple:
        # Robust sorter for residue indices that may contain insertion codes
        # Extract digits; fallback large value to push malformed to end deterministically
        digits = "".join(ch for ch in x if ch.isdigit())
        num = int(digits) if digits else 999999
        # Secondary key to ensure stable ordering across strings with same numeric part
        suffix = x[len(digits):] if digits and x.startswith(digits) else x
        return (num, suffix)

    def add_new_cluster(p: Pocket) -> None:
        clusters.append(
            {
                "members": [
                    {
                        "conformer_id": p.conformer_id,
                        "pocket_index": p.index,
                        "probability": p.probability,
                        "centroid": list(p.centroid) if p.centroid else None,
                        "size_atoms": p.size_atoms,
                        "fpocket": p.fpocket_features,
                    }
                ],
                "probability_mean": p.probability,
                "probability_max": p.probability,
                "center": list(p.centroid) if p.centroid else None,
                "residue_union": sorted(set(p.residue_indices), key=_res_index_sort_key),
                "residue_intersection": sorted(set(p.residue_indices), key=_res_index_sort_key),
            }
        )
        reference_sets.append(set(p.residue_indices))

    for p in all_pockets:
        rs = set(p.residue_indices)
        best_idx = -1
        best_sim = -1.0
        for i, rset in enumerate(reference_sets):
            sim = _jaccard(rs, rset)
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        match_cluster = False
        if best_sim >= jaccard_threshold and best_idx >= 0:
            if center_distance_threshold is None:
                match_cluster = True
            else:
                cluster_center = clusters[best_idx].get("center")
                if cluster_center is None or p.centroid is None:
                    match_cluster = True
                else:
                    dist = _centroid_distance(tuple(cluster_center), p.centroid)
                    match_cluster = dist is not None and dist <= center_distance_threshold
        if match_cluster:
            # merge into best cluster
            cl = clusters[best_idx]
            cl["members"].append(
                {
                    "conformer_id": p.conformer_id,
                    "pocket_index": p.index,
                    "probability": p.probability,
                    "centroid": list(p.centroid) if p.centroid else None,
                    "size_atoms": p.size_atoms,
                    "fpocket": p.fpocket_features,
                }
            )
            # update residues
            new_union = set(cl["residue_union"]) | rs
            new_inter = set(cl["residue_intersection"]) & rs
            cl["residue_union"] = sorted(new_union, key=_res_index_sort_key)
            cl["residue_intersection"] = sorted(new_inter, key=_res_index_sort_key)
            # update scores
            probs = [m["probability"] for m in cl["members"]]
            cl["probability_mean"] = float(sum(probs) / len(probs))
            cl["probability_max"] = max(probs) if probs else 0.0
            # update centroid as mean of member centroids
            centers: List[Tuple[float, float, float]] = []
            for m in cl["members"]:
                if m["centroid"] is not None:
                    cx, cy, cz = m["centroid"]
                    centers.append((float(cx), float(cy), float(cz)))
            if centers:
                sx = sum(c[0] for c in centers)
                sy = sum(c[1] for c in centers)
                sz = sum(c[2] for c in centers)
                cl["center"] = [sx / len(centers), sy / len(centers), sz / len(centers)]
            # Do not broaden the reference set to avoid threshold violations
        else:
            add_new_cluster(p)

    # finalize persistence and assign IDs
    conf_count = max(1, len(pockets_by_conformer))
    for i, cl in enumerate(clusters):
        conformers_present = {m["conformer_id"] for m in cl["members"]}
        cl["persistence"] = float(len(conformers_present) / conf_count)
        cl["vote_count"] = len(conformers_present)
        cl["member_count"] = len(cl["members"])
        cl["id"] = f"cluster_{i+1:03d}"
        cl["n_conformers"] = conf_count

    return clusters


_BLEND_WEIGHT_KEYS = ("persistence", "prob_mean", "prob_max", "vote", "fpocket_score")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_LGBM_MODEL = _REPO_ROOT / "models" / "rankers" / "lgbm_phase0.txt"

_LGBM_CACHE: Dict[str, object] = {"path": None, "model": None, "feature_order": ()}


def _cluster_fpocket_mean(cluster: dict, feature: str) -> float:
    members = cluster.get("members", [])
    values: List[float] = []
    for member in members:
        feats = member.get("fpocket")
        if not isinstance(feats, dict):
            continue
        if feature in feats:
            try:
                values.append(float(feats[feature]))
            except (TypeError, ValueError):
                continue
    return fmean(values) if values else 0.0


def _parse_blend_weights(raw: Optional[str]) -> Dict[str, float]:
    weights: Dict[str, float] = {
        "persistence": 0.4,
        "prob_mean": 0.3,
        "prob_max": 0.15,
        "vote": 0.1,
        "fpocket_score": 0.05,
    }
    if not raw:
        return weights
    for token in raw.split(","):
        token = token.strip()
        if not token or "=" not in token:
            continue
        key, value = token.split("=", 1)
        key = key.strip()
        if key not in _BLEND_WEIGHT_KEYS:
            continue
        try:
            weights[key] = float(value)
        except ValueError:
            continue
    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}
    return weights


def _blend_score(cluster: dict, weights: Dict[str, float]) -> float:
    persistence = float(cluster.get("persistence", 0.0))
    prob_mean = float(cluster.get("probability_mean", 0.0))
    prob_max = float(cluster.get("probability_max", 0.0))
    n_conf = int(cluster.get("n_conformers", 0)) or 0
    vote_count = float(cluster.get("vote_count", 0.0))
    vote_frac = (vote_count / n_conf) if n_conf else 0.0
    fpocket_score = _cluster_fpocket_mean(cluster, "score")
    return (
        weights["persistence"] * persistence
        + weights["prob_mean"] * prob_mean
        + weights["prob_max"] * prob_max
        + weights["vote"] * vote_frac
        + weights["fpocket_score"] * fpocket_score
    )


def _load_lightgbm_model(model_path: Path):
    path_str = str(model_path.resolve())
    cached_path = _LGBM_CACHE["path"]
    if cached_path == path_str:
        return _LGBM_CACHE["model"], _LGBM_CACHE["feature_order"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"LightGBM ranker file not found at {model_path}. "
            "Train it via scripts/tune_lgbm_ranker.py."
        )

    try:
        import lightgbm as lgb  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "LightGBM is required for ALLOFLOW_LITE_RANKER=lightgbm. "
            "Install lightgbm alongside the Lite environment."
        ) from exc

    model = lgb.Booster(model_file=path_str)
    feature_order = tuple(model.feature_name())
    if not feature_order or feature_order == (None,):
        feature_order = tuple(CLUSTER_FEATURE_NAMES)

    _LGBM_CACHE["path"] = path_str
    _LGBM_CACHE["model"] = model
    _LGBM_CACHE["feature_order"] = feature_order
    return model, feature_order


def _score_clusters_lightgbm(clusters: List[dict]) -> List[dict]:
    model_path = os.environ.get("ALLOFLOW_LITE_LGBM_PATH")
    path = Path(model_path) if model_path else _DEFAULT_LGBM_MODEL
    model, feature_order = _load_lightgbm_model(path)

    if not clusters:
        return clusters

    matrix = np.array([cluster_feature_vector(cl, feature_order) for cl in clusters])
    preds = model.predict(matrix)
    for cluster, score in zip(clusters, preds):
        cluster["rank_score"] = float(score)
    return sorted(clusters, key=lambda c: c.get("rank_score", 0.0), reverse=True)


def rank_clusters(clusters: List[dict]) -> List[dict]:
    """Rank clusters using either the default tuple sort or a blend heuristic."""

    strategy = os.environ.get("ALLOFLOW_LITE_RANKER", "default").strip().lower()
    if strategy == "blend":
        weights = _parse_blend_weights(os.environ.get("ALLOFLOW_LITE_BLEND_WEIGHTS"))
        for cluster in clusters:
            cluster["rank_score"] = _blend_score(cluster, weights)
        return sorted(clusters, key=lambda c: c.get("rank_score", 0.0), reverse=True)
    if strategy in {"lightgbm", "lgbm", "lambdarank"}:
        return _score_clusters_lightgbm(clusters)

    for cluster in clusters:
        cluster["rank_score"] = None
    return sorted(
        clusters,
        key=lambda c: (c.get("persistence", 0.0), c.get("probability_mean", 0.0), c.get("probability_max", 0.0)),
        reverse=True,
    )
