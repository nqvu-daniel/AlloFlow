"""AlloFlow-Lite (NMA) — Cross-conformer pocket aggregation.

This module clusters pockets detected on multiple conformers into consensus
clusters using residue-set Jaccard overlap. Scoring follows the vendor
DeepAllo pipeline: pockets/clusters are scored directly by the AutoML head
where available. Custom rankers (blend heuristics, LightGBM/LambdaRank) are
available via environment toggles but disabled by default.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .features import FPOCKET_FEATURE_NAMES, CLUSTER_FEATURE_NAMES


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
    plm_feature_mean: Optional[List[float]] = None
    tabular_features: Optional[List[float]] = None
    fpocket_vector: Optional[List[float]] = None


@dataclass
class PocketCollection:
    by_conformer: Dict[str, List[Pocket]]
    automl_dir: Optional[str] = None
    feature_dimensions: Dict[str, int] = field(default_factory=dict)


def _coerce_float_list(values: Optional[Iterable[Any]]) -> Optional[List[float]]:
    if values is None:
        return None
    try:
        return [float(v) for v in values]
    except (TypeError, ValueError):
        return None


def _fpocket_vector_from_dict(features: Optional[Dict[str, float]]) -> Optional[np.ndarray]:
    if not isinstance(features, dict):
        return None
    try:
        vector = [float(features.get(name, 0.0)) for name in FPOCKET_FEATURE_NAMES]
    except (TypeError, ValueError):
        return None
    return np.asarray(vector, dtype=np.float32)


def _mean_stack(vectors: Sequence[np.ndarray]) -> Optional[np.ndarray]:
    if not vectors:
        return None
    try:
        return np.stack(vectors, axis=0).mean(axis=0)
    except ValueError:
        return None


def _mode_stack(
    vectors: Sequence[np.ndarray],
    *,
    weights: Optional[Sequence[float]] = None,
    bins: "int|str" = "fd",
) -> Optional[np.ndarray]:
    """Dimension-wise mode via binned voting (optionally weighted).

    For each feature dimension j, compute a 1D histogram over values using the
    specified binning, pick the most populated bin, and return its midpoint.
    If `weights` is provided, the histogram votes are weighted.
    """
    if not vectors:
        return None
    try:
        X = np.stack(vectors, axis=0).astype(np.float32, copy=False)  # (n, d)
    except ValueError:
        return None
    n, d = X.shape
    if n == 1:
        return X[0]
    w: Optional[np.ndarray] = None
    if weights is not None:
        try:
            w = np.asarray(list(weights), dtype=np.float32)
            if w.shape[0] != n:
                w = None
            elif float(np.sum(w)) <= 0:
                w = None
        except Exception:
            w = None
    out = np.zeros(d, dtype=np.float32)
    for j in range(d):
        vals = X[:, j]
        try:
            counts, edges = np.histogram(vals, bins=bins, weights=w)
            if counts.size == 0 or np.all(counts == 0):
                out[j] = float(np.median(vals))
                continue
            k = int(np.argmax(counts))
            left = edges[k]
            right = edges[k + 1]
            out[j] = float(0.5 * (left + right))
        except Exception:
            out[j] = float(np.median(vals))
    return out




def _ph_ripser_pi(
    vectors: Sequence[np.ndarray],
    *,
    pixels: Tuple[int, int] = (16, 16),
    spread: float = 0.08,
    maxdim: int = 1,
    return_stats: bool = False,
) -> Optional[Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]]:
    """Persistent image representation using ripser + persim.

    Returns a flattened persistence image concatenating H0..Hmaxdim images.
    If ripser/persim are unavailable or input is insufficient, returns None.
    """
    if not vectors:
        return None
    try:
        import numpy as np  # type: ignore
        from ripser import ripser  # type: ignore
        from persim import PersImage  # type: ignore
    except Exception:
        return None
    try:
        X = np.stack(vectors, axis=0).astype(np.float32, copy=False)
    except ValueError:
        return None
    # Optional robust scaling and feature weighting for distance computation
    try:
        import os as _os
        scale_mode = (_os.environ.get("ALLOFLOW_LITE_PH_SCALE", "robust") or "robust").strip().lower()
    except Exception:
        scale_mode = "robust"
    if X.size:
        try:
            if scale_mode in {"robust", "r"}:
                med = np.median(X, axis=0)
                q75 = np.quantile(X, 0.75, axis=0)
                q25 = np.quantile(X, 0.25, axis=0)
                iqr = q75 - q25
                iqr[iqr < 1e-6] = 1.0
                X = (X - med) / iqr
            elif scale_mode in {"z", "zscore", "standard"}:
                mu = np.mean(X, axis=0)
                sd = np.std(X, axis=0)
                sd[sd < 1e-6] = 1.0
                X = (X - mu) / sd
            # else: no scaling
        except Exception:
            pass
        # Dimension weights via env (e.g., "volume=2,sasa_total=1.5")
        try:
            import os as _os
            weights_spec = _os.environ.get("ALLOFLOW_LITE_PH_WEIGHTS")
            if weights_spec:
                from .deepallo_api import FPOCKET_FEATURE_NAMES as _FP
                w = np.ones((X.shape[1],), dtype=np.float32)
                for token in str(weights_spec).split(','):
                    token = token.strip()
                    if not token or '=' not in token:
                        continue
                    name, val = token.split('=', 1)
                    name = name.strip()
                    try:
                        idx = list(_FP).index(name)
                        w[idx] = float(val)
                    except Exception:
                        continue
                X = X * w
        except Exception:
            pass
    # Pixels/spread from env if provided
    try:
        import os as _os
        px = _os.environ.get("ALLOFLOW_LITE_PH_PIXELS")
        if px and 'x' in px:
            p1, p2 = px.lower().split('x', 1)
            pixels = (int(p1), int(p2))
        sp = _os.environ.get("ALLOFLOW_LITE_PH_SPREAD")
        if sp:
            spread = float(sp)
    except Exception:
        pass
    if X.shape[0] < 2:
        # A single point cloud has trivial persistence; return zeros image(s)
        return np.zeros((pixels[0] * pixels[1] * (maxdim + 1)), dtype=np.float32)
    try:
        dgms = ripser(X, maxdim=maxdim)["dgms"]
    except Exception:
        return None
    pi = PersImage(pixels=pixels, spread=spread)
    stats_components: List[float] = []

    def _diagram_stats(diagram: np.ndarray) -> Tuple[float, float, float, float]:
        if diagram is None or len(diagram) == 0:
            return (0.0, 0.0, 0.0, 0.0)
        births = diagram[:, 0]
        deaths = diagram[:, 1]
        lifetimes = deaths - births
        lifetimes = lifetimes[np.isfinite(lifetimes)]
        if lifetimes.size == 0:
            return (0.0, 0.0, 0.0, float(len(diagram)))
        max_lt = float(np.max(lifetimes))
        mean_lt = float(np.mean(lifetimes))
        sum_lt = float(np.sum(lifetimes))
        count = float(lifetimes.size)
        return (max_lt, mean_lt, sum_lt, count)

    images: List[np.ndarray] = []
    for d in range(min(len(dgms), maxdim + 1)):
        dgm = dgms[d]
        if return_stats:
            stats_components.extend(_diagram_stats(dgm))
        if dgm is None or len(dgm) == 0:
            images.append(np.zeros((pixels[0] * pixels[1]), dtype=np.float32))
        else:
            try:
                img = pi.transform(dgm)
                images.append(img.astype(np.float32, copy=False).ravel())
            except Exception:
                images.append(np.zeros((pixels[0] * pixels[1]), dtype=np.float32))
    if not images:
        return None
    image = np.concatenate(images, axis=0).astype(np.float32, copy=False)
    if return_stats:
        return image, np.asarray(stats_components, dtype=np.float32) if stats_components else np.zeros(
            (4 * (maxdim + 1),), dtype=np.float32
        )
    return image


def _member_plm_vector(member: Dict[str, Any]) -> Optional[np.ndarray]:
    data = member.get("plm_mean")
    if data is None:
        # Canonical key fallback
        data = member.get("plm_vec")
        if data is None:
            return None
    try:
        vec = np.asarray(list(data), dtype=np.float32)
    except Exception:
        return None
    if vec.ndim != 1:
        return None
    return vec


def _member_fpocket_vector(member: Dict[str, Any]) -> Optional[np.ndarray]:
    if member.get("fpocket_vector") is not None:
        try:
            vec = np.asarray(list(member["fpocket_vector"]), dtype=np.float32)
        except Exception:
            vec = None
        else:
            if vec is not None and vec.ndim == 1:
                return vec
    # Canonical geometric vector fallback
    if member.get("geom_vec") is not None:
        try:
            vec2 = np.asarray(list(member["geom_vec"]), dtype=np.float32)
        except Exception:
            vec2 = None
        else:
            if vec2 is not None and vec2.ndim == 1:
                return vec2
    return _fpocket_vector_from_dict(member.get("fpocket"))


def _member_combined_vector(member: Dict[str, Any]) -> Optional[np.ndarray]:
    data = member.get("tabular_features")
    if data is None:
        # Canonical fused vector fallback
        data = member.get("fused_vec")
        if data is None:
            return None
    try:
        vec = np.asarray(list(data), dtype=np.float32)
    except Exception:
        return None
    if vec.ndim != 1:
        return None
    return vec


def _annotate_lane_features(
    cluster: dict,
    *,
    automl_dir: Optional[str],
    feature_dimensions: Optional[Dict[str, int]],
    geom_reducer: str = "mean",
    geom_mode: str = "augment",
    total_conformers: int = 1,
) -> None:
    members = cluster.get("members", []) or []
    total_conformers = max(1, int(total_conformers))

    plm_vectors = [vec for vec in (_member_plm_vector(m) for m in members) if vec is not None]
    fpocket_vectors = [vec for vec in (_member_fpocket_vector(m) for m in members) if vec is not None]
    combined_vectors = [vec for vec in (_member_combined_vector(m) for m in members) if vec is not None]

    plm_mean = _mean_stack(plm_vectors)
    gr = geom_reducer.lower().strip() if isinstance(geom_reducer, str) else "mode"
    # Base fpocket pooling (19-D): default to MODE (mean deprecated)
    base_label = "mode"
    fp_mean_19 = _mode_stack(fpocket_vectors)
    fp_ph_vec: Optional[np.ndarray] = None
    ph_stats: Optional[np.ndarray] = None
    # PH normalization and mixing controls
    try:
        ph_norm_mode = (os.environ.get("ALLOFLOW_LITE_PH_NORM", "l2") or "l2").strip().lower()
    except Exception:
        ph_norm_mode = "l2"
    try:
        ph_alpha = float(os.environ.get("ALLOFLOW_LITE_PH_ALPHA") or 0.3)
    except Exception:
        ph_alpha = 0.3
    conformers_present = {m.get("conformer_id") for m in members if m.get("conformer_id") is not None}
    vote_fraction_est = float(len(conformers_present)) / float(total_conformers)

    if gr in {"mode", "vote", "vote_mode"}:
        # Unweighted mode voting per feature; uses median fallback
        fp_ph_vec = None
        base_label = "mode"
        # Optional weights available but unweighted mode is default
        fp_mean_19 = _mode_stack(fpocket_vectors)
    elif gr in {"mode_w", "vote_w", "weighted_mode"}:
        try:
            member_probs = [float(m.get("probability", 0.0) or 0.0) for m in members]
        except Exception:
            member_probs = []
        fp_mean_19 = _mode_stack(fpocket_vectors, weights=member_probs or None)
        base_label = "mode_w"
    elif gr in {"ph", "ph_ripser", "ph_ripser_pi", "ripser_pi"}:
        # Select member vectors for PH with noise guards
        try:
            import os as _os
            min_members = int((_os.environ.get("ALLOFLOW_LITE_PH_MIN_MEMBERS") or 3))
            topk = int((_os.environ.get("ALLOFLOW_LITE_PH_TOPK") or 0))
            if min_members < 2:
                min_members = 2
        except Exception:
            min_members, topk = 3, 0
        pairs = [ (m, v) for m, v in zip(members, fpocket_vectors) if v is not None ]
        if topk and topk > 0 and len(pairs) > topk:
            try:
                pairs.sort(key=lambda mv: float(mv[0].get("probability", 0.0) or 0.0), reverse=True)
            except Exception:
                pass
            pairs = pairs[:topk]
        selected = [v for _, v in pairs]
        if len(selected) >= min_members:
            ph_result = _ph_ripser_pi(selected, return_stats=True)
            if isinstance(ph_result, tuple):
                fp_ph_vec, ph_stats = ph_result
            else:
                fp_ph_vec = ph_result
                ph_stats = None
        else:
            fp_ph_vec = None
            ph_stats = None
        # Force MODE as base for PH path (mean deprecated)
        base_label = "mode_w" if gr in {"mode_w", "vote_w", "weighted_mode"} else "mode"
    else:
        # Treat unknown/mean as mode
        base_label = "mode"
        ph_stats = None

    try:
        ph_persist_thresh = float(os.environ.get("ALLOFLOW_LITE_PH_PERSIST_MIN", "0.25"))
    except Exception:
        ph_persist_thresh = 0.25
    try:
        ph_norm_thresh = float(os.environ.get("ALLOFLOW_LITE_PH_MIN_NORM", "0.05"))
    except Exception:
        ph_norm_thresh = 0.05

    ph_norm_value = None
    if isinstance(fp_ph_vec, np.ndarray):
        try:
            ph_norm_value = float(np.linalg.norm(fp_ph_vec))
        except Exception:
            ph_norm_value = None

    ph_enabled = True
    if fp_ph_vec is not None:
        if vote_fraction_est < ph_persist_thresh:
            fp_ph_vec = None
            ph_enabled = False
        elif ph_norm_value is not None and ph_norm_value < ph_norm_thresh:
            fp_ph_vec = None
            ph_enabled = False
    else:
        ph_enabled = False

    # Compose geom_vec according to mode
    # Always preserve fpocket chemistry/biology by augmenting with PH (never replace)
    mode = "augment"
    fpocket_mean = None
    reducer_used = base_label  # sensible default; refined below when PH present
    if mode == "augment":
        if fp_mean_19 is not None and fp_ph_vec is not None:
            # Normalize and scale PH before concatenation
            try:
                vec = fp_ph_vec.astype(np.float32, copy=False)
                if ph_norm_mode in {"l2", "2"}:
                    denom = float(np.linalg.norm(vec))
                    if denom > 0:
                        vec = vec / denom
                elif ph_norm_mode in {"l1", "1"}:
                    denom = float(np.sum(np.abs(vec)))
                    if denom > 0:
                        vec = vec / denom
                # else: no normalization
                vec = vec * float(ph_alpha)
                fpocket_mean = np.concatenate((fp_mean_19, vec)).astype(np.float32, copy=False)
            except Exception:
                fpocket_mean = np.concatenate((fp_mean_19, fp_ph_vec)).astype(np.float32, copy=False)
            # record base+ph tag
            reducer_used = f"{base_label}+ph_ripser_pi"
        elif fp_mean_19 is not None:
            fpocket_mean = fp_mean_19
            reducer_used = base_label
        elif fp_ph_vec is not None:
            fpocket_mean = fp_ph_vec
            reducer_used = "ph_ripser_pi"
    else:  # replace
        if fp_ph_vec is not None:
            fpocket_mean = fp_ph_vec
            reducer_used = "ph_ripser_pi"
        else:
            fpocket_mean = fp_mean_19
            reducer_used = base_label
    combined_mean = _mean_stack(combined_vectors)

    if combined_mean is None and plm_mean is not None and fpocket_mean is not None:
        combined_mean = np.concatenate((plm_mean, fpocket_mean)).astype(np.float32, copy=False)

    # Canonical lane keys (preferred)
    cluster["plm_vec"] = plm_mean.tolist() if plm_mean is not None else None
    cluster["geom_vec"] = fpocket_mean.tolist() if fpocket_mean is not None else None
    cluster["fused_vec"] = combined_mean.tolist() if combined_mean is not None else None

    # Legacy aliases for backward compatibility
    cluster["lane_plm_mean"] = plm_mean.tolist() if plm_mean is not None else None
    cluster["lane_fpocket_mean"] = fpocket_mean.tolist() if fpocket_mean is not None else None
    cluster["automl_features"] = combined_mean.tolist() if combined_mean is not None else None

    if automl_dir is not None:
        cluster.setdefault("automl_dir", automl_dir)
    # Merge legacy dims with canonical dims inferred from vectors
    dims_out: Dict[str, int] = {}
    if feature_dimensions:
        try:
            dims_out.update({str(k): int(v) for k, v in feature_dimensions.items()})
        except Exception:
            pass
    try:
        if cluster.get("plm_vec") is not None:
            dims_out.setdefault("plm_dim", int(len(cluster["plm_vec"])) )
        if cluster.get("geom_vec") is not None:
            dims_out.setdefault("geom_dim", int(len(cluster["geom_vec"])) )
        if cluster.get("fused_vec") is not None:
            dims_out.setdefault("fused_dim", int(len(cluster["fused_vec"])) )
    except Exception:
        pass
    if dims_out:
        cluster.setdefault("lane_feature_dims", dims_out)

    # Lane descriptors for clarity
    lanes_meta = cluster.setdefault("lanes", {})
    lanes_meta.setdefault("plm", {"model": "ProtBERT", "pooling": "mean"})
    geom_meta = lanes_meta.setdefault("geom", {"source": "fpocket", "reducer": reducer_used, "mode": mode})
    geom_meta.setdefault("ph_enabled", bool(ph_enabled))
    geom_meta.setdefault("vote_fraction_est", float(vote_fraction_est))
    if ph_norm_value is not None:
        geom_meta.setdefault("ph_norm_value", float(ph_norm_value))
    if ph_stats is not None:
        try:
            geom_meta.setdefault("ph_stats", np.asarray(ph_stats, dtype=float).tolist())
        except Exception:
            geom_meta.setdefault("ph_stats", ph_stats if isinstance(ph_stats, list) else None)
    if fp_ph_vec is not None:
        try:
            geom_meta.setdefault("ph_norm", ph_norm_mode)
            geom_meta.setdefault("ph_alpha", float(ph_alpha))
        except Exception:
            pass


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return 0.0 if union == 0 else inter / union


def pockets_from_deepallo_results(results_by_conformer: Dict[str, dict]) -> PocketCollection:
    """Convert DeepAllo JSON results into typed pockets grouped by conformer."""

    pockets_by_conf: Dict[str, List[Pocket]] = {}
    automl_dir: Optional[str] = None
    feature_dims: Dict[str, int] = {}

    for conf_id, res in results_by_conformer.items():
        pockets_by_conf[conf_id] = []
        meta = res.get("meta") or {}
        if automl_dir is None:
            maybe_dir = meta.get("automl_dir")
            if maybe_dir:
                automl_dir = str(maybe_dir)
        if not feature_dims:
            dims = meta.get("feature_dimensions")
            if isinstance(dims, dict):
                for key, value in dims.items():
                    try:
                        feature_dims[str(key)] = int(value)
                    except (TypeError, ValueError):
                        continue
            dims2 = meta.get("lane_dimensions")
            if isinstance(dims2, dict):
                for key, value in dims2.items():
                    try:
                        feature_dims[str(key)] = int(value)
                    except (TypeError, ValueError):
                        continue

        for p in res.get("pockets", []):
            fpocket_raw = p.get("fpocket_features")
            fpocket_feats = (
                {str(k): float(v) for k, v in fpocket_raw.items()}
                if isinstance(fpocket_raw, dict)
                else None
            )
            pockets_by_conf[conf_id].append(
                Pocket(
                    conformer_id=conf_id,
                    index=int(p.get("index", -1)),
                    probability=float(p.get("probability", 0.0)),
                    residue_indices=[str(x) for x in p.get("residue_indices", [])],
                    centroid=tuple(p["centroid"]) if p.get("centroid") else None,  # type: ignore[assignment]
                    size_atoms=int(p.get("size_atoms", 0)) if p.get("size_atoms") is not None else None,
                    fpocket_features=fpocket_feats,
                    # Prefer canonical fields; fallback to legacy
                    plm_feature_mean=_coerce_float_list(p.get("plm_vec") or p.get("plm_feature_mean")),
                    tabular_features=_coerce_float_list(p.get("fused_vec") or p.get("tabular_features")),
                    fpocket_vector=_coerce_float_list(p.get("geom_vec") or p.get("fpocket_vector")),
                )
            )

    return PocketCollection(by_conformer=pockets_by_conf, automl_dir=automl_dir, feature_dimensions=feature_dims)


def _centroid_distance(a: Optional[Tuple[float, float, float]], b: Optional[Tuple[float, float, float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def cluster_pockets(
    pockets_by_conformer: Dict[str, List[Pocket]],
    jaccard_threshold: float = 0.4,
    center_distance_threshold: Optional[float] = None,
    *,
    automl_dir: Optional[str] = None,
    feature_dimensions: Optional[Dict[str, int]] = None,
    geom_reducer: str = "mean",
    geom_mode: str = "augment",
) -> List[dict]:
    """Greedy clustering of pockets across conformers by residue-set overlap.

    - Two pockets join the same cluster if J(residues) >= jaccard_threshold.
    - Optional centroid gating via ``center_distance_threshold`` filters merges that
      are geometrically distant despite residue overlap.
    - Persistence is the fraction of conformers represented in a cluster.
    - Cluster score is summarized by mean and max probability across members.
    - Cluster center is the mean of available member centroids (if any).
    - Lane annotations (fpocket + PLM) are aggregated so downstream scorers can
      mimic DeepAllo's two-lane AutoML head.
    """
    feature_dimensions = feature_dimensions or {}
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
                        "residue_indices": list(p.residue_indices),
                        "plm_mean": list(p.plm_feature_mean) if p.plm_feature_mean is not None else None,
                        "tabular_features": list(p.tabular_features) if p.tabular_features is not None else None,
                        "fpocket_vector": list(p.fpocket_vector) if p.fpocket_vector is not None else None,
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
                    "residue_indices": list(p.residue_indices),
                    "plm_mean": list(p.plm_feature_mean) if p.plm_feature_mean is not None else None,
                    "tabular_features": list(p.tabular_features) if p.tabular_features is not None else None,
                    "fpocket_vector": list(p.fpocket_vector) if p.fpocket_vector is not None else None,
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
    for cluster in clusters:
        _annotate_lane_features(
            cluster,
            automl_dir=automl_dir,
            feature_dimensions=feature_dimensions,
            geom_reducer=geom_reducer,
            geom_mode=geom_mode,
            total_conformers=len(pockets_by_conformer),
        )

    conf_count = max(1, len(pockets_by_conformer))
    for i, cl in enumerate(clusters):
        conformers_present = {m["conformer_id"] for m in cl["members"]}
        cl["persistence"] = float(len(conformers_present) / conf_count)
        cl["vote_count"] = len(conformers_present)
        cl["member_count"] = len(cl["members"])
        cl["id"] = f"cluster_{i+1:03d}"
        cl["n_conformers"] = conf_count
        # centroid RMS spread for diagnostics
        try:
            center = cl.get("center")
            pts = [m.get("centroid") for m in cl.get("members", []) if m.get("centroid") is not None]
            if center and pts:
                import math as _math
                cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
                acc = 0.0
                for p in pts:
                    dx = float(p[0]) - cx
                    dy = float(p[1]) - cy
                    dz = float(p[2]) - cz
                    acc += dx*dx + dy*dy + dz*dz
                cl["center_spread"] = float(_math.sqrt(acc / len(pts)))
            else:
                cl["center_spread"] = None
        except Exception:
            cl["center_spread"] = None

    return clusters


_BLEND_WEIGHT_KEYS = ("persistence", "prob_mean", "prob_max", "vote", "fpocket_score")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_LGBM_MODEL = _REPO_ROOT / "models" / "rankers" / "lgbm_phase0.txt"

_LGBM_CACHE: Dict[str, object] = {"path": None, "model": None, "feature_order": ()}
_AUTOML_CACHE: Dict[str, object] = {"path": None, "predictor": None}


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


def _load_automl_predictor(model_dir: Path):
    resolved = model_dir.resolve()
    path_str = str(resolved)
    cached_path = _AUTOML_CACHE["path"]
    if cached_path == path_str:
        return _AUTOML_CACHE["predictor"]

    if not resolved.exists():
        raise FileNotFoundError(
            f"AutoML predictor directory not found at {resolved}. "
            "Fetch the vendor assets via scripts/fetch_deepallo_assets.py "
            "or export ALLOFLOW_LITE_AUTOML_DIR."
        )

    try:
        from autogluon.tabular import TabularPredictor  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "AutoGluon is required for ALLOFLOW_LITE_RANKER=automl. "
            "Install autogluon.tabular per requirements-lite-gpu.txt."
        ) from exc

    predictor = TabularPredictor.load(str(resolved))
    _AUTOML_CACHE["path"] = path_str
    _AUTOML_CACHE["predictor"] = predictor
    return predictor


def _score_clusters_automl(clusters: List[dict]) -> List[dict]:
    if not clusters:
        return clusters

    automl_path: Optional[Path] = None
    env_override = os.environ.get("ALLOFLOW_LITE_AUTOML_DIR")
    if env_override:
        automl_path = Path(env_override)
    else:
        for cluster in clusters:
            raw = cluster.get("automl_dir")
            if raw:
                automl_path = Path(str(raw))
                break
    if automl_path is None:
        raise RuntimeError(
            "Unable to locate AutoML predictor path for automl ranking. "
            "Set ALLOFLOW_LITE_AUTOML_DIR or ensure DeepAllo metadata "
            "includes automl_dir."
        )

    predictor = _load_automl_predictor(automl_path)

    feature_vectors: List[List[float]] = []
    cluster_refs: List[dict] = []
    for cluster in clusters:
        vector = cluster.get("automl_features")
        if vector is None:
            continue
        feature_vectors.append([float(v) for v in vector])
        cluster_refs.append(cluster)

    if not feature_vectors:
        raise RuntimeError(
            "No automl_features found in clusters; cannot score with AutoML in strict mode."
        )

    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore

    matrix = np.asarray(feature_vectors, dtype=np.float32)
    columns = [str(i) for i in range(1, matrix.shape[1] + 1)]
    df = pd.DataFrame(matrix, columns=columns)

    # Dimension validation to catch mismatched feature configurations (e.g., PH vs MODE)
    expected_dim: Optional[int] = None
    try:
        # AutoGluon 1.x exposes feature_metadata on the predictor
        expected_dim = len(getattr(predictor, "feature_metadata").get_features())  # type: ignore[attr-defined]
    except Exception:
        # Fallback to learner/trainer internals if available
        learner = getattr(predictor, "_learner", None)
        trainer = learner.load_trainer() if learner is not None else None  # type: ignore[attr-defined]
        fm = getattr(trainer, "feature_metadata", None)
        if fm is not None:
            expected_dim = len(fm.get_features())
    if expected_dim is not None and int(expected_dim) != int(df.shape[1]):
        raise RuntimeError(
            "AutoML feature dimension mismatch: model expects "
            f"{int(expected_dim)} features but received {int(df.shape[1])}. "
            "Use the correct head for the active geometry lane (MODE vs PH) and fused_vec construction."
        )
    proba = predictor.predict_proba(df)
    if hasattr(proba, "to_numpy"):
        scores = proba.to_numpy()[:, 1]
    else:
        scores = np.asarray(proba)[:, 1]

    for cluster, score in zip(cluster_refs, scores):
        cluster["rank_score"] = float(score)

    for cluster in clusters:
        cluster.setdefault("rank_score", None)

    return sorted(clusters, key=lambda c: c.get("rank_score", 0.0) or 0.0, reverse=True)


def rank_clusters(clusters: List[dict]) -> List[dict]:
    """Score/rank clusters according to ``ALLOFLOW_LITE_RANKER``.

    Supported values:
      • ``automl`` (default): vendor AutoGluon predictor.
      • ``lightgbm``: LambdaRank booster (``ALLOFLOW_LITE_LGBM_PATH`` override).

    Any failure in the requested strategy emits a warning and falls back to the
    next tier (AutoML → probability heuristic).
    """

    def _probability_fallback() -> List[dict]:
        for cluster in clusters:
            cluster.setdefault("rank_score", None)
        return sorted(
            clusters,
            key=lambda c: (
                c.get("probability_mean", 0.0),
                c.get("probability_max", 0.0),
                c.get("persistence", 0.0),
            ),
            reverse=True,
        )

    ranker = os.environ.get("ALLOFLOW_LITE_RANKER", "automl").strip().lower()
    if ranker in {"probability", "prob", "simple"}:
        return _probability_fallback()
    if ranker == "lightgbm":
        return _score_clusters_lightgbm(clusters)
    if ranker == "automl":
        return _score_clusters_automl(clusters)
    raise RuntimeError(f"Unknown ALLOFLOW_LITE_RANKER='{ranker}'. Expected one of: automl, lightgbm, probability.")
