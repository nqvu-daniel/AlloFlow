from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from alloflow_lite.deepallo_api import FPOCKET_FEATURE_NAMES
from alloflow_lite.eval import evaluate
from alloflow_lite.features import CLUSTER_FEATURE_NAMES, cluster_feature_dict

from .targets import Target


def to_residue_set(residue_indices: Iterable[str]) -> Set[str]:
    return {str(r).strip() for r in residue_indices if str(r).strip()}


def load_truth_sets(truth_path: Path) -> List[Set[str]]:
    data = json.loads(truth_path.read_text())
    if isinstance(data, dict) and "sites" in data:
        return [to_residue_set(site.get("residue_indices", [])) for site in data["sites"]]
    if isinstance(data, list):
        return [to_residue_set(site) for site in data]
    raise ValueError("Truth file must contain either {'sites': [...]} or a list of residue sets.")


def best_overlap_metrics(pred: Set[str], truths: Sequence[Set[str]]) -> Tuple[float, int, int]:
    best_j = 0.0
    best_inter = 0
    best_truth_size = 0
    for truth in truths:
        if not truth:
            continue
        inter = len(pred & truth)
        if inter == 0:
            continue
        union = len(pred | truth)
        if union == 0:
            continue
        score = inter / union
        if score > best_j:
            best_j = score
            best_inter = inter
            best_truth_size = len(truth)
    return best_j, best_inter, best_truth_size


def _collect_cluster_rows(
    target_name: str,
    clusters: Sequence[dict],
    truths: Sequence[Set[str]],
    jaccard_threshold: float,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for rank_idx, cluster in enumerate(clusters, start=1):
        residue_union = to_residue_set(cluster.get("residue_union", []))
        residues_str = ",".join(sorted(residue_union))
        best_j, best_inter, best_truth_size = best_overlap_metrics(residue_union, truths)
        predicted_size = len(residue_union)
        precision = (best_inter / predicted_size) if predicted_size else 0.0
        recall = (best_inter / best_truth_size) if best_truth_size else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else 0.0
        members: List[dict] = list(cluster.get("members", []))
        probs = [
            float(member.get("probability", 0.0))
            for member in members
            if member.get("probability") is not None
        ]
        conformers = sorted({str(member.get("conformer_id")) for member in members if member.get("conformer_id")})

        feature_values = cluster_feature_dict(cluster)

        row: Dict[str, object] = {
            "target": target_name,
            "source": "aggregate",
            "rank": rank_idx,
            "cluster_id": cluster.get("id"),
            "residue_count": predicted_size,
            "residue_indices": residues_str,
            "best_jaccard": best_j,
            "hit_at_threshold": 1 if best_j >= jaccard_threshold else 0,
            "best_overlap_count": best_inter,
            "best_truth_size": best_truth_size,
            "best_precision": precision,
            "best_recall": recall,
            "best_f1": f1,
            "probability_max_member": max(probs) if probs else None,
            "conformers": ";".join(conformers),
            "member_probabilities": ";".join(f"{prob:.4f}" for prob in probs) if probs else "",
        }
        for key in CLUSTER_FEATURE_NAMES:
            row[key] = feature_values.get(key)
        rows.append(row)
    return rows


def _collect_baseline_rows(
    target_name: str,
    pockets: Sequence[dict],
    truths: Sequence[Set[str]],
    jaccard_threshold: float,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for rank_idx, pocket in enumerate(pockets, start=1):
        residue_set = to_residue_set(pocket.get("residue_indices", []))
        residues_str = ",".join(sorted(residue_set))
        best_j, best_inter, best_truth_size = best_overlap_metrics(residue_set, truths)
        predicted_size = len(residue_set)
        precision = (best_inter / predicted_size) if predicted_size else 0.0
        recall = (best_inter / best_truth_size) if best_truth_size else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else 0.0
        fpocket = pocket.get("fpocket_features") or {}
        row: Dict[str, object] = {
            "target": target_name,
            "source": "baseline",
            "rank": rank_idx,
            "pocket_index": pocket.get("index"),
            "residue_count": predicted_size,
            "residue_indices": residues_str,
            "best_jaccard": best_j,
            "hit_at_threshold": 1 if best_j >= jaccard_threshold else 0,
            "best_overlap_count": best_inter,
            "best_truth_size": best_truth_size,
            "best_precision": precision,
            "best_recall": recall,
            "best_f1": f1,
            "probability_mean": pocket.get("probability"),
            "probability_max": pocket.get("probability"),
            "probability_std": 0.0,
            "probability_min": pocket.get("probability"),
            "probability_max_member": pocket.get("probability"),
            "size_atoms_mean": pocket.get("size_atoms"),
            "size_atoms_max": pocket.get("size_atoms"),
            "size_atoms_min": pocket.get("size_atoms"),
            "conformers": "baseline",
            "member_probabilities": f"{float(pocket.get('probability', 0.0)):.4f}",
            "pocket_file": pocket.get("pocket_file"),
        }
        for name in FPOCKET_FEATURE_NAMES:
            key = f"fpocket_{name}"
            if isinstance(fpocket, dict) and name in fpocket:
                row[key] = fpocket[name]
        rows.append(row)
    return rows


def _build_feature_rows(
    target: Target,
    aggregate_path: Path,
    baseline_path: Optional[Path],
    truth_path: Path,
    jaccard_threshold: float,
) -> List[Dict[str, object]]:
    truths = load_truth_sets(truth_path)
    if not truths:
        return []
    rows: List[Dict[str, object]] = []
    aggregate_raw = json.loads(aggregate_path.read_text())
    clusters = aggregate_raw.get("clusters", [])
    rows.extend(_collect_cluster_rows(target.name, clusters, truths, jaccard_threshold))
    if baseline_path and baseline_path.exists():
        baseline_raw = json.loads(baseline_path.read_text())
        pockets = baseline_raw.get("pockets", [])
        rows.extend(_collect_baseline_rows(target.name, pockets, truths, jaccard_threshold))
    return rows


def export_feature_tables(
    targets: Sequence[Target],
    *,
    poc_dir: Path,
    vendor_dir: Path,
    truth_map: Dict[str, Path],
    jaccard_threshold: float,
    features_root: Path,
) -> None:
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "pandas is required to export feature tables. Install via `pip install pandas`."
        ) from exc

    features_root.mkdir(parents=True, exist_ok=True)
    for target in targets:
        truth_path = truth_map.get(target.name)
        if truth_path is None or not truth_path.exists():
            continue
        aggregate_path = poc_dir / target.name / "aggregate.json"
        if not aggregate_path.exists():
            continue
        baseline_path = vendor_dir / f"{target.name}_deepallo.json"
        rows = _build_feature_rows(
            target,
            aggregate_path,
            baseline_path if baseline_path.exists() else None,
            truth_path,
            jaccard_threshold,
        )
        if not rows:
            continue
        df = pd.DataFrame(rows)
        out_path = features_root / f"{target.name}.parquet"
        try:
            df.to_parquet(out_path, index=False)
        except Exception as exc:  # pragma: no cover - depends on engine availability
            raise RuntimeError(
                "Failed to write Parquet file. Install `pyarrow` (e.g., `pip install pyarrow`)."
            ) from exc
        rel = out_path.relative_to(features_root.parent)
        print(f"[Phase0] Feature table written to {rel}")


def _gather_metrics(values: Iterable[Dict[str, float]]) -> Dict[str, float]:
    materialised: List[Dict[str, float]] = [v for v in values if v]
    if not materialised:
        return {}
    sums: Dict[str, List[float]] = {}
    for metrics in materialised:
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                sums.setdefault(key, []).append(float(value))
    return {key: sum(vals) / len(vals) for key, vals in sums.items() if vals}


def aggregate_reports(
    targets: Sequence[Target],
    *,
    poc_dir: Path,
    vendor_dir: Path,
    truth_map: Dict[str, Path],
    topk: Sequence[int],
    jaccard_threshold: float,
) -> Dict[str, object]:
    report: Dict[str, object] = {"targets": {}, "summary": {}}
    aggregate_metrics: List[Dict[str, float]] = []
    baseline_metrics: List[Dict[str, float]] = []
    missing = {"aggregate": [], "baseline": [], "truth": []}

    for target in targets:
        aggregate_path = poc_dir / target.name / "aggregate.json"
        if not aggregate_path.exists():
            missing["aggregate"].append(target.name)
            continue

        baseline_path = vendor_dir / f"{target.name}_deepallo.json"
        if not baseline_path.exists():
            baseline_path = None
            missing["baseline"].append(target.name)

        truth_path = truth_map.get(target.name)
        if not truth_path or not truth_path.exists():
            missing["truth"].append(target.name)
            continue

        result = evaluate(
            aggregate_path,
            baseline_path=baseline_path,
            truth_path=truth_path,
            topk=topk,
            jaccard_threshold=jaccard_threshold,
        )
        report["targets"][target.name] = result
        aggregate_metrics.append(result.get("aggregate", {}))
        if baseline_path is not None and "baseline" in result:
            baseline_metrics.append(result["baseline"])

    summary = {
        "aggregate_mean": _gather_metrics(aggregate_metrics),
        "baseline_mean": _gather_metrics(baseline_metrics),
        "missing": missing,
    }
    report["summary"] = summary
    return report
