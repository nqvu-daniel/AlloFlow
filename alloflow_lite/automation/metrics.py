from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .reports import best_overlap_metrics, load_truth_sets, to_residue_set
from .targets import Target

_EVALUATION_FN = None


def _load_vendor_evaluation() -> Optional[callable]:
    global _EVALUATION_FN
    if _EVALUATION_FN is not None:
        return _EVALUATION_FN

    vendor_eval_path = (
        Path(__file__).resolve().parents[2]
        / "vendor"
        / "deepallo-main"
        / "utils"
        / "evaluation.py"
    )
    if not vendor_eval_path.exists():
        return None

    spec = importlib.util.spec_from_file_location("deepallo_evaluation", vendor_eval_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _EVALUATION_FN = getattr(module, "evaluation", None)
    return _EVALUATION_FN


def _collect_labels_for_clusters(
    clusters: Sequence[dict],
    truths: Sequence[Iterable[str]],
    jaccard_threshold: float,
) -> List[int]:
    labels: List[int] = []
    for cluster in clusters:
        residues = to_residue_set(cluster.get("residue_union", []))
        best_j, _, _ = best_overlap_metrics(residues, truths)
        labels.append(1 if best_j >= jaccard_threshold else 0)
    return labels


def _collect_labels_for_pockets(
    pockets: Sequence[dict],
    truths: Sequence[Iterable[str]],
    jaccard_threshold: float,
) -> List[int]:
    labels: List[int] = []
    for pocket in pockets:
        residues = to_residue_set(pocket.get("residue_indices", []))
        best_j, _, _ = best_overlap_metrics(residues, truths)
        labels.append(1 if best_j >= jaccard_threshold else 0)
    return labels


def _tally_confusion(truths: Sequence[int], preds: Sequence[int]) -> Tuple[int, int, int, int]:
    tp = sum(1 for t, p in zip(truths, preds) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(truths, preds) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(truths, preds) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(truths, preds) if t == 1 and p == 0)
    return tp, fp, tn, fn


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _manual_metrics(truths: Sequence[int], preds: Sequence[int]) -> Dict[str, float]:
    tp, fp, tn, fn = _tally_confusion(truths, preds)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    accuracy = _safe_div(tp + tn, tp + fp + fn + tn)
    specificity = _safe_div(tn, tn + fp)
    f1 = _safe_div(2 * precision * recall, precision + recall)

    metrics = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "specificity": specificity,
    }

    # ROC-AUC requires both classes; set to NaN otherwise
    if len(set(truths)) < 2 or len(set(preds)) < 2:
        metrics["roc_auc"] = float("nan")
    else:
        try:
            from sklearn.metrics import roc_auc_score  # type: ignore

            metrics["roc_auc"] = float(roc_auc_score(truths, preds))
        except Exception:
            metrics["roc_auc"] = float("nan")

    metrics["support"] = float(len(truths))
    metrics["positives"] = float(sum(truths))
    return metrics


def _vendor_metrics(truths: Sequence[int], preds: Sequence[int]) -> Dict[str, float]:
    eval_fn = _load_vendor_evaluation()
    if eval_fn is None:
        return _manual_metrics(truths, preds)
    try:
        precision, accuracy, recall, specificity, f1, roc_auc = eval_fn(truths, preds)
        metrics = {
            "precision": float(precision),
            "accuracy": float(accuracy),
            "recall": float(recall),
            "specificity": float(specificity),
            "f1": float(f1),
            "roc_auc": float(roc_auc),
            "support": float(len(truths)),
            "positives": float(sum(truths)),
        }
        return metrics
    except Exception:
        return _manual_metrics(truths, preds)


def compute_confusion_metrics(
    targets: Sequence[Target],
    *,
    poc_dir: Path,
    vendor_dir: Path,
    truth_map: Dict[str, Path],
    jaccard_threshold: float,
) -> Dict[str, Optional[Dict[str, float]]]:
    aggregate_truth: List[int] = []
    aggregate_pred: List[int] = []
    baseline_truth: List[int] = []
    baseline_pred: List[int] = []

    for target in targets:
        truth_path = truth_map.get(target.name)
        if not truth_path or not truth_path.exists():
            continue
        truths = load_truth_sets(truth_path)

        aggregate_path = poc_dir / target.name / "aggregate.json"
        if aggregate_path.exists():
            aggregate_data = json.loads(aggregate_path.read_text())
            clusters = aggregate_data.get("clusters", [])
            truth_labels = _collect_labels_for_clusters(clusters, truths, jaccard_threshold)
            if truth_labels:
                preds = [0] * len(truth_labels)
                preds[0] = 1
                aggregate_truth.extend(truth_labels)
                aggregate_pred.extend(preds)

        baseline_path = vendor_dir / f"{target.name}_deepallo.json"
        if baseline_path.exists():
            baseline_data = json.loads(baseline_path.read_text())
            pockets = baseline_data.get("pockets", [])
            truth_labels = _collect_labels_for_pockets(pockets, truths, jaccard_threshold)
            if truth_labels:
                preds = [0] * len(truth_labels)
                preds[0] = 1
                baseline_truth.extend(truth_labels)
                baseline_pred.extend(preds)

    results: Dict[str, Optional[Dict[str, float]]] = {"aggregate": None, "baseline": None}
    if aggregate_truth:
        results["aggregate"] = _vendor_metrics(aggregate_truth, aggregate_pred)
    if baseline_truth:
        results["baseline"] = _vendor_metrics(baseline_truth, baseline_pred)
    return results
