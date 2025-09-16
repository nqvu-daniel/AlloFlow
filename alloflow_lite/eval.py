"""Evaluation utilities for AlloFlow-Lite (NMA) PoC.

Computes top-k hit rates against provided ground-truth residue sets for both
the aggregated pocket clusters and an optional single-structure baseline.
Designed to keep Phase-0 experiments reproducible without external services.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _to_residue_set(residue_indices: Iterable[str]) -> Set[str]:
    return {str(r).strip() for r in residue_indices if str(r).strip()}


def _best_jaccard(pred: Set[str], truths: Sequence[Set[str]]) -> float:
    if not pred or not truths:
        return 0.0
    best = 0.0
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
        if score > best:
            best = score
    return best


def _evaluate_predictions(
    residue_sets: Sequence[Set[str]],
    truths: Sequence[Set[str]],
    ks: Sequence[int],
    jaccard_threshold: float,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    if not residue_sets:
        for k in ks:
            metrics[f"top{k}_hit"] = 0.0
        metrics["best_jaccard"] = 0.0
        return metrics

    best = 0.0
    for res in residue_sets:
        cur = _best_jaccard(res, truths)
        if cur > best:
            best = cur
    metrics["best_jaccard"] = best

    for k in ks:
        top = residue_sets[: min(k, len(residue_sets))]
        hit = 0.0
        for res in top:
            if _best_jaccard(res, truths) >= jaccard_threshold:
                hit = 1.0
                break
        metrics[f"top{k}_hit"] = hit

    return metrics


def evaluate(
    aggregate_path: Path,
    *,
    baseline_path: Optional[Path] = None,
    truth_path: Path,
    topk: Sequence[int] = (1, 3),
    jaccard_threshold: float = 0.4,
) -> Dict[str, Dict[str, float]]:
    truths_raw = _load_json(truth_path)
    if isinstance(truths_raw, dict) and "sites" in truths_raw:
        truth_sets = [_to_residue_set(site.get("residue_indices", [])) for site in truths_raw["sites"]]
    elif isinstance(truths_raw, list):
        truth_sets = [_to_residue_set(site) for site in truths_raw]
    else:
        raise ValueError("Truth file must contain either {'sites': [...]} or a list of residue sets.")

    aggregate_raw = _load_json(aggregate_path)
    clusters = aggregate_raw.get("clusters", [])
    agg_residue_sets = [_to_residue_set(c.get("residue_union", [])) for c in clusters]
    agg_metrics = _evaluate_predictions(agg_residue_sets, truth_sets, topk, jaccard_threshold)
    agg_metrics["cluster_count"] = float(len(clusters))
    if clusters:
        persistence_vals = [float(c.get("persistence", 0.0)) for c in clusters]
        agg_metrics["persistence_mean"] = sum(persistence_vals) / len(persistence_vals)
        agg_metrics["persistence_max"] = max(persistence_vals)
    else:
        agg_metrics["persistence_mean"] = 0.0
        agg_metrics["persistence_max"] = 0.0

    result: Dict[str, Dict[str, float]] = {"aggregate": agg_metrics}

    if baseline_path is not None:
        baseline_raw = _load_json(baseline_path)
        pockets = baseline_raw.get("pockets", [])
        base_residue_sets = [_to_residue_set(p.get("residue_indices", [])) for p in pockets]
        base_metrics = _evaluate_predictions(base_residue_sets, truth_sets, topk, jaccard_threshold)
        base_metrics["pocket_count"] = float(len(pockets))
        result["baseline"] = base_metrics

    result["meta"] = {
        "aggregate_path": str(aggregate_path.resolve()),
        "baseline_path": str(baseline_path.resolve()) if baseline_path else None,
        "truth_path": str(truth_path.resolve()),
        "topk": list(topk),
        "jaccard_threshold": jaccard_threshold,
    }
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate AlloFlow-Lite aggregate vs baseline")
    parser.add_argument("--aggregate", required=True, help="Path to aggregate.json from run_poc")
    parser.add_argument("--truth", required=True, help="JSON file with ground-truth residue sets")
    parser.add_argument("--baseline", help="Optional DeepAllo JSON result for original structure")
    parser.add_argument("--out", help="Write evaluation JSON to this path instead of stdout")
    parser.add_argument(
        "--topk",
        default="1,3",
        help="Comma-separated list of top-k cutoffs to evaluate (default: 1,3)",
    )
    parser.add_argument(
        "--jaccard",
        type=float,
        default=0.4,
        help="Minimum Jaccard overlap to count as a hit (default: 0.4)",
    )
    args = parser.parse_args(argv)

    topk = tuple(int(x) for x in args.topk.split(",") if x.strip())
    agg_path = Path(args.aggregate)
    truth_path = Path(args.truth)
    baseline_path = Path(args.baseline) if args.baseline else None

    report = evaluate(
        agg_path,
        baseline_path=baseline_path,
        truth_path=truth_path,
        topk=topk,
        jaccard_threshold=args.jaccard,
    )

    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
