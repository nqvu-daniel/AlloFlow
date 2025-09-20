"""Optuna-based tuner for AlloFlow-Lite blend ranking weights.

Assumes the Phase-0 artefacts already exist under ``test_results/`` (i.e.,
``scripts/run_phase0_autoeval.py`` has been executed at least once). The tuner
reuses those JSON files, recomputes cluster rank scores in-memory, and evaluates
top-k metrics without re-running fpocket/DeepAllo.

Example usage:

    PYTHONPATH=$PWD python scripts/tune_blend.py --trials 50 \
        --metric top3 --topk 1,3 --out test_results/phase0_blend_optuna.json

To resume or inspect search history, pass ``--study-name``/``--storage`` to
persist the Optuna study.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import optuna
except ImportError as exc:  # pragma: no cover - optional dependency
    raise SystemExit(
        "Optuna is required for blend tuning. Install via `pip install optuna`"
    ) from exc

from alloflow_lite.aggregate import _blend_score  # type: ignore
from alloflow_lite.eval import _evaluate_predictions, _to_residue_set


BLEND_KEYS: Tuple[str, ...] = ("persistence", "prob_mean", "prob_max", "vote", "fpocket_score")


@dataclass(frozen=True)
class Target:
    name: str  # e.g., "3BCR_A"


def _parse_targets(specs: Optional[Sequence[str]], poc_dir: Path) -> List[Target]:
    if specs:
        return [Target(spec.replace(":", "_")) for spec in specs]

    targets: List[Target] = []
    if poc_dir.exists():
        for child in sorted(poc_dir.iterdir()):
            if (child / "aggregate.json").exists():
                targets.append(Target(child.name))
    if not targets:
        raise SystemExit(
            "No Phase-0 artefacts found. Run scripts/run_phase0_autoeval.py first "
            "or pass --targets explicitly."
        )
    return targets


def _load_truth_sets(truth_path: Path) -> List[set[str]]:
    payload = json.loads(truth_path.read_text())
    if isinstance(payload, dict) and "sites" in payload:
        return [_to_residue_set(site.get("residue_indices", [])) for site in payload["sites"]]
    if isinstance(payload, list):
        return [_to_residue_set(site) for site in payload]
    raise ValueError(f"Unexpected truth format in {truth_path}")


def _normalize_weights(raw: Dict[str, float]) -> Dict[str, float]:
    total = sum(max(v, 0.0) for v in raw.values())
    if total <= 1e-9:
        raw = {key: (1.0 if key == "persistence" else 0.0) for key in BLEND_KEYS}
        total = 1.0
    return {key: raw.get(key, 0.0) / total for key in BLEND_KEYS}


def _safe_mean(values: Iterable[float]) -> float:
    data = list(values)
    return sum(data) / len(data) if data else 0.0


def _typical_metric_key(metric: str) -> str:
    if metric.startswith("top"):
        return f"{metric}_hit"
    if metric == "best_jaccard":
        return metric
    raise ValueError(f"Unsupported metric '{metric}'")


def _ensure_topk_contains(metric: str, topk: List[int]) -> List[int]:
    if metric.startswith("top"):
        k = int(metric[3:])
        if k not in topk:
            return topk + [k]
    return topk


def _load_targets(
    targets: Sequence[Target],
    poc_dir: Path,
    truth_dir: Path,
) -> List[Dict[str, object]]:
    cached: List[Dict[str, object]] = []
    for target in targets:
        agg_path = poc_dir / target.name / "aggregate.json"
        truth_path = truth_dir / f"{target.name}_truth.json"
        if not agg_path.exists():
            raise SystemExit(f"Missing aggregate file: {agg_path}")
        if not truth_path.exists():
            raise SystemExit(f"Missing truth file: {truth_path}")

        record = json.loads(agg_path.read_text())
        clusters = record.get("clusters", [])
        truths = _load_truth_sets(truth_path)
        if not clusters:
            continue
        cached.append(
            {
                "name": target.name,
                "clusters": clusters,
                "truth_sets": truths,
            }
        )
    if not cached:
        raise SystemExit("No clusters available for tuning.")
    return cached


def _evaluate_weights(
    dataset: Sequence[Dict[str, object]],
    weights: Dict[str, float],
    *,
    topk: Sequence[int],
    jaccard_threshold: float,
    metric_key: str,
) -> Tuple[float, Dict[str, float], List[Dict[str, object]]]:
    summary_totals: Dict[str, float] = {}
    summary_counts: Dict[str, int] = {}
    per_target: List[Dict[str, object]] = []

    for entry in dataset:
        clusters = copy.deepcopy(entry["clusters"])
        truth_sets = entry["truth_sets"]  # already a list of sets

        for cluster in clusters:
            cluster["rank_score"] = _blend_score(cluster, weights)
        clusters_sorted = sorted(clusters, key=lambda c: c.get("rank_score", 0.0), reverse=True)

        residue_sets = [
            _to_residue_set(cluster.get("residue_union", [])) for cluster in clusters_sorted
        ]
        metrics = _evaluate_predictions(residue_sets, truth_sets, topk, jaccard_threshold)

        per_target.append({"target": entry["name"], "metrics": metrics})

        for key, value in metrics.items():
            if isinstance(value, (float, int)) and not math.isnan(float(value)):
                summary_totals[key] = summary_totals.get(key, 0.0) + float(value)
                summary_counts[key] = summary_counts.get(key, 0) + 1

    summary = {
        key: (summary_totals[key] / summary_counts[key])
        for key in summary_totals
        if summary_counts.get(key, 0)
    }
    objective = summary.get(metric_key, 0.0)
    return objective, summary, per_target


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune blend ranking weights with Optuna")
    parser.add_argument("--targets", nargs="*", help="Optional list of PDB:CHAIN specs (default: autodetect)")
    parser.add_argument("--trials", type=int, default=50, help="Number of Optuna trials (default: 50)")
    parser.add_argument(
        "--metric",
        choices=["top1", "top3", "best_jaccard"],
        default="top3",
        help="Optimization target metric (default: top3)",
    )
    parser.add_argument(
        "--topk",
        default="1,3",
        help="Comma-separated list of k values for top-k metrics (default: 1,3)",
    )
    parser.add_argument(
        "--jaccard",
        type=float,
        default=0.4,
        help="Minimum Jaccard to count as a hit (default: 0.4)",
    )
    parser.add_argument(
        "--study-name",
        help="Optional Optuna study name (use with --storage to resume)",
    )
    parser.add_argument(
        "--storage",
        help="Optuna storage URL (e.g., sqlite:///optuna.db) to persist results",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed for Optuna sampler",
    )
    parser.add_argument(
        "--out",
        default="test_results/phase0_blend_optuna.json",
        help="Where to write the best weights + metrics JSON (default inside test_results)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    poc_dir = repo_root / "test_results" / "POC_alloflow"
    truth_dir = repo_root / "test_results" / "ground_truth"

    targets = _parse_targets(args.targets, poc_dir)
    dataset = _load_targets(targets, poc_dir, truth_dir)

    topk = [int(x) for x in args.topk.split(",") if x.strip()]
    topk = _ensure_topk_contains(args.metric, topk)
    metric_key = _typical_metric_key(args.metric)

    sampler_kwargs = {}
    if args.seed is not None:
        sampler_kwargs["seed"] = args.seed
    sampler = optuna.samplers.TPESampler(**sampler_kwargs)

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=bool(args.study_name and args.storage),
    )

    def objective(trial: optuna.Trial) -> float:
        raw_weights = {
            key: trial.suggest_float(key, 0.0, 1.0) for key in BLEND_KEYS
        }
        weights = _normalize_weights(raw_weights)
        score, summary, _ = _evaluate_weights(
            dataset,
            weights,
            topk=topk,
            jaccard_threshold=args.jaccard,
            metric_key=metric_key,
        )
        trial.set_user_attr("weights", weights)
        for key, value in summary.items():
            trial.set_user_attr(f"mean_{key}", value)
        return score

    study.optimize(objective, n_trials=args.trials, show_progress_bar=True)

    best_trial = study.best_trial
    best_weights = _normalize_weights({key: best_trial.params.get(key, 0.0) for key in BLEND_KEYS})
    _, summary, per_target = _evaluate_weights(
        dataset,
        best_weights,
        topk=topk,
        jaccard_threshold=args.jaccard,
        metric_key=metric_key,
    )

    result_payload = {
        "metric": args.metric,
        "metric_key": metric_key,
        "topk": topk,
        "jaccard_threshold": args.jaccard,
        "best_score": best_trial.value,
        "best_weights": best_weights,
        "summary": summary,
        "per_target": per_target,
        "trials": len(study.trials),
        "study_name": study.study_name,
        "storage": args.storage,
    }

    out_path = (repo_root / args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result_payload, indent=2))
    print(f"[blend-tuner] Best score {best_trial.value:.4f} | weights: {best_weights}")
    print(f"[blend-tuner] Summary metrics written to {out_path.relative_to(repo_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

