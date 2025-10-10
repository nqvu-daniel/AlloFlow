"""Batch evaluator for Phase-0 AlloFlow-Lite runs.

Iterates over POC outputs, aligns them with vendor baselines and ground-truth
annotations, and produces per-target as well as aggregate metrics.

Defaults to full DeepAllo test set (42 targets) from data/deepallo_test_ids.txt.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional

from alloflow_lite.eval import evaluate


@dataclass(frozen=True)
class Target:
    pdb_id: str
    chain: str

    @property
    def name(self) -> str:
        return f"{self.pdb_id}_{self.chain}"


def _load_default_targets() -> tuple[Target, ...]:
    """Load the full DeepAllo test set from the tracked manifest."""
    manifest = Path(__file__).resolve().parents[1] / "data" / "deepallo_test_ids.txt"
    if not manifest.exists():
        raise SystemExit("Missing deepallo_test_ids.txt manifest. Regenerate it or update the path.")

    targets: list[Target] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                pdb_id, chain = line.split(":", 1)
            except ValueError as exc:
                raise SystemExit(f"Malformed target entry '{line}' in {manifest}") from exc
            targets.append(Target(pdb_id.upper(), chain.upper()))
    if not targets:
        raise SystemExit(f"No targets found in {manifest}")
    return tuple(targets)


DEFAULT_TARGETS: tuple[Target, ...] = _load_default_targets()


def _gather_metrics(values: Iterable[Dict[str, float]]) -> Dict[str, float]:
    materialized: List[Dict[str, float]] = [v for v in values if v]
    if not materialized:
        return {}

    sums: Dict[str, List[float]] = {}
    for metrics in materialized:
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                sums.setdefault(key, []).append(float(value))

    return {key: mean(vals) for key, vals in sums.items() if vals}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Phase-0 POC outputs against ASD truths")
    parser.add_argument(
        "--poc-root",
        default="test_results/POC_alloflow",
        help="Directory containing per-target POC runs (default: test_results/POC_alloflow)",
    )
    parser.add_argument(
        "--vendor-root",
        default="test_results/vendor_deepallo",
        help="Directory containing vendor DeepAllo JSON outputs",
    )
    parser.add_argument(
        "--truth-root",
        default="test_results/ground_truth",
        help="Directory containing <target>_truth.json files",
    )
    parser.add_argument(
        "--targets",
        nargs="*",
        help="Optional list of PDB_ID:CHAIN specs; defaults to Phase-0 set",
    )
    parser.add_argument(
        "--topk",
        default="1,3",
        help="Comma-separated top-k thresholds to evaluate (default: 1,3)",
    )
    parser.add_argument(
        "--jaccard",
        type=float,
        default=0.4,
        help="Minimum Jaccard overlap to count as a hit (default: 0.4)",
    )
    parser.add_argument(
        "--out",
        help="Optional path to write full evaluation JSON report",
    )
    args = parser.parse_args()

    topk = tuple(int(x) for x in args.topk.split(",") if x.strip())

    if args.targets:
        targets: List[Target] = []
        for spec in args.targets:
            try:
                pdb_id, chain = spec.split(":", 1)
            except ValueError as exc:
                raise SystemExit(f"Invalid target spec '{spec}'. Expected format PDB:CHAIN.") from exc
            targets.append(Target(pdb_id.upper(), chain.upper()))
        target_list = tuple(targets)
    else:
        target_list = DEFAULT_TARGETS

    poc_root = Path(args.poc_root)
    vendor_root = Path(args.vendor_root)
    truth_root = Path(args.truth_root)

    reports: Dict[str, Dict[str, Dict[str, float]]] = {}
    missing = {"aggregate": [], "baseline": [], "truth": []}
    aggregate_metrics: List[Dict[str, float]] = []
    baseline_metrics: List[Dict[str, float]] = []

    for target in target_list:
        agg_path = poc_root / target.name / "aggregate.json"
        if not agg_path.exists():
            missing["aggregate"].append(target.name)
            continue

        baseline_path = vendor_root / f"{target.name}_deepallo.json"
        if not baseline_path.exists():
            baseline_path = None
            missing["baseline"].append(target.name)

        truth_path = truth_root / f"{target.name}_truth.json"
        if not truth_path.exists():
            missing["truth"].append(target.name)
            continue

        report = evaluate(
            agg_path,
            baseline_path=baseline_path,
            truth_path=truth_path,
            topk=topk,
            jaccard_threshold=args.jaccard,
        )
        reports[target.name] = report
        aggregate_metrics.append(report.get("aggregate", {}))
        if baseline_path is not None and "baseline" in report:
            baseline_metrics.append(report["baseline"])

    summary = {
        "aggregate_mean": _gather_metrics(aggregate_metrics),
        "baseline_mean": _gather_metrics(baseline_metrics),
        "missing": {k: sorted(v) for k, v in missing.items() if v},
    }
    full_report = {"targets": reports, "summary": summary}

    text = json.dumps(full_report, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
    else:
        print(text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
