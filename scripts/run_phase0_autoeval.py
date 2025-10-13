"""One-shot Phase-0 automation for AlloFlow-Lite.

This script glues together the typical research workflow:

1. Materialise ASD residue annotations as JSON truth files.
2. Run vendor DeepAllo and the AlloFlow-Lite PoC pipelines over the target set.
3. Evaluate both outputs and optionally emit diagnostic tables.

The heavy lifting now lives under ``alloflow_lite.automation`` so the CLI stays lean.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

from alloflow_lite.automation import (
    aggregate_reports,
    adjust_targets_to_asd_chains,
    compute_confusion_metrics,
    ensure_truth_files,
    expand_targets_to_all_asd_chains,
    export_feature_tables,
    parse_targets,
    run_benchmark,
)
from alloflow_lite.automation.targets import Target


def _read_manifest_lines(path: Path) -> List[str]:
    lines: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    return lines


def _parse_target_specs(args_targets: Sequence[str] | None, manifest_path: Path | None) -> Sequence[Target]:
    specs: List[str] = list(args_targets or [])
    if manifest_path is not None:
        if not manifest_path.exists():
            raise SystemExit(f"Targets file '{manifest_path}' does not exist")
        specs.extend(_read_manifest_lines(manifest_path))
    return parse_targets(specs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Automate Phase-0 truth generation, benchmark execution, and evaluation")
    parser.add_argument("--targets", nargs="*", help="Optional list of PDB:CHAIN specs; defaults to DeepAllo manifest")
    parser.add_argument(
        "--targets-file",
        help="Path to a manifest of PDB:CHAIN entries (one per line) appended to --targets",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution for DeepAllo")
    parser.add_argument("--local", action="store_true", help="Require local Hugging Face weights (no downloads)")
    parser.add_argument("--redownload", action="store_true", help="Force fresh PDB/mmCIF download")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip running vendor/PoC pipelines")
    parser.add_argument("--skip-truth", action="store_true", help="Assume truth JSONs already exist")
    parser.add_argument("--skip-eval", action="store_true", help="Skip evaluation step (still exports feature tables)")
    parser.add_argument("--topk", default="1,3", help="Comma-separated top-k thresholds (default: 1,3)")
    parser.add_argument("--jaccard", type=float, default=0.4, help="Minimum Jaccard to count as a hit (default: 0.4)")
    parser.add_argument(
        "--truth-root",
        default="test_results/ground_truth",
        help="Directory to place/read truth JSON files",
    )
    parser.add_argument(
        "--allow-missing-truth",
        action="store_true",
        help="Skip targets whose ASD entries lack residue lists instead of failing",
    )
    parser.add_argument(
        "--auto-chain",
        dest="auto_chain",
        action="store_true",
        default=True,
        help="Auto-adjust target chains to those that have ASD residues (prefers modulator chain). Enabled by default.",
    )
    parser.add_argument(
        "--no-auto-chain",
        dest="auto_chain",
        action="store_false",
        help="Disable automatic chain adjustment.",
    )
    parser.add_argument(
        "--expand-all-chains",
        action="store_true",
        help="Expand each PDB entry to every ASD-supported chain (supersedes --auto-chain).",
    )
    parser.add_argument(
        "--out",
        default="test_results/phase0_eval.json",
        help="Write evaluation report to this JSON file",
    )
    parser.add_argument(
        "--out-baseline",
        help="Optional path to write a baseline-only evaluation JSON (DeepAllo)",
    )
    parser.add_argument(
        "--out-aggregate",
        help=(
            "Optional path to write an aggregate-only evaluation JSON (AlloFlow variant). "
            "Contains only the 'aggregate' metrics per target plus summary stats."
        ),
    )
    parser.add_argument(
        "--asd-path",
        default="vendor/deepallo-main/source_data/ASD_Release_202309_AS.txt",
        help="Path to ASD tab-separated annotations",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = Path(args.targets_file) if args.targets_file else None
    targets = tuple(_parse_target_specs(args.targets, manifest_path))
    if not targets:
        raise SystemExit("No targets resolved from CLI arguments or manifest files.")

    topk = tuple(int(item) for item in args.topk.split(",") if item.strip())

    truth_root = (repo_root / args.truth_root).resolve()
    asd_path = (repo_root / args.asd_path).resolve()
    pdb_dir = repo_root / "test_results" / "pdbs"
    vendor_dir = repo_root / "test_results" / "vendor_deepallo"
    poc_dir = repo_root / "test_results" / "POC_alloflow"

    # Optionally adjust/expand chains based on ASD residue coverage.
    if args.expand_all_chains:
        targets = tuple(expand_targets_to_all_asd_chains(targets, asd_path))
    elif args.auto_chain:
        targets = tuple(adjust_targets_to_asd_chains(targets, asd_path))

    # Step 1: truth files.
    if args.skip_truth:
        print("[Phase0] Skipping truth generation (assuming files already exist).")
        truth_map: Dict[str, Path] = {
            target.name: truth_root / f"{target.name}_truth.json" for target in targets
        }
    else:
        print("[Phase0] Generating ASD truth files...")
        truth_map = ensure_truth_files(
            targets,
            asd_path,
            truth_root,
            allow_missing=args.allow_missing_truth,
        )

    # Step 2: run vendor + PoC pipelines.
    if args.skip_benchmark:
        print("[Phase0] Skipping benchmark execution.")
    else:
        print("[Phase0] Running Phase-0 benchmark pipeline...")
        device = "cpu" if args.cpu else None
        run_benchmark(
            targets,
            pdb_dir=pdb_dir,
            vendor_dir=vendor_dir,
            poc_dir=poc_dir,
            device=device,
            local_files_only=args.local,
            redownload=args.redownload,
        )

    features_root = repo_root / "test_results" / "features"

    # Step 3: evaluation + diagnostics.
    if args.skip_eval:
        print("[Phase0] Evaluation skipped by flag; exporting feature tables only…")
        export_feature_tables(
            targets,
            poc_dir=poc_dir,
            vendor_dir=vendor_dir,
            truth_map=truth_map,
            jaccard_threshold=args.jaccard,
            features_root=features_root,
        )
        return 0

    print("[Phase0] Evaluating aggregates vs ASD truths...")
    report = aggregate_reports(
        targets,
        poc_dir=poc_dir,
        vendor_dir=vendor_dir,
        truth_map=truth_map,
        topk=topk,
        jaccard_threshold=args.jaccard,
    )

    confusion = compute_confusion_metrics(
        targets,
        poc_dir=poc_dir,
        vendor_dir=vendor_dir,
        truth_map=truth_map,
        jaccard_threshold=args.jaccard,
    )
    if any(confusion.values()):
        report.setdefault("summary", {})["confusion_metrics"] = confusion

    export_feature_tables(
        targets,
        poc_dir=poc_dir,
        vendor_dir=vendor_dir,
        truth_map=truth_map,
        jaccard_threshold=args.jaccard,
        features_root=features_root,
    )

    out_path = repo_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[Phase0] Evaluation report written to {out_path.relative_to(repo_root)}")

    if args.out_baseline:
        baseline_out = repo_root / args.out_baseline
        baseline_out.parent.mkdir(parents=True, exist_ok=True)

        baseline_report: Dict[str, Dict[str, Dict[str, float]]] = {"targets": {}}
        for name, result in report.get("targets", {}).items():
            entry: Dict[str, Dict[str, float]] = {}
            if "baseline" in result:
                entry["baseline"] = result["baseline"]
            if "meta" in result:
                entry["meta"] = result["meta"]  # type: ignore[assignment]
            baseline_report["targets"][name] = entry  # type: ignore[index]
        baseline_report["summary"] = {  # type: ignore[index]
            "baseline_mean": report.get("summary", {}).get("baseline_mean", {}),
            "missing": {
                key: values
                for key, values in report.get("summary", {}).get("missing", {}).items()
                if key in {"baseline", "truth"}
            },
        }
        baseline_out.write_text(json.dumps(baseline_report, indent=2))
        print(f"[Phase0] Baseline-only report written to {baseline_out.relative_to(repo_root)}")

    if args.out_aggregate:
        aggregate_out = repo_root / args.out_aggregate
        aggregate_out.parent.mkdir(parents=True, exist_ok=True)

        aggregate_report: Dict[str, Dict[str, Dict[str, float]]] = {"targets": {}}
        for name, result in report.get("targets", {}).items():
            entry: Dict[str, Dict[str, float]] = {}
            if "aggregate" in result:
                entry["aggregate"] = result["aggregate"]
            if "meta" in result:
                entry["meta"] = result["meta"]  # type: ignore[assignment]
            aggregate_report["targets"][name] = entry  # type: ignore[index]
        aggregate_report["summary"] = {  # type: ignore[index]
            "aggregate_mean": report.get("summary", {}).get("aggregate_mean", {}),
            "missing": {
                key: values
                for key, values in report.get("summary", {}).get("missing", {}).items()
                if key in {"aggregate", "truth"}
            },
        }
        aggregate_out.write_text(json.dumps(aggregate_report, indent=2))
        print(f"[Phase0] Aggregate-only report written to {aggregate_out.relative_to(repo_root)}")

    missing = report.get("summary", {}).get("missing", {})
    if missing:
        print("[Phase0] Warning: missing artefacts for targets:")
        for key, values in missing.items():
            if not values:
                continue
            joined = ", ".join(values)
            print(f"  - {key}: {joined}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
