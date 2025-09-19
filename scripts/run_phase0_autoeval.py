"""One-shot Phase-0 automation for AlloFlow-Lite.

This helper script stitches together the three manual steps we have been
running by hand:

1. Extract ASD residue annotations for the DeepAllo protein set and materialise
   them as JSON truth files under ``test_results/ground_truth/``.
2. Execute the Phase-0 benchmark wrapper, generating both vendor DeepAllo
   baselines and the PoC (ANM ensemble) aggregates for each target.
3. Evaluate the aggregates against the ASD truths and produce a summary report.

The defaults mirror the protein list embedded in ``vendor/deepallo-main``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from alloflow_lite.eval import evaluate
from scripts.run_phase0_benchmark import (
    Target as BenchmarkTarget,
    download_pdb,
    run_poc_pipeline,
    run_vendor,
)


# Maintain a local Target dataclass so we can carry an optional conformer count
# while still reusing the benchmark helpers.
@dataclass(frozen=True)
class Target:
    pdb_id: str
    chain: str
    n_conformers: int = 8

    @property
    def name(self) -> str:
        return f"{self.pdb_id}_{self.chain}"

    def to_benchmark(self) -> BenchmarkTarget:
        return BenchmarkTarget(self.pdb_id, self.chain, self.n_conformers)


DEFAULT_TARGETS: tuple[Target, ...] = (
    Target("2FPL", "A"),
    Target("2R1R", "A"),
    Target("3BCR", "A"),
    Target("4PFK", "A"),
    Target("1Q5O", "A"),
    Target("3PEE", "A"),
    Target("4HO6", "A"),
    Target("1XMV", "A"),
    Target("2OZ6", "A"),
)


def _load_asd_table(path: Path) -> List[List[str]]:
    rows = []
    for line in path.read_text().splitlines()[1:]:  # skip header
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        rows.append(cols)
    return rows


def _extract_truth(chunks: Iterable[str], target_chain: str) -> List[Dict[str, Iterable[str]]]:
    truth_sites: List[Dict[str, Iterable[str]]] = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        if not chunk.lower().startswith("chain "):
            continue
        try:
            chain_label, residues_blob = chunk.split(":", 1)
        except ValueError:
            continue
        chain = chain_label.split()[-1].upper()
        if chain != target_chain.upper():
            continue
        residues: List[str] = []
        for token in residues_blob.split(","):
            token = token.strip()
            if not token:
                continue
            digits = "".join(ch for ch in token if ch.isdigit())
            if digits:
                residues.append(digits)
        if residues:
            truth_sites.append({"chain": target_chain.upper(), "residue_indices": residues})
    return truth_sites


def ensure_truth_files(
    targets: Sequence[Target],
    asd_path: Path,
    truth_root: Path,
) -> Dict[str, Path]:
    truth_root.mkdir(parents=True, exist_ok=True)
    table = _load_asd_table(asd_path)
    written: Dict[str, Path] = {}

    for target in targets:
        truth_path = truth_root / f"{target.name}_truth.json"
        if truth_path.exists():
            written[target.name] = truth_path
            continue

        rows = [row for row in table if row[4].upper() == target.pdb_id.upper()]
        if not rows:
            raise RuntimeError(f"No ASD entry found for PDB {target.pdb_id} (target {target.name}).")

        residue_field = rows[0][-1]
        chunks = residue_field.split(";")
        truth_sites = _extract_truth(chunks, target.chain)
        if not truth_sites:
            raise RuntimeError(
                f"ASD entry for {target.name} does not list residues for chain {target.chain}."
            )

        payload = {"sites": truth_sites}
        truth_path.write_text(json.dumps(payload, indent=2))
        written[target.name] = truth_path
        print(f"[Phase0] Wrote truth file {truth_path.relative_to(truth_root.parent)}")

    return written


def run_benchmark(
    targets: Sequence[Target],
    *,
    pdb_dir: Path,
    vendor_dir: Path,
    poc_dir: Path,
    device: str | None,
    local_files_only: bool,
    redownload: bool,
) -> Dict[str, Path]:
    pdb_dir.mkdir(parents=True, exist_ok=True)
    vendor_dir.mkdir(parents=True, exist_ok=True)
    poc_dir.mkdir(parents=True, exist_ok=True)

    aggregate_paths: Dict[str, Path] = {}
    for target in targets:
        bench_target = target.to_benchmark()
        pdb_path = download_pdb(target.pdb_id, pdb_dir / f"{target.pdb_id}.pdb", force=redownload)
        print(f"[Phase0] Running DeepAllo baseline for {target.name}...")
        vendor_json = run_vendor(
            bench_target,
            pdb_path,
            vendor_dir,
            device=device,
            local_files_only=local_files_only,
        )
        print(f"  -> {vendor_json.relative_to(vendor_dir.parent)}")

        print(f"[Phase0] Running PoC pipeline for {target.name}...")
        agg_path = run_poc_pipeline(
            bench_target,
            pdb_path,
            poc_dir,
            device=device,
            local_files_only=local_files_only,
        )
        print(f"  -> {agg_path.relative_to(poc_dir.parent)}")
        aggregate_paths[target.name] = agg_path

    return aggregate_paths


def aggregate_reports(
    targets: Sequence[Target],
    *,
    poc_dir: Path,
    vendor_dir: Path,
    truth_map: Dict[str, Path],
    topk: Sequence[int],
    jaccard_threshold: float,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    reports: Dict[str, Dict[str, Dict[str, float]]] = {}
    aggregate_metrics: List[Dict[str, float]] = []
    baseline_metrics: List[Dict[str, float]] = []
    missing: Dict[str, List[str]] = {"aggregate": [], "baseline": [], "truth": []}

    for target in targets:
        agg_path = poc_dir / target.name / "aggregate.json"
        if not agg_path.exists():
            missing["aggregate"].append(target.name)
            continue

        baseline_path = vendor_dir / f"{target.name}_deepallo.json"
        if not baseline_path.exists():
            baseline_path = None
            missing["baseline"].append(target.name)

        truth_path = truth_map.get(target.name)
        if truth_path is None or not truth_path.exists():
            missing["truth"].append(target.name)
            continue

        report = evaluate(
            agg_path,
            baseline_path=baseline_path,
            truth_path=truth_path,
            topk=topk,
            jaccard_threshold=jaccard_threshold,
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

    return {"targets": reports, "summary": summary}


def _gather_metrics(values: Iterable[Dict[str, float]]) -> Dict[str, float]:
    materialized: List[Dict[str, float]] = [v for v in values if v]
    if not materialized:
        return {}

    buckets: Dict[str, List[float]] = {}
    for metrics in materialized:
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                buckets.setdefault(key, []).append(float(value))

    return {key: sum(vals) / len(vals) for key, vals in buckets.items() if vals}


def parse_targets(specs: Sequence[str] | None) -> Sequence[Target]:
    if not specs:
        return DEFAULT_TARGETS
    targets: List[Target] = []
    for spec in specs:
        try:
            pdb_id, chain = spec.split(":", 1)
        except ValueError as exc:
            raise SystemExit(f"Invalid target spec '{spec}'. Expected PDB:CHAIN") from exc
        targets.append(Target(pdb_id.upper(), chain.upper()))
    return targets


def main() -> int:
    parser = argparse.ArgumentParser(description="Automate Phase-0 truth generation, benchmark, and evaluation")
    parser.add_argument("--targets", nargs="*", help="Optional list of PDB:CHAIN specs; defaults to vendor set")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution for DeepAllo")
    parser.add_argument("--local", action="store_true", help="Require local Hugging Face weights (no downloads)")
    parser.add_argument("--redownload", action="store_true", help="Force fresh PDB/mmCIF download")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip running vendor/PoC pipelines")
    parser.add_argument("--skip-truth", action="store_true", help="Assume truth JSONs already exist")
    parser.add_argument("--skip-eval", action="store_true", help="Skip evaluation step")
    parser.add_argument("--topk", default="1,3", help="Comma-separated top-k thresholds (default: 1,3)")
    parser.add_argument("--jaccard", type=float, default=0.4, help="Minimum Jaccard to count as a hit (default: 0.4)")
    parser.add_argument(
        "--truth-root",
        default="test_results/ground_truth",
        help="Directory to place/read truth JSON files",
    )
    parser.add_argument(
        "--out",
        default="test_results/phase0_eval.json",
        help="Write evaluation report to this JSON file",
    )
    parser.add_argument(
        "--asd-path",
        default="vendor/deepallo-main/source_data/ASD_Release_201909_AS.txt",
        help="Path to ASD tab-separated annotations",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    targets = parse_targets(args.targets)
    topk = tuple(int(x) for x in args.topk.split(",") if x.strip())

    truth_root = (repo_root / args.truth_root).resolve()
    asd_path = (repo_root / args.asd_path).resolve()
    pdb_dir = repo_root / "test_results" / "pdbs"
    vendor_dir = repo_root / "test_results" / "vendor_deepallo"
    poc_dir = repo_root / "test_results" / "POC_alloflow"

    truth_map: Dict[str, Path] = {}

    if args.skip_truth:
        print("[Phase0] Skipping truth generation (assuming files already exist).")
        for target in targets:
            truth_map[target.name] = truth_root / f"{target.name}_truth.json"
    else:
        print("[Phase0] Generating ASD truth files...")
        truth_map = ensure_truth_files(targets, asd_path, truth_root)

    if not args.skip_benchmark:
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
    else:
        print("[Phase0] Skipping benchmark execution.")

    if args.skip_eval:
        print("[Phase0] Evaluation skipped by flag; nothing more to do.")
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

    out_path = repo_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[Phase0] Evaluation report written to {out_path.relative_to(repo_root)}")

    missing = report.get("summary", {}).get("missing", {})
    if missing:
        print("[Phase0] Warning: missing artefacts for targets:")
        for key, values in missing.items():
            print(f"  - {key}: {', '.join(values)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

