"""Automated Phase-0 runs for vendor DeepAllo baseline and AlloFlow-Lite PoC.

This script mirrors the two example notebooks:
  - Downloads a small ASD-derived benchmark set (1KFL, 3PG9, 1OF6)
  - Runs the vendored DeepAllo wrapper per protein
  - Runs the AlloFlow-Lite PoC pipeline (ANM -> DeepAllo -> aggregation)

Usage:
  python scripts/run_phase0_benchmark.py             # default proteins, GPU auto
  python scripts/run_phase0_benchmark.py --cpu       # force CPU runs
  python scripts/run_phase0_benchmark.py --truth path/to/ground_truth.json

Outputs are written under test_results/{vendor_deepallo,POC_alloflow}/.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import requests

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alloflow_lite.deepallo_api import PredictConfig, predict_all_pockets
from alloflow_lite.poc import run_poc


@dataclass
class Target:
    pdb_id: str
    chain: str
    n_conformers: int = 8

    @property
    def name(self) -> str:
        return f"{self.pdb_id}_{self.chain}"


DEFAULT_TARGETS: tuple[Target, ...] = (
    Target("1KFL", "A"),
    Target("3PG9", "A"),
    Target("1OF6", "A"),
)


def download_pdb(pdb_id: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def run_vendor(target: Target, pdb_path: Path, out_dir: Path, device: Optional[str]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = PredictConfig(
        chain_id=target.chain,
        device=device,
        mapping_pdb_id=target.pdb_id,
    )
    result = predict_all_pockets(str(pdb_path), target.chain, cfg=cfg)
    out_path = out_dir / f"{target.name}_deepallo.json"
    out_path.write_text(json.dumps(result, indent=2))
    return out_path


def run_poc_pipeline(target: Target, pdb_path: Path, out_dir: Path, device: Optional[str]) -> Path:
    run_dir = out_dir / target.name
    agg_path = run_poc(
        pdb_path=str(pdb_path),
        chain_id=target.chain,
        out_dir=str(run_dir),
        n_conformers=target.n_conformers,
        seed=0,
        jaccard_threshold=0.4,
        center_threshold=None,
        include_original=True,
        device=device,
        local_files_only=False,
    )
    return agg_path


def evaluate_reports(
    aggregate_paths: dict[str, Path],
    outputs_root: Path,
    truth_path: Path,
    topk: Iterable[int] = (1, 3),
    jaccard_threshold: float = 0.4,
) -> Path:
    from alloflow_lite.eval import evaluate

    reports = {}
    for name, agg_path in aggregate_paths.items():
        run_dir = agg_path.parent
        baseline_path = run_dir / "results" / "conformer_base.json"
        baseline = baseline_path if baseline_path.exists() else None
        reports[name] = evaluate(
            aggregate_path=agg_path,
            baseline_path=baseline,
            truth_path=truth_path,
            topk=tuple(topk),
            jaccard_threshold=jaccard_threshold,
        )

    eval_path = outputs_root / "alloflow_phase0_eval.json"
    eval_path.write_text(json.dumps(reports, indent=2))
    return eval_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase-0 baselines on benchmark PDBs")
    parser.add_argument("--cpu", action="store_true", help="Force CPU device for DeepAllo runs")
    parser.add_argument(
        "--targets",
        nargs="*",
        help="Optional list of PDB_ID:CHAIN to override defaults (e.g., 3BCR:A)",
    )
    parser.add_argument("--truth", help="Optional ground-truth residue JSON for evaluation")
    parser.add_argument("--redownload", action="store_true", help="Force PDB re-download")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    pdb_dir = repo_root / "test_results" / "pdbs"
    vendor_out = repo_root / "test_results" / "vendor_deepallo"
    poc_out = repo_root / "test_results" / "POC_alloflow"
    vendor_out.mkdir(parents=True, exist_ok=True)
    poc_out.mkdir(parents=True, exist_ok=True)

    device = "cpu" if args.cpu else None

    if args.targets:
        targets = []
        for spec in args.targets:
            try:
                pdb_id, chain = spec.split(":", 1)
            except ValueError as exc:
                raise SystemExit(f"Invalid target spec '{spec}', expected PDB:CHAIN") from exc
            targets.append(Target(pdb_id.upper(), chain.upper()))
        target_list = tuple(targets)
    else:
        target_list = DEFAULT_TARGETS

    aggregate_paths: dict[str, Path] = {}

    for target in target_list:
        pdb_path = download_pdb(target.pdb_id, pdb_dir / f"{target.pdb_id}.pdb", force=args.redownload)
        print(f"[AlloFlow-Lite] Running DeepAllo vendor baseline for {target.name}...")
        vendor_json = run_vendor(target, pdb_path, vendor_out, device=device)
        print(f"  -> {vendor_json.relative_to(repo_root)}")

        print(f"[AlloFlow-Lite] Running PoC pipeline for {target.name}...")
        agg_path = run_poc_pipeline(target, pdb_path, poc_out, device=device)
        print(f"  -> {agg_path.relative_to(repo_root)}")
        aggregate_paths[target.name] = agg_path

    if args.truth:
        truth_path = Path(args.truth).expanduser().resolve()
        if truth_path.exists():
            print("[AlloFlow-Lite] Evaluating against ground truth...")
            eval_path = evaluate_reports(aggregate_paths, poc_out, truth_path)
            print(f"  -> {eval_path.relative_to(repo_root)}")
        else:
            print(f"[AlloFlow-Lite] Truth file {truth_path} not found; skipping evaluation.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
