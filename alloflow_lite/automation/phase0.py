from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

from scripts.run_phase0_benchmark import (
    Target as BenchmarkTarget,
    download_pdb,
    run_poc_pipeline,
    run_vendor,
)

from .targets import Target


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
    """Run DeepAllo vendor and AlloFlow-Lite PoC pipelines for each target."""
    pdb_dir.mkdir(parents=True, exist_ok=True)
    vendor_dir.mkdir(parents=True, exist_ok=True)
    poc_dir.mkdir(parents=True, exist_ok=True)

    aggregate_paths: Dict[str, Path] = {}
    for target in targets:
        bench_target = BenchmarkTarget(target.pdb_id, target.chain, target.n_conformers)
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
        aggregate_path = run_poc_pipeline(
            bench_target,
            pdb_path,
            poc_dir,
            device=device,
            local_files_only=local_files_only,
        )
        print(f"  -> {aggregate_path.relative_to(poc_dir.parent)}")
        aggregate_paths[target.name] = aggregate_path

    return aggregate_paths
