#!/usr/bin/env python3
"""Precompute fpocket JSON results for all cached conformers.

For each target (PDB:CHAIN), this script scans the conformer cache
(`test_results/conformer_cache/<PDB>/<hash>/conformer_*.pdb`) and runs the
vendor wrapper (geometry-only lane) to produce per‑conformer JSONs under
`test_results/POC_alloflow/<PDB_CHAIN>/results/`.

This allows maximizing throughput by running many single-threaded fpocket
instances concurrently across targets and conformers, before aggregation
and training.

Usage examples:
  PYTHONPATH=$PWD python scripts/precompute_fpocket.py --targets-file data/deepallo_train_ids.txt --workers 8
  PYTHONPATH=$PWD python scripts/precompute_fpocket.py --targets 3BCR:A 1KFL:A --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

from alloflow_lite.anm import ANMConfig
from alloflow_lite.deepallo_api import PredictConfig, predict_all_pockets


def _effective_workers(requested: int) -> Tuple[int, Optional[str]]:
    """Scale worker count when outer orchestration already parallelises targets."""
    requested = max(1, requested)
    cap_reason: Optional[str] = None
    outer_raw = os.environ.get("ALLOFLOW_LITE_WORKERS")
    if outer_raw:
        try:
            outer = int(outer_raw)
            if outer > 1:
                cores = os.cpu_count() or requested
                cap = cores // outer
                if cap <= 0:
                    cap = 1
                if cap < requested:
                    requested = cap
                    cap_reason = (
                        "[fpocket-pre] Capping workers to "
                        f"{requested} because ALLOFLOW_LITE_WORKERS={outer} (cores={cores})."
                    )
        except Exception:
            cap_reason = (
                "[fpocket-pre][warn] Failed to parse ALLOFLOW_LITE_WORKERS; "
                "keeping requested worker count."
            )
    return requested, cap_reason


def _json_intact(path: Path) -> bool:
    try:
        if not path.exists() or path.stat().st_size < 64:
            return False
        json.loads(path.read_text())
        return True
    except Exception:
        return False


def _wait_for_existing(out_path: Path, lock_path: Path, timeout: float) -> bool:
    """Return True if an existing worker completed within timeout."""
    deadline = time.time() + timeout
    while lock_path.exists() and time.time() < deadline:
        if _json_intact(out_path):
            return True
        time.sleep(1.0)
    return _json_intact(out_path)


@dataclass(frozen=True)
class Target:
    pdb_id: str
    chain: str
    n_conformers: int = 60

    @property
    def name(self) -> str:
        return f"{self.pdb_id}_{self.chain}"


def _parse_targets(specs: Sequence[str] | None) -> Sequence[Target]:
    if not specs:
        return ()
    out: List[Target] = []
    for spec in specs:
        pdb, chain = spec.split(":", 1)
        out.append(Target(pdb.upper(), chain.upper()))
    return tuple(out)


def _load_manifest(path: Path) -> Sequence[Target]:
    items: List[Target] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                pdb, chain = line.split(":", 1)
                items.append(Target(pdb.upper(), chain.upper()))
            else:
                # Only PDB given; default to chain A
                items.append(Target(line.upper(), "A"))
    return tuple(items)


def _cache_dir_for(pdb_path: Path, cfg: ANMConfig, test_results_root: Path) -> Path:
    import hashlib

    key = (
        f"n{cfg.n_conformers}_m{cfg.n_modes}_r{cfg.rmsd_min}-{cfg.rmsd_target}-{cfg.rmsd_max}"
        f"_sel{cfg.selection}_cut{cfg.cutoff}_g{cfg.gamma}_seed{cfg.seed}"
    )
    cfg_hash = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    pdb_id = pdb_path.stem
    return test_results_root / "conformer_cache" / pdb_id / cfg_hash


def _list_conformers(pdb_id: str, repo_root: Path, cfg: ANMConfig) -> Tuple[Path, List[Path]]:
    pdb_dir = repo_root / "test_results" / "pdbs"
    pdb_path = pdb_dir / f"{pdb_id}.pdb"
    cache_dir = _cache_dir_for(pdb_path, cfg, repo_root / "test_results")
    conformers = sorted(cache_dir.glob("conformer_*.pdb"))
    return cache_dir, conformers


def _precompute_one(target: Target, repo_root: Path, cfg: ANMConfig) -> Tuple[str, int, int]:
    # Returns (target_name, processed, skipped)
    _, conformers = _list_conformers(target.pdb_id, repo_root, cfg)
    if not conformers:
        return target.name, 0, 0

    run_dir = repo_root / "test_results" / "POC_alloflow" / target.name / "results"
    run_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0
    wait_timeout = float(os.environ.get("ALLOFLOW_LITE_FPOCKET_LOCK_TIMEOUT") or 120)
    cfg_infer = PredictConfig(
        chain_id=target.chain,
        device="cpu",  # avoid GPU contention; fpocket is CPU-only
        local_files_only=False,
        mapping_pdb_id=target.pdb_id,
        compute_plm=False,
        compute_proba=False,
    )
    for pdb in conformers:
        out_json = run_dir / f"{pdb.stem}.json"
        err_json = run_dir / f"{pdb.stem}.error.json"
        lock_path = run_dir / f".generating.{pdb.stem}.lock"

        if _json_intact(out_json):
            skipped += 1
            continue

        if lock_path.exists() and _wait_for_existing(out_json, lock_path, wait_timeout):
            skipped += 1
            continue

        try:
            fh = lock_path.open("x")
            fh.write("precompute_fpocket\n")
            fh.close()
        except FileExistsError:
            if _wait_for_existing(out_json, lock_path, wait_timeout):
                skipped += 1
                continue
            # Stale lock; try to recover by continuing to acquisition below
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
            try:
                fh = lock_path.open("x")
                fh.write("precompute_fpocket\n")
                fh.close()
            except FileExistsError:
                skipped += 1
                continue

        try:
            result = predict_all_pockets(str(pdb), target.chain, cfg=cfg_infer)
            out_json.write_text(json.dumps(result, indent=2))
            processed += 1
            if err_json.exists():
                err_json.unlink()
        except Exception as e:
            err_json.write_text(json.dumps({"error": str(e)}))
        finally:
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
    return target.name, processed, skipped


def main() -> int:
    p = argparse.ArgumentParser(description="Precompute fpocket JSONs for cached conformers")
    p.add_argument("--targets", nargs="*", help="List of PDB:CHAIN (e.g., 3BCR:A)")
    p.add_argument("--targets-file", help="Manifest of PDB:CHAIN entries (one per line)")
    p.add_argument("--workers", type=int, default=4, help="Parallel workers")
    p.add_argument("--n", type=int, default=60, help="Number of conformers per target (ANM cache selection)")
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    targets: List[Target] = []
    if args.targets:
        targets.extend(_parse_targets(args.targets))
    if args.targets_file:
        targets.extend(_load_manifest(repo_root / args.targets_file))
    if not targets:
        p.error("No targets provided. Use --targets or --targets-file.")

    cfg = ANMConfig(n_conformers=args.n)

    # Dedup by name while preserving order
    seen: set[str] = set()
    uniq: List[Target] = []
    for t in targets:
        if t.name in seen:
            continue
        uniq.append(t)
        seen.add(t.name)

    requested_workers = max(1, args.workers)
    workers_eff, cap_msg = _effective_workers(requested_workers)
    if cap_msg:
        print(cap_msg)
    if workers_eff != requested_workers:
        print(f"[fpocket-pre] Effective workers={workers_eff} (requested {requested_workers}).")

    total = len(uniq)
    if workers_eff <= 1:
        for idx, t in enumerate(uniq, start=1):
            name, processed, skipped = _precompute_one(t, repo_root, cfg)
            print(f"[fpocket-pre] {name}: processed={processed} skipped={skipped} ({idx}/{total})")
        return 0

    with ProcessPoolExecutor(max_workers=workers_eff) as ex:
        futures = {ex.submit(_precompute_one, t, repo_root, cfg): t for t in uniq}
        completed = 0
        for fut in as_completed(futures):
            name, processed, skipped = fut.result()
            completed += 1
            print(
                f"[fpocket-pre] {name}: processed={processed} skipped={skipped} "
                f"({completed}/{total})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
