#!/usr/bin/env python3
"""Precompute ANM conformers in the shared cache for many targets (CPU-bound).

This script generates the same cached conformers that `alloflow_lite.poc`
reuses during Phase-0 runs, so you can overlap CPU (ANM) with GPU work from
other processes. Safe to run concurrently with autotrain; targets that already
have conformers are skipped.

Usage examples:
  # Precompute for full DeepAllo train manifest using 8 workers
  PYTHONPATH=$PWD python scripts/precompute_conformers.py \
    --targets-file data/deepallo_train_ids.txt --workers 8

  # Specific targets
  PYTHONPATH=$PWD python scripts/precompute_conformers.py --targets 3BCR:A 1KFL:A --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Optional, Sequence, Tuple

from alloflow_lite.anm import ANMConfig, generate_conformers
from scripts.run_phase0_benchmark import download_pdb


@dataclass(frozen=True)
class Target:
    pdb_id: str
    chain: str
    # Default to ± along 30 lowest modes → ~60 conformers (Zheng 2020/2023)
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
                # Only PDB given; default to chain A to at least materialize cache
                items.append(Target(line.upper(), "A"))
    return tuple(items)


def _effective_workers(requested: int) -> Tuple[int, Optional[str]]:
    requested = max(1, requested)
    message: Optional[str] = None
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
                    message = (
                        "[conformers] Capping workers to "
                        f"{requested} because ALLOFLOW_LITE_WORKERS={outer} (cores={cores})."
                    )
        except Exception:
            message = "[conformers][warn] Failed to parse ALLOFLOW_LITE_WORKERS; retaining requested workers."
    return requested, message


def _conformer_intact(path: Path) -> bool:
    try:
        if not path.exists() or path.stat().st_size < 200:
            return False
        atom_count = 0
        with path.open("r") as handle:
            for _ in range(4000):
                line = handle.readline()
                if not line:
                    break
                if line.startswith("ATOM"):
                    atom_count += 1
                    if atom_count >= 10:
                        return True
    except OSError:
        return False
    return False


def _cache_dir_for(pdb_path: Path, cfg: ANMConfig, test_results_root: Path) -> Path:
    key = (
        f"n{cfg.n_conformers}_m{cfg.n_modes}_r{cfg.rmsd_min}-{cfg.rmsd_target}-{cfg.rmsd_max}"
        f"_sel{cfg.selection}_cut{cfg.cutoff}_g{cfg.gamma}_seed{cfg.seed}"
    )
    cfg_hash = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    pdb_id = pdb_path.stem
    return test_results_root / "conformer_cache" / pdb_id / cfg_hash


def _ensure_base_copy(src_pdb: Path, cache_dir: Path) -> Path:
    base = cache_dir / "conformer_base.pdb"
    if not _conformer_intact(base):
        cache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_pdb, base)
    return base


def _precompute_one(t: Target, repo_root: Path, n: int) -> Tuple[str, str]:
    pdb_dir = repo_root / "test_results" / "pdbs"
    pdb_path = download_pdb(t.pdb_id, pdb_dir / f"{t.pdb_id}.pdb")

    cfg = ANMConfig(n_conformers=n)
    cache_dir = _cache_dir_for(pdb_path, cfg, repo_root / "test_results")
    expected = [cache_dir / f"conformer_{i:02d}.pdb" for i in range(cfg.n_conformers)]
    base_ok = _conformer_intact(cache_dir / "conformer_base.pdb")
    if all(_conformer_intact(p) for p in expected) and base_ok:
        return t.name, "cached"

    # Cooperative lock to avoid duplicate generation across processes
    lock = cache_dir / ".generating.lock"
    try:
        lock.parent.mkdir(parents=True, exist_ok=True)
        fh = lock.open("x")  # exclusive create
        fh.write("precompute\n")
        fh.close()
    except FileExistsError:
        return t.name, "locked"

    try:
        _ensure_base_copy(pdb_path, cache_dir)
        generate_conformers(str(pdb_path), str(cache_dir), cfg=cfg)
        return t.name, "generated"
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def main() -> int:
    p = argparse.ArgumentParser(description="Precompute ANM conformers in cache (CPU)")
    p.add_argument("--targets", nargs="*", help="List of PDB:CHAIN (e.g., 3BCR:A)")
    p.add_argument("--targets-file", help="Manifest of PDB:CHAIN entries (one per line)")
    p.add_argument("--workers", type=int, default=4, help="Parallel workers for ANM generation")
    p.add_argument("--n", type=int, default=60, help="Number of conformers per target")
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    targets: List[Target] = []
    if args.targets:
        targets.extend(_parse_targets(args.targets))
    if args.targets_file:
        targets.extend(_load_manifest(repo_root / args.targets_file))
    if not targets:
        p.error("No targets provided. Use --targets or --targets-file.")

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
        print(f"[conformers] Effective workers={workers_eff} (requested {requested_workers}).")

    total = len(uniq)
    if workers_eff <= 1:
        for idx, t in enumerate(uniq, start=1):
            name, status = _precompute_one(t, repo_root, args.n)
            print(f"[conformers] {name}: {status} ({idx}/{total})")
        return 0

    def _wrap(target: Target) -> Tuple[str, str]:
        return _precompute_one(target, repo_root, args.n)

    with ProcessPoolExecutor(max_workers=workers_eff) as executor:
        futures = {executor.submit(_wrap, t): t for t in uniq}
        completed = 0
        for fut in as_completed(futures):
            name, status = fut.result()
            completed += 1
            print(f"[conformers] {name}: {status} ({completed}/{total})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
