"""AlloFlow-Lite (NMA) — Phase‑0 PoC orchestrator.

Generates ANM conformers, runs the DeepAllo baseline per conformer via the
wrapper, aggregates pockets across conformers, and writes JSON artifacts.
Designed for reproducible, small-scope validation; no vendor code changes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from .anm import ANMConfig, generate_conformers
from .aggregate import cluster_pockets, pockets_from_deepallo_results, rank_clusters
from .deepallo_api import DeepAlloPaths, PredictConfig, predict_all_pockets


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def run_poc(
    pdb_path: str,
    chain_id: str,
    out_dir: str,
    *,
    n_conformers: int = 8,
    seed: int = 0,
    jaccard_threshold: float = 0.4,
    center_threshold: Optional[float] = None,
    include_original: bool = True,
    device: Optional[str] = None,
    local_files_only: bool = False,
) -> Path:
    """Run Phase-0 PoC: ANM → DeepAllo per conformer → majority-vote aggregation.

    Returns path to the aggregated JSON file.
    """
    t0 = time.time()
    out_root = Path(out_dir).resolve()
    conf_dir = out_root / "conformers"
    res_dir = out_root / "results"
    agg_path = out_root / "aggregate.json"
    meta_path = out_root / "meta.json"
    out_root.mkdir(parents=True, exist_ok=True)

    # 1) Generate conformers via ANM
    anm_cfg = ANMConfig(n_conformers=n_conformers, seed=seed)
    conformer_paths: List[Path] = []
    if include_original:
        base_copy = conf_dir / "conformer_base.pdb"
        base_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdb_path, base_copy)
        conformer_paths.append(base_copy)

    conformer_paths.extend(generate_conformers(pdb_path, str(conf_dir), cfg=anm_cfg))

    # 2) DeepAllo per conformer
    orig_id = Path(pdb_path).stem
    deepallo_cfg = PredictConfig(
        chain_id=chain_id,
        device=device,
        local_files_only=local_files_only,
        mapping_pdb_id=orig_id,
    )
    results_by_conf: Dict[str, dict] = {}
    per_conf_meta: Dict[str, dict] = {}
    failures: Dict[str, str] = {}
    for pdb in conformer_paths:
        conf_id = pdb.stem
        try:
            result = predict_all_pockets(str(pdb), chain_id, cfg=deepallo_cfg)
            results_by_conf[conf_id] = result
            per_conf_meta[conf_id] = result.get("meta", {})
            _write_json(res_dir / f"{conf_id}.json", result)
        except Exception as e:
            failures[conf_id] = str(e)
            # Write a small error stub for traceability
            _write_json(res_dir / f"{conf_id}.error.json", {"error": str(e)})

    if not results_by_conf:
        raise RuntimeError("All conformers failed during DeepAllo prediction; see *.error.json files for details.")

    # 3) Aggregate across conformers by residue overlap
    pockets_by_conf = pockets_from_deepallo_results(results_by_conf)
    clusters = cluster_pockets(
        pockets_by_conf,
        jaccard_threshold=jaccard_threshold,
        center_distance_threshold=center_threshold,
    )
    clusters_ranked = rank_clusters(clusters)

    # 4) Write outputs
    agg = {
        "clusters": clusters_ranked,
        "meta": {
            "pdb_path": str(Path(pdb_path).resolve()),
            "chain_id": chain_id,
            "n_conformers": n_conformers,
            "include_original": include_original,
            "seed": seed,
            "jaccard_threshold": jaccard_threshold,
            "center_distance_threshold": center_threshold,
            "device": device or "auto",
            "local_files_only": local_files_only,
            "per_conformer_meta": per_conf_meta,
            "duration_sec": round(time.time() - t0, 3),
            "failures": failures,
        },
    }
    _write_json(agg_path, agg)
    _write_json(meta_path, agg["meta"])  # convenience
    return agg_path


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="AlloFlow-Lite (NMA) Phase-0 PoC runner")
    p.add_argument("--pdb", required=True, help="Path to input PDB")
    p.add_argument("--chain", required=True, help="Chain ID (e.g., A)")
    p.add_argument("--out", required=True, help="Output directory for artifacts")
    p.add_argument("--n", type=int, default=8, help="Number of ANM conformers")
    p.add_argument("--seed", type=int, default=0, help="Random seed for ANM sampling")
    p.add_argument("--jaccard", type=float, default=0.4, help="Residue-set Jaccard threshold")
    p.add_argument(
        "--center",
        type=float,
        default=None,
        help="Optional centroid distance threshold (Å) for cluster merging",
    )
    p.add_argument("--no-original", action="store_true", help="Do not include the original structure")
    p.add_argument("--cpu", action="store_true", help="Force CPU for DeepAllo")
    p.add_argument("--local", action="store_true", help="Require local HF files only (no download)")
    args = p.parse_args(argv)

    try:
        agg_path = run_poc(
            pdb_path=args.pdb,
            chain_id=args.chain,
            out_dir=args.out,
            n_conformers=args.n,
            seed=args.seed,
            jaccard_threshold=args.jaccard,
            center_threshold=args.center,
            include_original=(not args.no_original),
            device=("cpu" if args.cpu else None),
            local_files_only=args.local,
        )
        print(str(agg_path))
        return 0
    except Exception as e:
        import sys

        sys.stderr.write(f"Error: {e}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
