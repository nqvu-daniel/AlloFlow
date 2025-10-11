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
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
from pathlib import Path
from typing import Dict, List, Optional

from .anm import ANMConfig, generate_conformers
from .aggregate import cluster_pockets, pockets_from_deepallo_results, rank_clusters
from .deepallo_api import (
    DeepAlloPaths,
    PredictConfig,
    predict_all_pockets,
    compute_plm_for_residue_sets,
)


def _poc_conf_worker(args: tuple[str, str, dict]) -> tuple[str, dict]:
    """Top-level worker for ProcessPoolExecutor (must be picklable).

    Args:
      args: (conf_path_str, chain_id, cfg_dict-asdict(PredictConfig))
    Returns:
      (conformer_id_stem, deepallo_result_dict)
    """
    from pathlib import Path as _Path
    from .deepallo_api import PredictConfig as _PredictConfig, predict_all_pockets as _predict

    conf_path_str, chain, cfg_dict = args
    cfg_local = _PredictConfig(**cfg_dict)
    result_local = _predict(conf_path_str, chain, cfg=cfg_local)
    return _Path(conf_path_str).stem, result_local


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
    res_dir = out_root / "results"
    agg_path = out_root / "aggregate.json"
    meta_path = out_root / "meta.json"
    out_root.mkdir(parents=True, exist_ok=True)

    # 1) Generate or reuse conformers via ANM, with a shared per‑PDB cache.
    anm_cfg = ANMConfig(n_conformers=n_conformers, seed=seed)
    from pathlib import PurePath
    import hashlib
    import os

    def _cache_dir_for(pdb: str, cfg: ANMConfig) -> Path:
        # Place cache under test_results/conformer_cache/<PDB>/<cfg-hash>/
        # Infer test_results root from out_root (…/test_results/POC_alloflow/<target>)
        try:
            test_results_root = out_root.parents[2]
        except Exception:
            # Fallback: use sibling of out_root
            test_results_root = out_root.parent

        key = (
            f"n{cfg.n_conformers}_m{cfg.n_modes}_r{cfg.rmsd_min}-{cfg.rmsd_target}-{cfg.rmsd_max}"
            f"_sel{cfg.selection}_cut{cfg.cutoff}_g{cfg.gamma}_seed{cfg.seed}"
        )
        cfg_hash = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
        pdb_id = PurePath(pdb).stem
        return test_results_root / "conformer_cache" / pdb_id / cfg_hash

    cache_dir = _cache_dir_for(pdb_path, anm_cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)

    expected = [cache_dir / f"conformer_{i:02d}.pdb" for i in range(anm_cfg.n_conformers)]
    base_path = cache_dir / "conformer_base.pdb"

    def _validate_conformer(path: Path) -> bool:
        """Basic integrity check to avoid reusing truncated/stub PDBs."""
        try:
            if not path.exists():
                return False
            if path.stat().st_size < 200:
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

    def _cache_ready() -> bool:
        conformers_ok = all(_validate_conformer(p) for p in expected)
        base_ok = True
        if include_original:
            base_ok = _validate_conformer(base_path)
        return conformers_ok and base_ok

    need_generate = not _cache_ready()

    # Cooperate with external precompute via a simple lock file
    lock_path = cache_dir / ".generating.lock"
    if need_generate and lock_path.exists():
        import time as _time
        try:
            timeout = float(os.environ.get("ALLOFLOW_LITE_CONFORMER_LOCK_TIMEOUT") or 600)
        except Exception:
            timeout = 600.0
        t_deadline = _time.time() + timeout
        while lock_path.exists() and _time.time() < t_deadline:
            if _cache_ready():
                need_generate = False
                break
            _time.sleep(2.0)

    if need_generate and _cache_ready():
        need_generate = False

    if need_generate:
        # Acquire our own lock to avoid duplicate generation
        have_lock = False
        try:
            fh = lock_path.open("x")
            fh.write("poc\n")
            fh.close()
            have_lock = True
        except FileExistsError:
            # Another process is generating; skip and rely on cached outputs
            have_lock = False

        if have_lock:
            try:
                # Ensure base copy exists when requested
                if include_original and not base_path.exists():
                    shutil.copy2(pdb_path, base_path)
                # Generate conformers into the shared cache dir
                generate_conformers(pdb_path, str(cache_dir), cfg=anm_cfg)
            finally:
                try:
                    lock_path.unlink()
                except FileNotFoundError:
                    pass

    # Use cached/generated conformers directly
    conformer_paths: List[Path] = []
    if include_original:
        conformer_paths.append(base_path)
    conformer_paths.extend(expected)

    if not _cache_ready():
        raise RuntimeError(
            f"Conformer cache incomplete or corrupted at {cache_dir}. "
            "Delete the cache directory and retry generation."
        )

    # Optional: materialize a convenient view under the run directory via symlinks
    # (best-effort; skip on failure)
    conf_view = out_root / "conformers"
    try:
        conf_view.mkdir(parents=True, exist_ok=True)
        # Link base and generated conformers for easy browsing within run dir
        for src in conformer_paths:
            dst = conf_view / src.name
            if dst.exists():
                continue
            try:
                os.symlink(os.path.relpath(src, start=conf_view), dst)
            except Exception:
                # Fallback to copy if symlink not permitted
                shutil.copy2(src, dst)
    except Exception:
        pass

    # 2) DeepAllo per conformer
    orig_id = Path(pdb_path).stem
    deepallo_cfg = PredictConfig(
        chain_id=chain_id,
        device=device,
        local_files_only=local_files_only,
        mapping_pdb_id=orig_id,
        compute_plm=False,
        compute_proba=False,
    )
    results_by_conf: Dict[str, dict] = {}
    per_conf_meta: Dict[str, dict] = {}
    failures: Dict[str, str] = {}

    # Decide per-conformer parallelism
    def _auto_conf_workers() -> int:
        # Explicit override
        raw = os.environ.get("ALLOFLOW_LITE_POC_CONF_WORKERS")
        if raw:
            try:
                val = int(raw)
                if val >= 1:
                    return val
            except Exception:
                pass
        # Avoid nested parallelism if outer target-level workers are set >1
        outer = os.environ.get("ALLOFLOW_LITE_WORKERS")
        try:
            if outer and int(outer) > 1:
                return 1
        except Exception:
            pass
        # Default heuristic: half the cores, cap at 8, min 1
        cores = os.cpu_count() or 4
        return max(1, min(8, cores // 2))

    conf_workers = _auto_conf_workers()
    if conf_workers <= 1:
        if os.environ.get("ALLOFLOW_LITE_POC_CONF_WORKERS"):
            print("[PoC] Serial fpocket (conf_workers=1 due to target-level parallelism)")
        for pdb in conformer_paths:
            conf_id = pdb.stem
            try:
                result = predict_all_pockets(str(pdb), chain_id, cfg=deepallo_cfg)
                results_by_conf[conf_id] = result
                per_conf_meta[conf_id] = result.get("meta", {})
                _write_json(res_dir / f"{conf_id}.json", result)
            except Exception as e:
                failures[conf_id] = str(e)
                _write_json(res_dir / f"{conf_id}.error.json", {"error": str(e)})
    else:
        print(f"[PoC] Parallel fpocket per-conformer: workers={conf_workers}")
        cfg_dict = asdict(deepallo_cfg)
        jobs = [(str(p), chain_id, cfg_dict) for p in conformer_paths]
        with ProcessPoolExecutor(max_workers=conf_workers) as ex:
            fut_map = {ex.submit(_poc_conf_worker, job): job for job in jobs}
            for fut in as_completed(fut_map):
                conf_id = None
                try:
                    conf_id, result = fut.result()
                    results_by_conf[conf_id] = result
                    per_conf_meta[conf_id] = result.get("meta", {})
                    _write_json(res_dir / f"{conf_id}.json", result)
                except Exception as e:
                    # Retrieve conf_id if possible from job
                    job = fut_map.get(fut)
                    if job:
                        conf_id = Path(job[0]).stem
                    if conf_id is None:
                        conf_id = f"conf_{len(results_by_conf)+len(failures)}"
                    failures[conf_id] = str(e)
                    _write_json(res_dir / f"{conf_id}.error.json", {"error": str(e)})

    if not results_by_conf:
        raise RuntimeError("All conformers failed during DeepAllo prediction; see *.error.json files for details.")

    # 3) Aggregate across conformers by residue overlap
    pocket_collection = pockets_from_deepallo_results(results_by_conf)
    import os
    geom_reducer = os.environ.get("ALLOFLOW_LITE_GEOM_REDUCER", "mode").strip().lower()
    # Optional default centroid gating via env if not provided
    if center_threshold is None:
        try:
            env_center = os.environ.get("ALLOFLOW_LITE_CENTER_DIST")
            if env_center:
                center_threshold = float(env_center)
        except Exception:
            center_threshold = None

    clusters = cluster_pockets(
        pocket_collection.by_conformer,
        jaccard_threshold=jaccard_threshold,
        center_distance_threshold=center_threshold,
        automl_dir=pocket_collection.automl_dir,
        feature_dimensions=pocket_collection.feature_dimensions,
        geom_reducer=geom_reducer,
    )
    # 3b) Add sequence PLM once per cluster (sequence-only lane)
    plm_stats: Optional[dict] = None
    residue_sets = [c.get("residue_union", []) for c in clusters]
    try:
        plm_vecs = compute_plm_for_residue_sets(
            pdb_path,
            chain_id,
            residue_sets,
            cfg=PredictConfig(chain_id=chain_id, device=device, local_files_only=local_files_only, mapping_pdb_id=orig_id),
        )
    except Exception as e:
        # Strict research mode: log and stop — do not proceed without PLM
        warnings.warn(
            f"PLM computation failed: {e!r}. Aborting to preserve scientific integrity.",
            RuntimeWarning,
        )
        raise

    for cl, plm in zip(clusters, plm_vecs):
        if plm:
            cl["plm_vec"] = plm
            # If we already have an aggregated geometric vector, fuse it
            geom = cl.get("geom_vec")
            if geom is not None:
                import numpy as np  # type: ignore

                fused = np.concatenate((np.asarray(plm, dtype=float), np.asarray(geom, dtype=float))).astype(float).tolist()
                cl["fused_vec"] = fused
                cl["automl_features"] = fused  # legacy alias
            # Update lane dims if present
            dims = cl.setdefault("lane_feature_dims", {})
            dims["plm_dim"] = dims.get("plm_dim", len(plm))
            if cl.get("fused_vec") is not None:
                dims["fused_dim"] = dims.get("fused_dim", len(cl["fused_vec"]))
    # Summarize PLM fusion coverage
    try:
        n_total = len(clusters)
        n_plm = sum(1 for v in plm_vecs if v)
        n_fused = sum(1 for c in clusters if c.get("fused_vec") is not None)
        plm_stats = {"clusters_total": n_total, "plm_computed": n_plm, "clusters_with_fused_vec": n_fused}
    except Exception:
        plm_stats = None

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
            "automl_dir": pocket_collection.automl_dir,
            "lane_feature_dims": pocket_collection.feature_dimensions,
            "plm_stats": plm_stats,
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
