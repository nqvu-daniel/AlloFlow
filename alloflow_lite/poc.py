"""AlloFlow-Lite (NMA) — Phase‑0 PoC orchestrator.

Generates ANM conformers, runs fpocket (geometry-only) per conformer via the
vendor DeepAllo wrapper with PLM/proba disabled, aggregates pockets across
conformers, then computes the PLM lane once on the original sequence for the
final clusters before scoring. No vendor code is modified.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict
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
    jobs: Optional[int] = None,
) -> Path:
    """Run Phase-0 PoC: ANM → fpocket per conformer (geometry-only) → aggregation.

    Returns path to the aggregated JSON file.
    """
    t0 = time.time()
    out_root = Path(out_dir).resolve()
    res_dir = out_root / "results"
    agg_path = out_root / "aggregate.json"
    meta_path = out_root / "meta.json"
    out_root.mkdir(parents=True, exist_ok=True)

    # 1) Generate or reuse conformers via ANM, with a shared per‑PDB cache.
    # Default to global-structure ANM (no chain restriction) to mirror vendor
    # semantics (DeepAllo does not alter coordinates per-chain). Allow opting
    # into per-chain ANM via ALLOFLOW_LITE_ANM_SCOPE=chain.
    import os as _os_scope
    scope = (_os_scope.environ.get("ALLOFLOW_LITE_ANM_SCOPE", "global") or "global").strip().lower()
    anm_chain = chain_id if scope in {"chain", "per_chain", "per-chain"} else None
    anm_cfg = ANMConfig(n_conformers=n_conformers, seed=seed, chain_id=anm_chain)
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
            f"_sel{cfg.selection}_chain{cfg.chain_id or 'ALL'}_cut{cfg.cutoff}_g{cfg.gamma}_seed{cfg.seed}"
        )
        cfg_hash = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
        pdb_id = PurePath(pdb).stem
        return test_results_root / "conformer_cache" / pdb_id / cfg_hash

    cache_dir = _cache_dir_for(pdb_path, anm_cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)

    expected = [cache_dir / f"conformer_{i:02d}.pdb" for i in range(anm_cfg.n_conformers)]
    base_path = cache_dir / "conformer_base.pdb"
    need_generate = any(not p.exists() for p in expected) or (include_original and not base_path.exists())

    if need_generate:
        # Ensure base copy exists when requested
        if include_original and not base_path.exists():
            shutil.copy2(pdb_path, base_path)
        # Generate conformers into the shared cache dir
        generate_conformers(pdb_path, str(cache_dir), cfg=anm_cfg)

    # Use cached/generated conformers directly
    conformer_paths: List[Path] = []
    if include_original:
        conformer_paths.append(base_path)
    conformer_paths.extend(expected)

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

    # 2) Geometry lane per conformer (fpocket only via vendor wrapper)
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

    # Determine worker count (default serial for PoC; opt-in parallelism)
    import os as _os
    # Decide worker count
    auto_pick = False
    if jobs is None:
        try:
            env_jobs = int(_os.environ.get("ALLOFLOW_LITE_JOBS", "0") or "0")
        except Exception:
            env_jobs = 0
        if env_jobs > 0:
            jobs = env_jobs
        else:
            auto_pick = True
    elif isinstance(jobs, int) and jobs <= 0:
        auto_pick = True

    if auto_pick:
        try:
            cpu_count = int(_os.cpu_count() or 2)
        except Exception:
            cpu_count = 2
        # Conservative default on laptops: half the CPUs, cap at 6
        # and never exceed the number of conformers
        tentative = max(1, min(6, cpu_count // 2))
        jobs = max(1, min(tentative, len(conformer_paths)))

    def _predict_one(pdb_file: Path) -> tuple[str, Optional[dict], Optional[str]]:
        cid = pdb_file.stem
        try:
            out = predict_all_pockets(str(pdb_file), chain_id, cfg=deepallo_cfg)
            return cid, out, None
        except Exception as ex:  # pragma: no cover - runtime
            return cid, None, str(ex)

    if jobs <= 1:
        for pdb in conformer_paths:
            conf_id, result, err = _predict_one(pdb)
            if result is not None:
                results_by_conf[conf_id] = result
                per_conf_meta[conf_id] = result.get("meta", {})
                _write_json(res_dir / f"{conf_id}.json", result)
            else:
                failures[conf_id] = err or "unknown error"
                _write_json(res_dir / f"{conf_id}.error.json", {"error": failures[conf_id]})
    else:
        # Prewarm model/asset cache with a single sequential call to avoid races
        if conformer_paths:
            first = conformer_paths[0]
            conf_id, result, err = _predict_one(first)
            if result is not None:
                results_by_conf[conf_id] = result
                per_conf_meta[conf_id] = result.get("meta", {})
                _write_json(res_dir / f"{conf_id}.json", result)
            else:
                failures[conf_id] = err or "unknown error"
                _write_json(res_dir / f"{conf_id}.error.json", {"error": failures[conf_id]})

        # Submit remaining conformers to a thread pool (fpocket CLI is external/CPU)
        from concurrent.futures import ThreadPoolExecutor, as_completed

        todo = conformer_paths[1:] if len(conformer_paths) > 1 else []
        if todo:
            max_workers = max(1, int(jobs or 1))
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = {ex.submit(_predict_one, p): p for p in todo}
                for fut in as_completed(futs):
                    conf_id, result, err = fut.result()
                    if result is not None:
                        results_by_conf[conf_id] = result
                        per_conf_meta[conf_id] = result.get("meta", {})
                        _write_json(res_dir / f"{conf_id}.json", result)
                    else:
                        failures[conf_id] = err or "unknown error"
                        _write_json(res_dir / f"{conf_id}.error.json", {"error": failures[conf_id]})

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
    # 3b) Add sequence PLM once per chain; pool to clusters by policy (member_mean|union)
    plm_stats: Optional[dict] = None
    pool_mode = (os.environ.get("ALLOFLOW_LITE_PLM_POOL", "member_mean") or "member_mean").strip().lower()
    weight_mode = (os.environ.get("ALLOFLOW_LITE_PLM_POOL_WEIGHTS", "uniform") or "uniform").strip().lower()

    try:
        if pool_mode in {"union", "cluster_union"}:
            residue_sets = [c.get("residue_union", []) for c in clusters]
            plm_vecs = compute_plm_for_residue_sets(
                pdb_path,
                chain_id,
                residue_sets,
                cfg=PredictConfig(chain_id=chain_id, device=device, local_files_only=local_files_only, mapping_pdb_id=orig_id),
            )
            # assign directly
            for cl, plm in zip(clusters, plm_vecs):
                if plm:
                    cl["plm_vec"] = plm
        else:
            # member_mean: compute per-member pocket PLM, then (weighted) mean per cluster
            member_sets: List[List[str]] = []
            member_index_ranges: List[tuple[int, int]] = []
            for cl in clusters:
                start = len(member_sets)
                for m in cl.get("members", []):
                    rs = m.get("residue_indices") or []
                    if rs:
                        member_sets.append(rs)
                end = len(member_sets)
                member_index_ranges.append((start, end))

            member_plms: List[List[float]] = []
            if member_sets:
                member_plms = compute_plm_for_residue_sets(
                    pdb_path,
                    chain_id,
                    member_sets,
                    cfg=PredictConfig(chain_id=chain_id, device=device, local_files_only=local_files_only, mapping_pdb_id=orig_id),
                )
            # reduce to clusters
            import numpy as _np  # type: ignore
            for cl, (start, end) in zip(clusters, member_index_ranges):
                vecs = [v for v in member_plms[start:end] if v]
                if not vecs:
                    continue
                W = _np.ones((len(vecs),), dtype=_np.float32)
                if weight_mode in {"fpocket_score", "fpocket"}:
                    # extract fpocket score per matching member
                    w_list: List[float] = []
                    mi = 0
                    for m in cl.get("members", [])[: (end - start)]:
                        feats = m.get("fpocket") or {}
                        try:
                            w_list.append(float(feats.get("score", 1.0)))
                        except Exception:
                            w_list.append(1.0)
                        mi += 1
                    if w_list and len(w_list) == len(vecs):
                        W = _np.asarray(w_list, dtype=_np.float32)
                # normalize weights
                if W.sum() > 0:
                    W = W / W.sum()
                arr = _np.asarray(vecs, dtype=_np.float32)
                pooled = (W.reshape(-1, 1) * arr).sum(axis=0)
                cl["plm_vec"] = pooled.astype(float).tolist()

        # Fuse PLM with geom for each cluster
        for cl in clusters:
            plm = cl.get("plm_vec")
            if not plm:
                continue
            geom = cl.get("geom_vec")
            if geom is not None:
                import numpy as np  # type: ignore
                fused = np.concatenate((np.asarray(plm, dtype=float), np.asarray(geom, dtype=float))).astype(float).tolist()
                cl["fused_vec"] = fused
                cl["automl_features"] = fused  # legacy alias
            dims = cl.setdefault("lane_feature_dims", {})
            dims["plm_dim"] = dims.get("plm_dim", len(plm))
            if cl.get("fused_vec") is not None:
                dims["fused_dim"] = dims.get("fused_dim", len(cl["fused_vec"]))

        # Summarize PLM coverage
        try:
            n_total = len(clusters)
            n_plm = sum(1 for c in clusters if c.get("plm_vec"))
            n_fused = sum(1 for c in clusters if c.get("fused_vec") is not None)
            plm_stats = {"clusters_total": n_total, "plm_computed": n_plm, "clusters_with_fused_vec": n_fused, "pool_mode": pool_mode, "weight_mode": weight_mode}
        except Exception:
            plm_stats = None
    except Exception as e:
        warnings.warn(
            f"PLM computation failed: {e!r}. Aborting to preserve scientific integrity.",
            RuntimeWarning,
        )
        raise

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
            "parallel_workers": int(jobs or 1),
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
    p.add_argument(
        "--jobs",
        type=int,
        default=None,
        help=(
            "Parallel fpocket workers across conformers (default: auto; "
            "set ALLOFLOW_LITE_JOBS or pass an integer; 0 means auto)"
        ),
    )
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
            jobs=args.jobs,
        )
        print(str(agg_path))
        return 0
    except Exception as e:
        import sys

        sys.stderr.write(f"Error: {e}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
