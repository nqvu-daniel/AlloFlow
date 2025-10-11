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
import os
import json
import pickle
from dataclasses import dataclass
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

from alloflow_lite.deepallo_api import FPOCKET_FEATURE_NAMES
from alloflow_lite.eval import evaluate
from alloflow_lite.features import CLUSTER_FEATURE_NAMES, cluster_feature_dict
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
    # Default to ± along 30 lowest modes → ~60 conformers (Zheng 2020/2023)
    n_conformers: int = 60

    @property
    def name(self) -> str:
        return f"{self.pdb_id}_{self.chain}"

    def to_benchmark(self) -> BenchmarkTarget:
        return BenchmarkTarget(self.pdb_id, self.chain, self.n_conformers)




def _to_residue_set(residue_indices: Iterable[str]) -> Set[str]:
    return {str(r).strip() for r in residue_indices if str(r).strip()}


def _load_truth_sets(truth_path: Path) -> List[Set[str]]:
    data = json.loads(truth_path.read_text())
    if isinstance(data, dict) and "sites" in data:
        return [_to_residue_set(site.get("residue_indices", [])) for site in data["sites"]]
    if isinstance(data, list):
        return [_to_residue_set(site) for site in data]
    raise ValueError(
        "Truth file must contain either {'sites': [...]} or a list of residue sets."
    )


def _best_overlap_metrics(pred: Set[str], truths: Sequence[Set[str]]) -> Tuple[float, int, int]:
    best_j = 0.0
    best_inter = 0
    best_truth_size = 0
    for truth in truths:
        if not truth:
            continue
        inter = len(pred & truth)
        if inter == 0:
            continue
        union = len(pred | truth)
        if union == 0:
            continue
        score = inter / union
        if score > best_j:
            best_j = score
            best_inter = inter
            best_truth_size = len(truth)
    return best_j, best_inter, best_truth_size


def _collect_cluster_rows(
    target_name: str,
    clusters: Sequence[dict],
    truths: Sequence[Set[str]],
    jaccard_threshold: float,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for rank_idx, cluster in enumerate(clusters, start=1):
        residue_union = _to_residue_set(cluster.get("residue_union", []))
        residues_str = ",".join(sorted(residue_union))
        best_j, best_inter, best_truth_size = _best_overlap_metrics(residue_union, truths)
        predicted_size = len(residue_union)
        precision = (best_inter / predicted_size) if predicted_size else 0.0
        recall = (best_inter / best_truth_size) if best_truth_size else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else 0.0
        members: List[dict] = list(cluster.get("members", []))
        probs = [
            float(m.get("probability", 0.0))
            for m in members
            if m.get("probability") is not None
        ]
        size_atoms = [
            float(m.get("size_atoms"))
            for m in members
            if m.get("size_atoms") is not None
        ]
        conformers = sorted({str(m.get("conformer_id")) for m in members if m.get("conformer_id")})

        feature_values = cluster_feature_dict(cluster)

        row: Dict[str, object] = {
            "target": target_name,
            "source": "aggregate",
            "rank": rank_idx,
            "cluster_id": cluster.get("id"),
            "residue_count": predicted_size,
            "residue_indices": residues_str,
            "best_jaccard": best_j,
            "hit_at_threshold": 1 if best_j >= jaccard_threshold else 0,
            "best_overlap_count": best_inter,
            "best_truth_size": best_truth_size,
            "best_precision": precision,
            "best_recall": recall,
            "best_f1": f1,
            "probability_max_member": max(probs) if probs else None,
            "conformers": ";".join(conformers),
            "member_probabilities": ";".join(f"{p:.4f}" for p in probs) if probs else "",
        }
        for key in CLUSTER_FEATURE_NAMES:
            row[key] = feature_values.get(key)
        rows.append(row)
    return rows


def _collect_baseline_rows(
    target_name: str,
    pockets: Sequence[dict],
    truths: Sequence[Set[str]],
    jaccard_threshold: float,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for rank_idx, pocket in enumerate(pockets, start=1):
        residue_set = _to_residue_set(pocket.get("residue_indices", []))
        residues_str = ",".join(sorted(residue_set))
        best_j, best_inter, best_truth_size = _best_overlap_metrics(residue_set, truths)
        predicted_size = len(residue_set)
        precision = (best_inter / predicted_size) if predicted_size else 0.0
        recall = (best_inter / best_truth_size) if best_truth_size else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else 0.0
        fpocket = pocket.get("fpocket_features") or {}
        row: Dict[str, object] = {
            "target": target_name,
            "source": "baseline",
            "rank": rank_idx,
            "pocket_index": pocket.get("index"),
            "residue_count": predicted_size,
            "residue_indices": residues_str,
            "best_jaccard": best_j,
            "hit_at_threshold": 1 if best_j >= jaccard_threshold else 0,
            "best_overlap_count": best_inter,
            "best_truth_size": best_truth_size,
            "best_precision": precision,
            "best_recall": recall,
            "best_f1": f1,
            "probability_mean": pocket.get("probability"),
            "probability_max": pocket.get("probability"),
            "probability_std": 0.0,
            "probability_min": pocket.get("probability"),
            "probability_max_member": pocket.get("probability"),
            "size_atoms_mean": pocket.get("size_atoms"),
            "size_atoms_max": pocket.get("size_atoms"),
            "size_atoms_min": pocket.get("size_atoms"),
            "conformers": "baseline",
            "member_probabilities": f"{float(pocket.get('probability', 0.0)):.4f}",
            "pocket_file": pocket.get("pocket_file"),
        }
        for name in FPOCKET_FEATURE_NAMES:
            key = f"fpocket_{name}"
            if isinstance(fpocket, dict) and name in fpocket:
                row[key] = fpocket[name]
        rows.append(row)
    return rows


def _build_feature_rows(
    target: Target,
    aggregate_path: Path,
    baseline_path: Optional[Path],
    truth_path: Path,
    jaccard_threshold: float,
) -> List[Dict[str, object]]:
    truths = _load_truth_sets(truth_path)
    if not truths:
        return []
    rows: List[Dict[str, object]] = []
    agg_raw = json.loads(aggregate_path.read_text())
    clusters = agg_raw.get("clusters", [])
    rows.extend(_collect_cluster_rows(target.name, clusters, truths, jaccard_threshold))
    if baseline_path and baseline_path.exists():
        baseline_raw = json.loads(baseline_path.read_text())
        pockets = baseline_raw.get("pockets", [])
        rows.extend(_collect_baseline_rows(target.name, pockets, truths, jaccard_threshold))
    return rows


def export_feature_tables(
    targets: Sequence[Target],
    *,
    poc_dir: Path,
    vendor_dir: Path,
    truth_map: Dict[str, Path],
    jaccard_threshold: float,
    features_root: Path,
) -> None:
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "pandas is required to export feature tables. Install via `pip install pandas`."
        ) from exc

    features_root.mkdir(parents=True, exist_ok=True)
    for target in targets:
        truth_path = truth_map.get(target.name)
        if truth_path is None or not truth_path.exists():
            continue
        aggregate_path = poc_dir / target.name / "aggregate.json"
        if not aggregate_path.exists():
            continue
        baseline_path = vendor_dir / f"{target.name}_deepallo.json"
        rows = _build_feature_rows(
            target,
            aggregate_path,
            baseline_path if baseline_path.exists() else None,
            truth_path,
            jaccard_threshold,
        )
        if not rows:
            continue
        df = pd.DataFrame(rows)
        out_path = features_root / f"{target.name}.parquet"
        try:
            df.to_parquet(out_path, index=False)
        except Exception as exc:  # pragma: no cover - depends on engine availability
            raise RuntimeError(
                "Failed to write Parquet file. Install `pyarrow` (e.g., `pip install pyarrow`)."
            ) from exc
        rel = out_path.relative_to(features_root.parent)
        print(f"[Phase0] Feature table written to {rel}")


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


def _fallback_candidates(primary: Path) -> list[Path]:
    """Return ordered fallback ASD paths to try for 2019 data.

    1) Same directory as primary, swapping 202309→201909 when applicable.
    2) Same directory as primary, explicit ASD_Release_201909_AS.txt.
    3) Repo-root data/ASD_Release_201909_AS.txt.
    """
    candidates: list[Path] = []
    # 1) Same directory, token swap when present
    name = primary.name
    if "202309" in name:
        candidates.append(primary.with_name(name.replace("202309", "201909")))
    # 2) Same directory, explicit filename
    candidates.append(primary.with_name("ASD_Release_201909_AS.txt"))
    # 3) Repo-root data directory
    repo_root = Path(__file__).resolve().parents[1]
    candidates.append(repo_root / "data" / "ASD_Release_201909_AS.txt")
    return candidates


def ensure_truth_files(
    targets: Sequence[Target],
    asd_path: Path,
    truth_root: Path,
    allow_missing: bool = False,
) -> Dict[str, Path]:
    """Materialize ASD truth JSONs, with a fallback to a 2019 file.

    If the primary ASD file (e.g., 202309) lacks residue listings for a
    particular PDB:CHAIN, fall back to a sibling file named
    ``ASD_Release_201909_AS.txt`` in the same directory, when present.
    """
    truth_root.mkdir(parents=True, exist_ok=True)

    # use module-level _fallback_candidates

    def _truth_from_asd_file(asd_file: Path, pdb_id: str, chain: str) -> List[Dict[str, Iterable[str]]]:
        """Extract truth sites from an ASD file for a given PDB and chain.

        Some PDBs have multiple ASD rows (different ligands/conditions). The
        original implementation only inspected the first matching row, which can
        miss chains listed in subsequent rows (e.g., 3C35 has Chain B residues
        in a later row). To be comprehensive, aggregate the residue field across
        all matching rows and parse all chain chunks.
        """
        if not asd_file.exists():
            return []
        table = _load_asd_table(asd_file)
        rows = [row for row in table if row[4].upper() == pdb_id.upper()]
        if not rows:
            return []
        all_chunks: List[str] = []
        for row in rows:
            try:
                residue_field = (row[-1] or "").strip()
            except Exception:
                residue_field = ""
            if not residue_field:
                continue
            # Split on semicolons to handle multi-chain entries on one line
            for chunk in residue_field.split(";"):
                chunk = chunk.strip()
                if chunk:
                    all_chunks.append(chunk)
        if not all_chunks:
            return []
        return _extract_truth(all_chunks, chain)

    written: Dict[str, Path] = {}

    for target in targets:
        truth_path = truth_root / f"{target.name}_truth.json"
        if truth_path.exists():
            written[target.name] = truth_path
            continue

        used_source = asd_path
        truth_sites = _truth_from_asd_file(asd_path, target.pdb_id, target.chain)

        if not truth_sites:
            for fb_path in _fallback_candidates(asd_path):
                truth_sites = _truth_from_asd_file(fb_path, target.pdb_id, target.chain)
                if truth_sites:
                    used_source = fb_path
                    print(f"[Phase0] Falling back to ASD 2019 for {target.name} -> {fb_path}")
                    break

        if not truth_sites:
            msg = (
                f"ASD entries for {target.name} do not list residues for chain {target.chain} "
                f"in primary {asd_path} and 2019 fallbacks (same dir and repo data/)."
            )
            if allow_missing:
                print(f"[Phase0][warn] {msg} Skipping truth for this target.")
                # Do not write a file; leave it missing so downstream summary records it.
                continue
            raise RuntimeError(msg)

        payload = {"sites": truth_sites, "source": str(used_source.resolve())}
        truth_path.write_text(json.dumps(payload, indent=2))
        written[target.name] = truth_path
        print(f"[Phase0] Wrote truth file {truth_path.relative_to(truth_root.parent)}")

    return written


def _collect_truth_chains(pdb_id: str, asd_paths: Sequence[Path]) -> set[str]:
    """Return set of chain IDs that appear in the ASD residue list for a PDB.

    Scans the last column for patterns like "Chain X:..." across provided ASD files.
    """
    chains: set[str] = set()
    for path in asd_paths:
        if not path.exists():
            continue
        try:
            for line in path.read_text().splitlines()[1:]:
                cols = line.split("\t")
                if len(cols) < 5 or cols[4].upper() != pdb_id.upper():
                    continue
                tail = (cols[-1] or "").replace("\r", "")
                for m in re.finditer(r"Chain\s+([A-Za-z0-9])\s*:", tail):
                    chains.add(m.group(1))
        except Exception:
            continue
    return chains


def _modulator_chain(pdb_id: str, asd_paths: Sequence[Path]) -> str | None:
    """Return the modulator_chain (column 8) if present for the PDB."""
    for path in asd_paths:
        if not path.exists():
            continue
        try:
            for line in path.read_text().splitlines()[1:]:
                cols = line.split("\t")
                if len(cols) < 8 or cols[4].upper() != pdb_id.upper():
                    continue
                val = (cols[7] or "").strip()
                if val:
                    return val
        except Exception:
            continue
    return None


def adjust_targets_to_asd_chains(
    targets: Sequence[Target],
    asd_primary: Path,
    *,
    prefer_modulator: bool = True,
) -> Sequence[Target]:
    """Adjust target chains to those that actually have ASD residues.

    - If target.chain already has residues → keep as is.
    - Else, if any chains exist: choose `modulator_chain` if available and in set,
      else choose the only available chain, else pick lexicographically smallest.
    Logs each adjustment.
    """
    fallbacks = _fallback_candidates(asd_primary)
    asd_pool = [asd_primary, *fallbacks]
    updated: list[Target] = []
    for t in targets:
        available = _collect_truth_chains(t.pdb_id, asd_pool)
        if t.chain in available or not available:
            updated.append(t)
            continue
        chosen = None
        if prefer_modulator:
            mod = _modulator_chain(t.pdb_id, asd_pool)
            if mod in available:
                chosen = mod
        if chosen is None:
            if len(available) == 1:
                chosen = next(iter(available))
            else:
                chosen = sorted(available)[0]
        if chosen and chosen != t.chain:
            print(f"[Phase0] Adjusting chain for {t.pdb_id}: {t.chain} -> {chosen} (from ASD)")
            updated.append(Target(t.pdb_id, chosen, t.n_conformers))
        else:
            updated.append(t)
    return tuple(updated)


def expand_targets_to_all_asd_chains(
    targets: Sequence[Target],
    asd_primary: Path,
) -> Sequence[Target]:
    """Expand each PDB to all chains that have ASD residue lists.

    - For each unique PDB in `targets`, collect the set of chains that appear
      in the ASD residue column across the primary file and 2019 fallbacks.
    - If no chains are found for a PDB, keep its original target entries.
    - Otherwise, replace its entries with one target per available chain.
    """
    fallbacks = _fallback_candidates(asd_primary)
    asd_pool = [asd_primary, *fallbacks]
    initial_pdbs = len({t.pdb_id for t in targets})
    initial_targets = len(targets)

    # Preserve one n_conformers per PDB (use the first occurrence).
    nconf_by_pdb: dict[str, int] = {}
    order: list[str] = []  # preserve input PDB order for stable logging
    for t in targets:
        if t.pdb_id not in nconf_by_pdb:
            nconf_by_pdb[t.pdb_id] = t.n_conformers
            order.append(t.pdb_id)

    out: list[Target] = []
    seen: set[str] = set()
    for pdb_id in order:
        available = _collect_truth_chains(pdb_id, asd_pool)
        if not available:
            # Keep originals for this PDB (could include multiple chains already)
            for t in targets:
                if t.pdb_id != pdb_id:
                    continue
                key = f"{t.pdb_id}_{t.chain}"
                if key in seen:
                    continue
                out.append(t)
                seen.add(key)
            continue

        chosen = sorted(available)
        print(
            f"[Phase0] Expanding {pdb_id} to chains: {','.join(chosen)} (from ASD)"
        )
        for ch in chosen:
            key = f"{pdb_id}_{ch}"
            if key in seen:
                continue
            out.append(Target(pdb_id, ch, nconf_by_pdb[pdb_id]))
            seen.add(key)

    expanded_pdbs = len({t.pdb_id for t in out}) if out else 0
    print(
        "[Phase0] Target expansion: "
        f"{initial_pdbs} PDBs → {len(out)} targets across {expanded_pdbs} PDBs "
        f"(input targets={initial_targets})."
    )

    return tuple(out)


def _load_default_targets() -> tuple[Target, ...]:
    """Load the full DeepAllo training cohort manifest and materialise PDB:CHAIN targets.

    The older Phase-0 sample manifest (`data/phase0_train_ids_2025-09-30.txt`) is
    kept for reproducibility but no longer drives default runs.
    """

    repo_root = Path(__file__).resolve().parents[1]
    manifest = repo_root / "data" / "deepallo_train_ids.txt"
    if not manifest.exists():
        raise SystemExit(
            "Missing deepallo_train_ids.txt manifest. Regenerate it or update the path."
        )

    asd_primary = (
        repo_root
        / "vendor"
        / "deepallo-main"
        / "source_data"
        / "ASD_Release_202309_AS.txt"
    )
    asd_pool: list[Path] = []
    if asd_primary.exists():
        asd_pool = [asd_primary, *_fallback_candidates(asd_primary)]

    targets: list[Target] = []
    seen: set[str] = set()

    def _append(pdb_id: str, chain: str) -> None:
        key = f"{pdb_id.upper()}_{chain.upper()}"
        if key in seen:
            return
        targets.append(Target(pdb_id.upper(), chain.upper()))
        seen.add(key)

    pending_no_chain: list[str] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                pdb_id, chain = line.split(":", 1)
                _append(pdb_id, chain)
            else:
                pending_no_chain.append(line.upper())

    if pending_no_chain and not asd_pool:
        raise SystemExit(
            "ASD annotations not found; cannot expand DeepAllo manifest without chains."
        )

    for pdb_id in pending_no_chain:
        chains = _collect_truth_chains(pdb_id, asd_pool) if asd_pool else set()
        if chains:
            for chain in sorted(chains):
                _append(pdb_id, chain)
        else:
            # Fall back to chain A if ASD lacks entries for this PDB.
            _append(pdb_id, "A")

    if not targets:
        raise SystemExit(f"No targets found in {manifest}")

    return tuple(targets)


DEFAULT_TARGETS: tuple[Target, ...] = _load_default_targets()


def _poc_worker(args: tuple) -> tuple[str, Path]:
    """Worker to run the PoC pipeline for a single target (CPU-bound fpocket).

    Returns (target_name, aggregate_path).
    """
    (
        bench_target,
        pdb_path,
        poc_dir,
        device,
        local_files_only,
    ) = args
    agg_path = run_poc_pipeline(
        bench_target,
        pdb_path,
        poc_dir,
        device=device,
        local_files_only=local_files_only,
    )
    return bench_target.name, agg_path


def run_benchmark(
    targets: Sequence[Target],
    *,
    pdb_dir: Path,
    vendor_dir: Path,
    poc_dir: Path,
    device: str | None,
    local_files_only: bool,
    redownload: bool,
    workers: int = 1,
    vendor_only: bool = False,
    skip_vendor: bool = False,
) -> Dict[str, Path]:
    pdb_dir.mkdir(parents=True, exist_ok=True)
    vendor_dir.mkdir(parents=True, exist_ok=True)
    poc_dir.mkdir(parents=True, exist_ok=True)

    aggregate_paths: Dict[str, Path] = {}
    # Phase A: Vendor baseline per target (serial to avoid GPU contention)
    pdb_paths: Dict[str, Path] = {}
    for target in targets:
        bench_target = target.to_benchmark()
        pdb_path = download_pdb(target.pdb_id, pdb_dir / f"{target.pdb_id}.pdb", force=redownload)
        pdb_paths[target.name] = pdb_path
        if not skip_vendor:
            print(f"[Phase0] Running DeepAllo baseline for {target.name}...")
            vendor_json = run_vendor(
                bench_target,
                pdb_path,
                vendor_dir,
                device=device,
                local_files_only=local_files_only,
            )
            print(f"  -> {vendor_json.relative_to(vendor_dir.parent)}")

    if vendor_only:
        return {}

    # Phase B: PoC pipeline (CPU-bound fpocket) — parallelize across targets
    jobs: List[tuple] = []
    # If we parallelize PoC across targets, force CPU for workers to avoid GPU contention
    worker_device = "cpu" if workers and workers > 1 else device
    for target in targets:
        bench_target = target.to_benchmark()
        jobs.append((bench_target, pdb_paths[target.name], poc_dir, worker_device, local_files_only))

    if workers <= 1:
        for bench_target, pdb_path, poc_dir, device, local_files_only in jobs:
            print(f"[Phase0] Running PoC pipeline for {bench_target.name}...")
            name, agg_path = _poc_worker((bench_target, pdb_path, poc_dir, device, local_files_only))
            print(f"  -> {agg_path.relative_to(poc_dir.parent)}")
            aggregate_paths[name] = agg_path
    else:
        # Limit workers to a sensible max
        max_workers = max(1, int(workers))
        print(f"[Phase0] Parallel PoC stage: workers={max_workers}")
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            fut_to_job = {ex.submit(_poc_worker, job): job for job in jobs}
            for fut in as_completed(fut_to_job):
                name, agg_path = fut.result()
                print(f"  -> {agg_path.relative_to(poc_dir.parent)}")
                aggregate_paths[name] = agg_path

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
    parser.add_argument("--targets", nargs="*", help="Optional list of PDB:CHAIN specs; defaults to manifest")
    parser.add_argument(
        "--targets-file",
        help="Path to a manifest of PDB:CHAIN entries (one per line) to extend --targets",
    )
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
        "--allow-missing-truth",
        action="store_true",
        help="Skip targets whose ASD entries lack residue lists instead of failing",
    )
    parser.add_argument(
        "--auto-chain",
        action="store_true",
        help="Auto-adjust target chain to one that has ASD residues (prefers modulator chain)",
    )
    parser.add_argument(
        "--expand-all-chains",
        action="store_true",
        help=(
            "For each PDB listed, expand to ALL chains that have ASD residue "
            "lists across the primary and fallback ASD files."
        ),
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
            "This will contain only the 'aggregate' metrics per target plus meta and an 'aggregate_mean' summary."
        ),
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help=(
            "Write only the DeepAllo baseline evaluation JSON (no combined/aggregate outputs). "
            "Useful when Step 2 should record only the vendor baseline while still generating PoC features."
        ),
    )
    parser.add_argument(
        "--asd-path",
        default="vendor/deepallo-main/source_data/ASD_Release_202309_AS.txt",
        help="Path to ASD tab-separated annotations",
    )
    parser.add_argument(
        "--vendor-only",
        action="store_true",
        help="Run only the vendor DeepAllo baseline (skip PoC stage)",
    )
    parser.add_argument(
        "--skip-vendor",
        action="store_true",
        help="Skip running vendor DeepAllo baseline (useful after precompute)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Parallel workers for PoC (fpocket) stage. Vendor baseline runs serially to avoid GPU contention. "
            "Defaults depend on --preset or $ALLOFLOW_LITE_WORKERS; if neither set, 1."
        ),
    )
    parser.add_argument(
        "--n-conformers",
        type=int,
        default=None,
        help=(
            "Override number of ANM conformers per target (default depends on --preset: quick=12, full=60)."
        ),
    )
    parser.add_argument(
        "--preset",
        choices=["quick", "full"],
        help="Convenience presets: quick (12 conf, workers=4), full (60 conf, workers=auto)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    file_targets: List[str] = []
    if args.targets_file:
        manifest_path = Path(args.targets_file)
        if not manifest_path.exists():
            raise SystemExit(f"Targets file '{manifest_path}' does not exist")
        file_targets = [
            line.strip()
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    combined_targets = list(args.targets or []) + file_targets
    targets = parse_targets(combined_targets)
    # Determine effective n_conformers from preset unless explicitly provided
    n_conf = args.n_conformers
    if n_conf is None and args.preset:
        n_conf = 12 if args.preset == "quick" else 60
    if n_conf is not None and targets:
        targets = tuple(Target(t.pdb_id, t.chain, n_conf) for t in targets)
    topk = tuple(int(x) for x in args.topk.split(",") if x.strip())

    truth_root = (repo_root / args.truth_root).resolve()
    asd_path = (repo_root / args.asd_path).resolve()
    pdb_dir = repo_root / "test_results" / "pdbs"
    vendor_dir = repo_root / "test_results" / "vendor_deepallo"
    poc_dir = repo_root / "test_results" / "POC_alloflow"

    truth_map: Dict[str, Path] = {}
    aggregate_paths: Dict[str, Path] = {}

    # Optional: expand to all ASD chains. If set, this supersedes auto-chain.
    if args.expand_all_chains:
        targets = expand_targets_to_all_asd_chains(targets, asd_path)
    elif args.auto_chain:
        # Optional: auto-adjust chains to those that actually have ASD residue lists
        targets = adjust_targets_to_asd_chains(targets, asd_path)

    if args.skip_truth:
        print("[Phase0] Skipping truth generation (assuming files already exist).")
        for target in targets:
            truth_map[target.name] = truth_root / f"{target.name}_truth.json"
    else:
        print("[Phase0] Generating ASD truth files...")
        truth_map = ensure_truth_files(targets, asd_path, truth_root, allow_missing=args.allow_missing_truth)

    # Compute effective parallel plan with cost-aware defaults
    env_workers = os.environ.get("ALLOFLOW_LITE_WORKERS")
    explicit_conf = os.environ.get("ALLOFLOW_LITE_POC_CONF_WORKERS")
    # 1) Honor explicit --workers or env ALLOFLOW_LITE_WORKERS
    if args.workers is not None:
        workers_eff = int(args.workers)
    elif env_workers is not None:
        try:
            workers_eff = int(env_workers)
        except Exception:
            workers_eff = 1
    else:
        # 2) Auto mode: choose either cross-target OR per-conformer, not both
        try:
            cpu = os.cpu_count() or 4
        except Exception:
            cpu = 4
        budget = int(os.environ.get("ALLOFLOW_LITE_PARALLEL_BUDGET", 0) or 0)
        if budget > 0:
            cpu_eff = min(cpu, max(1, budget))
        else:
            cpu_eff = cpu
        total = max(1, min(8, cpu_eff // 2))
        thresh_raw = os.environ.get("ALLOFLOW_LITE_PARALLEL_AUTO_THRESH")
        try:
            target_thresh = int(thresh_raw) if thresh_raw else 2
        except Exception:
            target_thresh = 2
        if explicit_conf:
            # Respect explicit per-conformer override; keep cross-target serial
            workers_eff = 1
            print(
                f"[Phase0] Auto parallel plan: per-conformer workers={explicit_conf} (honoring ALLOFLOW_LITE_POC_CONF_WORKERS), cross-target workers=1"
            )
        elif len(targets) <= target_thresh:
            # Few targets → favor per-conformer parallelism; keep cross-target serial
            workers_eff = 1
            os.environ["ALLOFLOW_LITE_POC_CONF_WORKERS"] = str(total)
            print(
                f"[Phase0] Auto parallel plan: per-conformer workers={total}, cross-target workers=1 (targets={len(targets)}, cores={cpu_eff})"
            )
        else:
            # Many targets → favor cross-target parallelism; disable per-conformer
            workers_eff = total
            if "ALLOFLOW_LITE_POC_CONF_WORKERS" in os.environ and not explicit_conf:
                os.environ.pop("ALLOFLOW_LITE_POC_CONF_WORKERS", None)
            print(
                f"[Phase0] Auto parallel plan: cross-target workers={workers_eff}, per-conformer workers=1 (targets={len(targets)}, cores={cpu_eff})"
            )

    if not args.skip_benchmark:
        print("[Phase0] Running Phase-0 benchmark pipeline...")
        try:
            if targets:
                print(f"[Phase0] Settings: n_conformers={targets[0].n_conformers}, workers={workers_eff}")
        except Exception:
            pass
        device = "cpu" if args.cpu else None
        aggregate_paths = run_benchmark(
            targets,
            pdb_dir=pdb_dir,
            vendor_dir=vendor_dir,
            poc_dir=poc_dir,
            device=device,
            local_files_only=args.local,
            redownload=args.redownload,
            workers=workers_eff,
        )
        missing_after_benchmark = [
            name for name, path in aggregate_paths.items() if not path.exists()
        ]
        missing_targets = [t.name for t in targets if t.name not in aggregate_paths]
        if missing_targets:
            print(
                "[Phase0][warn] PoC stage skipped targets: "
                + ", ".join(sorted(missing_targets))
            )
        if missing_after_benchmark:
            print(
                "[Phase0][warn] Missing PoC aggregates after benchmark for: "
                + ", ".join(sorted(missing_after_benchmark))
            )
    else:
        print("[Phase0] Skipping benchmark execution.")
        aggregate_paths = {
            t.name: poc_dir / t.name / "aggregate.json" for t in targets
        }

    if args.skip_eval:
        print("[Phase0] Evaluation skipped by flag; exporting feature tables only…")
        features_root = repo_root / "test_results" / "features"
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

    features_root = repo_root / "test_results" / "features"
    export_feature_tables(
        targets,
        poc_dir=poc_dir,
        vendor_dir=vendor_dir,
        truth_map=truth_map,
        jaccard_threshold=args.jaccard,
        features_root=features_root,
    )

    if args.baseline_only:
        # Write only baseline metrics and return.
        base_out_path = repo_root / (args.out_baseline or "test_results/phase0_eval_deepallo.json")
        base_out_path.parent.mkdir(parents=True, exist_ok=True)
        base_report: Dict[str, Dict[str, Dict[str, float]]] = {"targets": {}}
        for name, res in report.get("targets", {}).items():
            entry: Dict[str, Dict[str, float]] = {}
            if "baseline" in res:
                entry["baseline"] = res["baseline"]
            if "meta" in res:
                entry["meta"] = res["meta"]  # type: ignore[assignment]
            base_report["targets"][name] = entry  # type: ignore[index]
        base_report["summary"] = {  # type: ignore[index]
            "baseline_mean": report.get("summary", {}).get("baseline_mean", {}),
            "missing": {k: v for k, v in report.get("summary", {}).get("missing", {}).items() if k in {"baseline", "truth"}},
        }
        base_out_path.write_text(json.dumps(base_report, indent=2))
        print(f"[Phase0] Baseline-only report written to {base_out_path.relative_to(repo_root)}")
        return 0

    out_path = repo_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[Phase0] Evaluation report written to {out_path.relative_to(repo_root)}")

    # Optional separate outputs
    if args.out_baseline:
        base_out = repo_root / args.out_baseline
        base_out.parent.mkdir(parents=True, exist_ok=True)
        base_report: Dict[str, Dict[str, Dict[str, float]]] = {"targets": {}}
        for name, res in report.get("targets", {}).items():
            entry: Dict[str, Dict[str, float]] = {}
            if "baseline" in res:
                entry["baseline"] = res["baseline"]
            if "meta" in res:
                entry["meta"] = res["meta"]  # type: ignore[assignment]
            base_report["targets"][name] = entry  # type: ignore[index]
        base_report["summary"] = {  # type: ignore[index]
            "baseline_mean": report.get("summary", {}).get("baseline_mean", {}),
            "missing": {k: v for k, v in report.get("summary", {}).get("missing", {}).items() if k in {"baseline", "truth"}},
        }
        base_out.write_text(json.dumps(base_report, indent=2))
        print(f"[Phase0] Baseline-only report written to {base_out.relative_to(repo_root)}")

    if args.out_aggregate:
        agg_out = repo_root / args.out_aggregate
        agg_out.parent.mkdir(parents=True, exist_ok=True)
        agg_report: Dict[str, Dict[str, Dict[str, float]]] = {"targets": {}}
        for name, res in report.get("targets", {}).items():
            entry: Dict[str, Dict[str, float]] = {}
            if "aggregate" in res:
                entry["aggregate"] = res["aggregate"]
            if "meta" in res:
                entry["meta"] = res["meta"]  # type: ignore[assignment]
            agg_report["targets"][name] = entry  # type: ignore[index]
        agg_report["summary"] = {  # type: ignore[index]
            "aggregate_mean": report.get("summary", {}).get("aggregate_mean", {}),
            "missing": {k: v for k, v in report.get("summary", {}).get("missing", {}).items() if k in {"aggregate", "truth"}},
        }
        agg_out.write_text(json.dumps(agg_report, indent=2))
        print(f"[Phase0] Aggregate-only report written to {agg_out.relative_to(repo_root)}")

    missing = report.get("summary", {}).get("missing", {})
    if missing:
        print("[Phase0] Warning: missing artefacts for targets:")
        for key, values in missing.items():
            print(f"  - {key}: {', '.join(values)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
