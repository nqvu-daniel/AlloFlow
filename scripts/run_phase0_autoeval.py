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
from statistics import fmean, pstdev
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from alloflow_lite.eval import evaluate
from alloflow_lite.deepallo_api import FPOCKET_FEATURE_NAMES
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


def _safe_mean(values: Sequence[float]) -> Optional[float]:
    return fmean(values) if values else None


def _safe_pstdev(values: Sequence[float]) -> Optional[float]:
    if len(values) <= 1:
        return 0.0 if values else None
    try:
        return pstdev(values, mu=fmean(values))
    except Exception:
        return None


def _summarize_fpocket_members(members: Sequence[dict]) -> Dict[str, float]:
    accum: Dict[str, List[float]] = {name: [] for name in FPOCKET_FEATURE_NAMES}
    for member in members:
        feats = member.get("fpocket")
        if not isinstance(feats, dict):
            continue
        for name, value in feats.items():
            try:
                accum[name].append(float(value))
            except (TypeError, ValueError):
                continue
    summary: Dict[str, float] = {}
    for name, values in accum.items():
        if not values:
            continue
        summary[f"fpocket_{name}_mean"] = fmean(values)
        summary[f"fpocket_{name}_max"] = max(values)
        summary[f"fpocket_{name}_min"] = min(values)
    return summary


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
        probs = [float(m.get("probability", 0.0)) for m in members if m.get("probability") is not None]
        prob_std = _safe_pstdev(probs)
        size_atoms = [int(m.get("size_atoms")) for m in members if m.get("size_atoms") is not None]
        fpocket_summary = _summarize_fpocket_members(members)
        conformers = sorted({str(m.get("conformer_id")) for m in members if m.get("conformer_id")})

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
            "persistence": cluster.get("persistence"),
            "vote_count": cluster.get("vote_count"),
            "member_count": cluster.get("member_count"),
            "n_conformers": cluster.get("n_conformers"),
            "probability_mean": cluster.get("probability_mean"),
            "probability_max": cluster.get("probability_max"),
            "probability_std": prob_std,
            "probability_min": min(probs) if probs else None,
            "probability_max_member": max(probs) if probs else None,
            "size_atoms_mean": _safe_mean(size_atoms),
            "size_atoms_max": max(size_atoms) if size_atoms else None,
            "size_atoms_min": min(size_atoms) if size_atoms else None,
            "conformers": ";".join(conformers),
            "member_probabilities": ";".join(f"{p:.4f}" for p in probs) if probs else "",
        }
        row.update(fpocket_summary)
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

    features_root = repo_root / "test_results" / "features"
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

    missing = report.get("summary", {}).get("missing", {})
    if missing:
        print("[Phase0] Warning: missing artefacts for targets:")
        for key, values in missing.items():
            print(f"  - {key}: {', '.join(values)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
