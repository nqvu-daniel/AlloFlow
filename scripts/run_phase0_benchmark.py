"""Automated Phase-0 runs for vendor DeepAllo baseline and AlloFlow-Lite PoC.

This script runs the full DeepAllo test set (42 targets) by default:
  - Downloads PDB structures from RCSB
  - Runs the vendored DeepAllo wrapper per protein
  - Runs the AlloFlow-Lite PoC pipeline (ANM -> DeepAllo -> aggregation)

Usage:
  python scripts/run_phase0_benchmark.py             # full DeepAllo test set, GPU auto
  python scripts/run_phase0_benchmark.py --cpu       # force CPU runs
  python scripts/run_phase0_benchmark.py --truth path/to/ground_truth.json
  python scripts/run_phase0_benchmark.py --targets 3BCR:A 1KFL:A  # custom targets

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
from alloflow_lite.net_utils import download_mmcif_to, session_with_retries
from alloflow_lite.poc import run_poc


@dataclass
class Target:
    pdb_id: str
    chain: str
    # Default to ± along 30 lowest modes → ~60 conformers (Zheng 2020/2023)
    n_conformers: int = 60

    @property
    def name(self) -> str:
        return f"{self.pdb_id}_{self.chain}"


def _load_default_targets() -> tuple[Target, ...]:
    """Load the full DeepAllo test set from the tracked manifest."""
    manifest = Path(__file__).resolve().parents[1] / "data" / "deepallo_test_ids.txt"
    if not manifest.exists():
        raise SystemExit("Missing deepallo_test_ids.txt manifest. Regenerate it or update the path.")

    targets: list[Target] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                pdb_id, chain = line.split(":", 1)
            except ValueError as exc:
                raise SystemExit(f"Malformed target entry '{line}' in {manifest}") from exc
            targets.append(Target(pdb_id.upper(), chain.upper()))
    if not targets:
        raise SystemExit(f"No targets found in {manifest}")
    return tuple(targets)


DEFAULT_TARGETS: tuple[Target, ...] = _load_default_targets()


def download_pdb(pdb_id: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest

    pdb_url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    try:
        sess = session_with_retries()
        resp = sess.get(pdb_url, timeout=(10, 60))
        if resp.status_code == 200 and resp.content:
            dest.write_bytes(resp.content)
            return dest
    except requests.exceptions.RequestException:
        # Fall through to mmCIF path
        resp = None

    # Legacy PDB download failed (common for modern depositions). Try mmCIF + convert.
    if resp.status_code != 404 and resp.status_code >= 400:
        resp.raise_for_status()

    mmcif_path = dest.with_suffix(".cif")
    download_mmcif_to(pdb_id, mmcif_path)

    _convert_mmcif_to_pdb(mmcif_path, dest)
    return dest


def _convert_mmcif_to_pdb(mmcif_path: Path, pdb_path: Path) -> None:
    """Convert an mmCIF file to legacy PDB using ProDy.

    Adds SEQRES records if the writer omits them so downstream vendor code
    (which relies on SEQRES) continues to work.
    """
    try:
        from prody import LOGGER, confProDy, parseMMCIF, writePDB
    except Exception as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError(
            "ProDy is required to convert mmCIF to PDB. Install via conda-forge: "
            "`conda install prody=2.6.1`."
        ) from exc

    confProDy(verbosity="none")
    LOGGER.verbosity = "none"

    structure = parseMMCIF(str(mmcif_path))
    if structure is None:
        raise RuntimeError(f"Failed to parse mmCIF file at {mmcif_path}")

    writePDB(str(pdb_path), structure)

    # Ensure SEQRES records exist; ProDy omits them in some conversions.
    with pdb_path.open("r") as fh:
        pdb_lines = fh.read().splitlines()

    if not any(line.startswith("SEQRES") for line in pdb_lines):
        try:
            from Bio.PDB.MMCIF2Dict import MMCIF2Dict  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Biopython is required to inject SEQRES records from mmCIF. "
                "Install via `pip install biopython` or rerun with a legacy PDB."
            ) from exc

        mmcif_dict = MMCIF2Dict(str(mmcif_path))
        strand_ids = mmcif_dict.get("_pdbx_poly_seq_scheme.pdb_strand_id", [])
        mon_ids = mmcif_dict.get("_pdbx_poly_seq_scheme.mon_id", [])
        seq_ids = mmcif_dict.get("_pdbx_poly_seq_scheme.seq_id", [])

        chain_residues: dict[str, list[tuple[int, str]]] = {}
        for strand, mon, seq_id in zip(strand_ids, mon_ids, seq_ids):
            if strand == "?":
                continue
            try:
                seq_idx = int(seq_id)
            except Exception:
                seq_idx = 0
            chain_residues.setdefault(strand, []).append((seq_idx, mon))

        seqres_lines: list[str] = []
        for chain, residues in chain_residues.items():
            residues_sorted = [mon for _, mon in sorted(residues, key=lambda x: x[0])]
            total = len(residues_sorted)
            for i in range(0, total, 13):
                chunk = residues_sorted[i : i + 13]
                ser_num = i // 13 + 1
                line = (
                    f"SEQRES {ser_num:3d} {chain:1s} {total:4d}  "
                    + " ".join(f"{res:>3}" for res in chunk)
                )
                seqres_lines.append(line)

        insert_idx = next(
            (idx for idx, line in enumerate(pdb_lines) if line.startswith(("ATOM", "HETATM"))),
            len(pdb_lines),
        )
        pdb_lines = pdb_lines[:insert_idx] + seqres_lines + pdb_lines[insert_idx:]

        pdb_path.write_text("\n".join(pdb_lines) + "\n")


def run_vendor(
    target: Target,
    pdb_path: Path,
    out_dir: Path,
    device: Optional[str],
    *,
    local_files_only: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = PredictConfig(
        chain_id=target.chain,
        device=device,
        mapping_pdb_id=target.pdb_id,
        local_files_only=local_files_only,
    )
    result = predict_all_pockets(str(pdb_path), target.chain, cfg=cfg)
    out_path = out_dir / f"{target.name}_deepallo.json"
    out_path.write_text(json.dumps(result, indent=2))
    return out_path


def run_poc_pipeline(
    target: Target,
    pdb_path: Path,
    out_dir: Path,
    device: Optional[str],
    *,
    local_files_only: bool = False,
) -> Path:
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
        local_files_only=local_files_only,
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
        "--local",
        action="store_true",
        help="Require local Hugging Face weights only (skip downloads)",
    )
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
        vendor_json = run_vendor(
            target,
            pdb_path,
            vendor_out,
            device=device,
            local_files_only=args.local,
        )
        print(f"  -> {vendor_json.relative_to(repo_root)}")

        print(f"[AlloFlow-Lite] Running PoC pipeline for {target.name}...")
        agg_path = run_poc_pipeline(
            target,
            pdb_path,
            poc_out,
            device=device,
            local_files_only=args.local,
        )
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
