#!/usr/bin/env python
"""Vendor-aligned preprocessing pipeline (DeepAllo 1–4) without pickles.

Replicates the PasserRank/DeepAllo preprocessing steps while emitting JSON
artifacts compatible with our environment (avoids pickle version issues).

Outputs (under --out-root, default: data/vendor_prep/):
  - pdb_info.json:            collected PDBs with single-chain modulators and residues
  - pdb_distance.json:        PDBs within distance threshold of nearest pocket
  - pdb_diverse.json:         identity-filtered set (greedy, ≤ threshold)
  - featurized/<PDB>.json:    per-pocket features + labels (nearest, N_ATOMS rule)

Notes:
  - Uses our DeepAllo wrapper to run fpocket and parse pockets/centroids.
  - Optional resolution filter is best-effort (scrapes RCSB page); disable via --skip-resolution.
  - Sequence-identity uses vendor's utils (Bio.Align) for parity.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENDOR_ROOT = REPO_ROOT / "vendor" / "deepallo-main"
if str(VENDOR_ROOT) not in sys.path:
    sys.path.insert(0, str(VENDOR_ROOT))

from scripts.run_phase0_benchmark import download_pdb  # reuse converter + cache
from alloflow_lite.deepallo_api import PredictConfig, predict_all_pockets


ASD_PRIMARY = VENDOR_ROOT / "source_data" / "ASD_Release_202309_AS.txt"


def _read_asd_lines(path: Path) -> List[List[str]]:
    rows: List[List[str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines()[1:]:
        line = raw.strip()
        if not line:
            continue
        rows.append(line.split("\t"))
    return rows


def _extract_residues(field: str, chain: str) -> List[Tuple[str, str, str]]:
    # Input field example: "Chain A:ILE92,PRO105; Chain B:..."
    residues: List[Tuple[str, str, str]] = []
    for chunk in field.split("; "):
        parts = chunk.replace(":", ",").split(",")
        if not parts or not parts[0].strip().lower().startswith("chain"):
            continue
        ch = parts[0].strip()[-1]
        if ch != chain:
            continue
        for token in parts[1:]:
            token = token.strip()
            if len(token) < 4:
                continue
            residues.append((ch, token[:3], token[3:]))
    return residues


def _get_resolution_from_rcsb(pdb_id: str) -> Optional[float]:
    import requests

    url = f"https://www.rcsb.org/structure/{pdb_id}"
    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code != 200:
            return None
        text = resp.text.replace("&nbsp", " ")
        if "Resolution: </strong>" not in text:
            return None
        tail = text.split("Resolution: </strong>", 1)[1]
        return float(tail[:5])
    except Exception:
        return None


def _ligand_center_of_mass(pdb_path: Path, modulator: str, mod_id: str, chain: str) -> Optional[Tuple[float, float, float]]:
    try:
        lines = pdb_path.read_text().splitlines()
    except Exception:
        return None
    sx = sy = sz = 0.0
    cnt = 0
    for line in lines:
        if line.startswith("HETATM") and modulator == line[17:20].strip() and line[21] == chain and mod_id == line[22:26].strip():
            try:
                sx += float(line[30:38]); sy += float(line[38:46]); sz += float(line[46:54])
                cnt += 1
            except Exception:
                continue
    if cnt == 0:
        return None
    return sx / cnt, sy / cnt, sz / cnt


def _pocket_distance_to(lig: Tuple[float, float, float], cen: Optional[Sequence[float]]) -> Optional[float]:
    if cen is None:
        return None
    x, y, z = lig
    try:
        dx = float(cen[0]) - x; dy = float(cen[1]) - y; dz = float(cen[2]) - z
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    except Exception:
        return None


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def _write_pickle(path: Path, obj: object) -> None:
    import pickle

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        # Use highest protocol for efficiency; contents are built-ins only
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def step1_collect(asd_path: Path, out_root: Path, *, skip_resolution: bool, res_max: float, emit_pickle: bool) -> Dict[str, dict]:
    rows = _read_asd_lines(asd_path)
    # Keep best entry per PDB (most residues) subject to single-chain & single-modulator
    best: Dict[str, dict] = {}
    for cols in rows:
        if len(cols) < 18:
            continue
        pdb = cols[4].strip()
        mod_alias = cols[6].strip()
        chains_field = cols[7].strip()
        mod_id = cols[11].strip()
        residues_field = cols[-1].strip()

        chains = [c for c in chains_field.split(";") if c]
        if len(set(chains)) != 1:
            continue
        chain = chains[0]
        mods = [m for m in mod_alias.split(";") if m]
        if len(set(mods)) != 1:
            continue
        modulator = mods[0]
        residues = _extract_residues(residues_field, chain)
        if not residues:
            continue

        entry = best.get(pdb)
        if entry and len(residues) <= len(entry.get("residues", [])):
            continue

        best[pdb] = {
            "pdb": pdb,
            "chain": chain,
            "modulator": modulator,
            "mod_id": mod_id,
            "residues": residues,
        }

    # Resolution filter (best-effort)
    collected: Dict[str, dict] = {}
    for pdb, info in best.items():
        if skip_resolution:
            collected[pdb] = info
            continue
        res = _get_resolution_from_rcsb(pdb)
        if res is None or res > res_max:
            continue
        info["resolution"] = res
        collected[pdb] = info

    payload = {k: v for k, v in collected.items()}
    _write_json(out_root / "pdb_info.json", payload)
    if emit_pickle:
        _write_pickle(out_root / "pdb_info.pkl", payload)
    return collected


def step2_filter_by_distance(entries: Dict[str, dict], out_root: Path, *, pdb_dir: Path, distance_thresh: float, local_only: bool, emit_pickle: bool) -> Dict[str, dict]:
    kept: Dict[str, dict] = {}
    for pdb, info in entries.items():
        # Download PDB (or convert mmCIF) and run fpocket via vendor wrapper to get pocket centroids
        pdb_path = download_pdb(pdb, pdb_dir / f"{pdb}.pdb")
        lig = _ligand_center_of_mass(pdb_path, info["modulator"], info["mod_id"], info["chain"])
        if lig is None:
            continue
        cfg = PredictConfig(chain_id=info["chain"], device=None, local_files_only=local_only, mapping_pdb_id=pdb)
        result = predict_all_pockets(str(pdb_path), info["chain"], cfg=cfg)
        dists: List[float] = []
        for p in result.get("pockets", []):
            dist = _pocket_distance_to(lig, p.get("centroid"))
            if dist is not None:
                dists.append(dist)
        if len(dists) <= 2:
            continue
        min_dist = min(dists)
        if min_dist <= distance_thresh:
            info2 = dict(info)
            info2["distance_min"] = float(min_dist)
            kept[pdb] = info2
    _write_json(out_root / "pdb_distance.json", kept)
    if emit_pickle:
        _write_pickle(out_root / "pdb_distance.pkl", kept)
    return kept


def step3_filter_by_identity(entries: Dict[str, dict], out_root: Path, *, threshold: float, emit_pickle: bool) -> Dict[str, dict]:
    # Greedy identity filter sorted by distance
    items = sorted(entries.items(), key=lambda kv: kv[1].get("distance_min", 1e9))
    seqs: List[str] = []
    selected: Dict[str, dict] = {}

    # sequence extractor from vendor utils for parity
    from utils.extract_sequence import extract_sequence  # type: ignore

    pdb_dir = REPO_ROOT / "data" / "pdbs"
    for pdb, info in items:
        seq = extract_sequence(str(pdb_dir / f"{pdb}.pdb"), info["chain"])  # type: ignore[arg-type]
        if not seq or len(seq) <= 10 or len(set(seq)) == 1:
            continue
        if not seqs:
            seqs.append(seq)
            info2 = dict(info); info2["sequence"] = seq
            selected[pdb] = info2
            continue
        try:
            from utils.sequence_identity import sequence_identity  # type: ignore
            idents = [sequence_identity(seq, s0) for s0 in seqs]
        except Exception:
            # Fallback: simple min‑length identity
            idents = [sum(1 for a, b in zip(seq, s0) if a == b) / min(len(seq), len(s0)) for s0 in seqs]
        if max(idents) <= threshold:
            seqs.append(seq)
            info2 = dict(info); info2["sequence"] = seq
            selected[pdb] = info2

    _write_json(out_root / "pdb_diverse.json", selected)
    if emit_pickle:
        _write_pickle(out_root / "pdb_diverse.pkl", selected)
    return selected


def step4_featurize(entries: Dict[str, dict], out_root: Path, *, pdb_dir: Path, chain_key: str = "chain", n_atoms: int = 9, local_only: bool, emit_pickle: bool) -> None:
    # For each PDB, compute pocket features/labels and per‑sequence annotations
    from utils.sequence_indices import sequence_indices  # type: ignore

    fea_root = out_root / "featurized"
    for pdb, info in entries.items():
        chain = info[chain_key]
        pdb_path = pdb_dir / f"{pdb}.pdb"
        cfg = PredictConfig(chain_id=chain, device=None, local_files_only=local_only, mapping_pdb_id=pdb)
        result = predict_all_pockets(str(pdb_path), chain, cfg=cfg)
        pockets = result.get("pockets", [])
        # labels: nearest pocket positive; also mark pockets with atom_count >= n_atoms
        # We need ligand COM again for nearest label
        lig = _ligand_center_of_mass(pdb_path, info["modulator"], info["mod_id"], chain)
        dists: List[Tuple[int, float]] = []
        for i, p in enumerate(pockets):
            d = _pocket_distance_to(lig, p.get("centroid")) if lig else None
            if d is not None:
                dists.append((i, d))
        nearest_idx = min(dists, key=lambda x: x[1])[0] if dists else -1

        atom_counts = [int(p.get("size_atoms", 0) or 0) for p in pockets]
        labels = [1 if (i == nearest_idx or atom_counts[i] >= n_atoms) else 0 for i in range(len(pockets))]

        # sequence annotations
        seq_indices = sequence_indices(pdb, chain)
        sequence = info.get("sequence", "")
        seq_labels = ["N"] * len(sequence)
        for i, p in enumerate(pockets):
            if labels[i] != 1:
                continue
            for res_idx in p.get("residue_indices", []):
                if res_idx in seq_indices and seq_indices[res_idx] < len(sequence):
                    seq_labels[seq_indices[res_idx]] = "Y"

        payload = {
            "pdb": pdb,
            "chain": chain,
            "sequence": sequence,
            "sequence_labels": "".join(seq_labels) if sequence else None,
            "seq_indices": seq_indices,
            "pockets": [
                {
                    "index": p.get("index"),
                    "centroid": p.get("centroid"),
                    "size_atoms": int(p.get("size_atoms", 0) or 0),
                    "residue_indices": p.get("residue_indices", []),
                    "fpocket_features": p.get("fpocket_features", {}),
                    "label": int(labels[i]),
                    "nearest": int(i == nearest_idx),
                    "atom_count_hit": int(atom_counts[i] >= n_atoms),
                }
                for i, p in enumerate(pockets)
            ],
        }
        _write_json(fea_root / f"{pdb}.json", payload)
        if emit_pickle:
            _write_pickle(fea_root / f"{pdb}.pkl", payload)


def main() -> int:
    ap = argparse.ArgumentParser(description="Vendor-aligned preprocessing pipeline (JSON outputs)")
    ap.add_argument("--asd", default=str(ASD_PRIMARY), help="Path to ASD release TSV (2023-09 by default)")
    ap.add_argument("--out-root", default="data/vendor_prep", help="Output root directory")
    ap.add_argument("--pdb-dir", default="data/pdbs", help="Local PDB download directory")
    ap.add_argument("--skip-resolution", action="store_true", help="Skip resolution filtering")
    ap.add_argument("--resolution-max", type=float, default=3.0, help="Maximum allowed resolution (Å)")
    ap.add_argument("--distance-thresh", type=float, default=10.0, help="Maximum distance (Å) from ligand to nearest pocket")
    ap.add_argument("--identity-thresh", type=float, default=0.25, help="Maximum sequence identity for greedy selection")
    ap.add_argument("--n-atoms", type=int, default=9, help="Minimum atom count for positive label (secondary rule)")
    ap.add_argument("--local", action="store_true", help="Require local HF files only (no downloads)")
    ap.add_argument("--emit-pickle", action="store_true", help="Also write pickle artifacts alongside JSON")
    args = ap.parse_args()

    asd_path = Path(args.asd)
    out_root = Path(args.out_root)
    pdb_dir = Path(args.pdb_dir)

    if not asd_path.exists():
        raise SystemExit(f"ASD file not found: {asd_path}")

    pdb_info = step1_collect(asd_path, out_root, skip_resolution=args.skip_resolution, res_max=args.resolution_max, emit_pickle=args.emit_pickle)
    pdb_distance = step2_filter_by_distance(pdb_info, out_root, pdb_dir=pdb_dir, distance_thresh=args.distance_thresh, local_only=args.local, emit_pickle=args.emit_pickle)
    pdb_diverse = step3_filter_by_identity(pdb_distance, out_root, threshold=args.identity_thresh, emit_pickle=args.emit_pickle)
    step4_featurize(pdb_diverse, out_root, pdb_dir=pdb_dir, n_atoms=args.n_atoms, local_only=args.local, emit_pickle=args.emit_pickle)
    print(f"[vendor-prep] Done. See: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
