from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from .targets import Target, fallback_candidates


def load_asd_table(path: Path) -> List[List[str]]:
    """Parse an ASD release TSV into rows, skipping the header."""
    if not path.exists():
        return []
    rows: List[List[str]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return rows
    for line in lines[1:]:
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
    *,
    allow_missing: bool = False,
) -> Dict[str, Path]:
    """Materialise ASD residue annotations as JSON truth files."""
    truth_root.mkdir(parents=True, exist_ok=True)

    def _truth_from_asd_file(asd_file: Path, pdb_id: str, chain: str) -> List[Dict[str, Iterable[str]]]:
        if not asd_file.exists():
            return []
        rows = load_asd_table(asd_file)
        matches = [row for row in rows if len(row) >= 5 and row[4].upper() == pdb_id.upper()]
        if not matches:
            return []
        truth_sites: List[Dict[str, Iterable[str]]] = []
        for entry in matches:
            residue_field = entry[-1]
            chunks = residue_field.split(";")
            truth_sites.extend(_extract_truth(chunks, chain))
        if not truth_sites:
            return []
        unique_sites: list[Dict[str, Iterable[str]]] = []
        seen: set[tuple[str, ...]] = set()
        for site in truth_sites:
            residues = tuple(site.get("residue_indices", ()))
            if not residues or residues in seen:
                continue
            seen.add(residues)
            unique_sites.append(site)
        return unique_sites

    written: Dict[str, Path] = {}
    fallbacks = fallback_candidates(asd_path)

    for target in targets:
        truth_path = truth_root / f"{target.name}_truth.json"
        if truth_path.exists():
            written[target.name] = truth_path
            continue

        used_source = asd_path
        truth_sites = _truth_from_asd_file(asd_path, target.pdb_id, target.chain)

        if not truth_sites:
            for fallback in fallbacks:
                truth_sites = _truth_from_asd_file(fallback, target.pdb_id, target.chain)
                if truth_sites:
                    used_source = fallback
                    print(f"[Phase0] Falling back to ASD 2019 for {target.name} -> {fallback}")
                    break

        if not truth_sites:
            message = (
                f"ASD entries for {target.name} do not list residues for chain {target.chain} "
                f"in primary {asd_path} and 2019 fallbacks (same dir and repo data/)."
            )
            if allow_missing:
                print(f"[Phase0][warn] {message} Skipping truth for this target.")
                continue
            raise RuntimeError(message)

        payload = {"sites": truth_sites, "source": str(used_source.resolve())}
        truth_path.write_text(json.dumps(payload, indent=2))
        written[target.name] = truth_path
        print(f"[Phase0] Wrote truth file {truth_path.relative_to(truth_root.parent)}")

    return written
