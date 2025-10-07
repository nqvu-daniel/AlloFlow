"""Report ASD residue-list chain coverage for a manifest of PDB:CHAIN targets.

Usage examples:

  PYTHONPATH=$PWD python scripts/report_asd_chain_coverage.py \
    --manifest data/phase0_eval_ids_2025-09-30.txt \
    --out-fixed data/phase0_eval_ids_2025-09-30.corrected.txt

  # Pre-expand a manifest to enumerate all ASD-supported chains per PDB
  PYTHONPATH=$PWD python scripts/report_asd_chain_coverage.py \
    --manifest data/phase0_eval_ids_2025-09-30.txt \
    --out-expanded data/phase0_eval_ids_2025-09-30.expanded.txt

This checks both the 2023-09 ASD file under vendor/deepallo-main/source_data/
and the 2019 fallback under data/ASD_Release_201909_AS.txt.
"""

from __future__ import annotations

import argparse
import sys
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
ASD_PRIMARY = REPO_ROOT / "vendor" / "deepallo-main" / "source_data" / "ASD_Release_202309_AS.txt"
ASD_FALLBACKS = [
    REPO_ROOT / "vendor" / "deepallo-main" / "source_data" / "ASD_Release_201909_AS.txt",
    REPO_ROOT / "data" / "ASD_Release_201909_AS.txt",
]


@dataclass(frozen=True)
class Entry:
    pdb: str
    chain: str


def read_manifest(path: Path) -> list[Entry]:
    out: list[Entry] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            pdb, chain = line.split(":", 1)
        except ValueError:
            raise SystemExit(f"Malformed manifest entry: '{line}' (expected PDB:CHAIN)")
        out.append(Entry(pdb.upper(), chain.upper()))
    return out


def _all_asd_paths() -> list[Path]:
    paths: list[Path] = []
    paths.append(ASD_PRIMARY)
    # same-dir token swap if exists
    if ASD_PRIMARY.name.endswith("202309_AS.txt"):
        paths.append(ASD_PRIMARY.with_name(ASD_PRIMARY.name.replace("202309", "201909")))
    for p in ASD_FALLBACKS:
        paths.append(p)
    # de-duplicate while preserving order
    seen = set()
    uniq: list[Path] = []
    for p in paths:
        if p in seen:
            continue
        seen.add(p)
        uniq.append(p)
    return uniq


def available_truth_chains(pdb_id: str, paths: Sequence[Path]) -> set[str]:
    chains: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        try:
            for raw in path.read_text(encoding="utf-8").splitlines()[1:]:
                cols = raw.split("\t")
                if len(cols) < 5 or cols[4].upper() != pdb_id.upper():
                    continue
                tail = (cols[-1] or "").replace("\r", "")
                for m in re.finditer(r"Chain\s+([A-Za-z0-9])\s*:", tail):
                    chains.add(m.group(1))
        except Exception:
            continue
    return chains


def modulator_chain(pdb_id: str, paths: Sequence[Path]) -> str | None:
    for path in paths:
        if not path.exists():
            continue
        try:
            for raw in path.read_text(encoding="utf-8").splitlines()[1:]:
                cols = raw.split("\t")
                if len(cols) < 8 or cols[4].upper() != pdb_id.upper():
                    continue
                val = (cols[7] or "").strip()
                if val:
                    return val
        except Exception:
            continue
    return None


def recommend_chain(current: str, avail: set[str], mod: str | None) -> str | None:
    if current in avail:
        return current
    if not avail:
        return None
    if mod in avail:
        return mod
    if len(avail) == 1:
        return next(iter(avail))
    return sorted(avail)[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="Report ASD chain coverage and optionally write corrected/expanded manifests")
    ap.add_argument("--manifest", required=True, help="Path to PDB:CHAIN manifest file")
    ap.add_argument("--out-fixed", help="Write corrected manifest here (optional)")
    ap.add_argument("--out-expanded", help="Write expanded manifest (all ASD chains per PDB) here (optional)")
    args = ap.parse_args()

    manifest = Path(args.manifest)
    entries = read_manifest(manifest)
    asd_paths = _all_asd_paths()

    fixed_lines: list[str] = []
    print("spec\tchains\tmod_chain\trecommended\tstatus")
    for e in entries:
        avail = available_truth_chains(e.pdb, asd_paths)
        mod = modulator_chain(e.pdb, asd_paths)
        rec = recommend_chain(e.chain, avail, mod)
        status = "ok" if rec == e.chain else ("fixed" if rec else "no_truth")
        chains_s = ",".join(sorted(avail)) if avail else "-"
        mod_s = mod or "-"
        rec_s = rec or "-"
        print(f"{e.pdb}:{e.chain}\t{chains_s}\t{mod_s}\t{rec_s}\t{status}")
        fixed_lines.append(f"{e.pdb}:{rec_s if rec else e.chain}")

    if args.out_fixed:
        out = Path(args.out_fixed)
        out.write_text("\n".join(fixed_lines) + "\n", encoding="utf-8")
        rel = out.resolve().relative_to(REPO_ROOT)
        print(f"[report] Wrote corrected manifest to {rel}")

    if args.out_expanded:
        # Build an expanded manifest that lists each ASD-supported chain per PDB exactly once.
        order: list[str] = []
        first_chain_by_pdb: dict[str, str] = {}
        for e in entries:
            if e.pdb not in order:
                order.append(e.pdb)
                first_chain_by_pdb[e.pdb] = e.chain

        expanded_lines: list[str] = []
        for pdb in order:
            avail = available_truth_chains(pdb, asd_paths)
            if avail:
                for ch in sorted(avail):
                    expanded_lines.append(f"{pdb}:{ch}")
            else:
                # No ASD coverage found; keep the first-seen chain from the original manifest.
                expanded_lines.append(f"{pdb}:{first_chain_by_pdb[pdb]}")

        out_exp = Path(args.out_expanded)
        out_exp.write_text("\n".join(expanded_lines) + "\n", encoding="utf-8")
        rel_exp = out_exp.resolve().relative_to(REPO_ROOT)
        print(f"[report] Wrote expanded manifest to {rel_exp}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
