from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Target:
    """Simple container that mirrors the benchmark runner's Target signature."""

    pdb_id: str
    chain: str
    n_conformers: int = 8

    @property
    def name(self) -> str:
        return f"{self.pdb_id}_{self.chain}"


def fallback_candidates(primary: Path) -> list[Path]:
    """Return sibling ASD files that look like fallbacks (e.g. 2019 release)."""
    if primary.suffix != ".txt":
        return []
    swaps = []
    stem = primary.name
    if "2023" in stem:
        swaps.append(stem.replace("202309", "201909"))
        swaps.append(stem.replace("2023", "2019"))
    elif "2022" in stem:
        swaps.append(stem.replace("2022", "2019"))
    elif "2021" in stem:
        swaps.append(stem.replace("2021", "2019"))
    return [
        primary.with_name(candidate)
        for candidate in swaps
        if candidate != stem
    ]


def collect_truth_chains(pdb_id: str, asd_paths: Sequence[Path]) -> set[str]:
    """Return chains that list residues for the PDB across ASD tables."""
    chains: set[str] = set()
    for path in asd_paths:
        if not path.exists():
            continue
        try:
            for raw in path.read_text(encoding="utf-8").splitlines()[1:]:
                cols = raw.split("\t")
                if len(cols) < 5 or cols[4].upper() != pdb_id.upper():
                    continue
                tail = (cols[-1] or "").replace("\r", "")
                for match in re.finditer(r"Chain\s+([A-Za-z0-9])\s*:", tail):
                    chains.add(match.group(1))
        except Exception:
            continue
    return chains


def modulator_chain(pdb_id: str, asd_paths: Sequence[Path]) -> str | None:
    """Return the modulator_chain (column 8) if present for the PDB."""
    for path in asd_paths:
        if not path.exists():
            continue
        try:
            for raw in path.read_text(encoding="utf-8").splitlines()[1:]:
                cols = raw.split("\t")
                if len(cols) < 8 or cols[4].upper() != pdb_id.upper():
                    continue
                value = (cols[7] or "").strip()
                if value:
                    return value
        except Exception:
            continue
    return None


def adjust_targets_to_asd_chains(
    targets: Sequence[Target],
    asd_primary: Path,
    *,
    prefer_modulator: bool = True,
) -> Sequence[Target]:
    """Adjust chain IDs to ones that actually have ASD residues."""
    fallbacks = fallback_candidates(asd_primary)
    asd_pool = [asd_primary, *fallbacks]

    updated: list[Target] = []
    for target in targets:
        available = collect_truth_chains(target.pdb_id, asd_pool)
        if target.chain in available or not available:
            updated.append(target)
            continue

        chosen = None
        if prefer_modulator:
            mod = modulator_chain(target.pdb_id, asd_pool)
            if mod in available:
                chosen = mod

        if chosen is None:
            if len(available) == 1:
                chosen = next(iter(available))
            elif available:
                chosen = sorted(available)[0]

        if chosen and chosen != target.chain:
            print(f"[Phase0] Adjusting chain for {target.pdb_id}: {target.chain} -> {chosen} (from ASD)")
            updated.append(Target(target.pdb_id, chosen, target.n_conformers))
        else:
            updated.append(target)

    return tuple(updated)


def expand_targets_to_all_asd_chains(
    targets: Sequence[Target],
    asd_primary: Path,
) -> Sequence[Target]:
    """Expand each PDB entry to all ASD-supported chains."""
    fallbacks = fallback_candidates(asd_primary)
    asd_pool = [asd_primary, *fallbacks]

    nconf_by_pdb: dict[str, int] = {}
    order: list[str] = []
    for target in targets:
        if target.pdb_id not in nconf_by_pdb:
            nconf_by_pdb[target.pdb_id] = target.n_conformers
            order.append(target.pdb_id)

    out: list[Target] = []
    seen: set[str] = set()
    for pdb_id in order:
        available = collect_truth_chains(pdb_id, asd_pool)
        if not available:
            for target in targets:
                if target.pdb_id != pdb_id:
                    continue
                key = f"{target.pdb_id}_{target.chain}"
                if key in seen:
                    continue
                out.append(target)
                seen.add(key)
            continue

        chosen = sorted(available)
        print(f"[Phase0] Expanding {pdb_id} to chains: {','.join(chosen)} (from ASD)")
        for chain in chosen:
            key = f"{pdb_id}_{chain}"
            if key in seen:
                continue
            out.append(Target(pdb_id, chain, nconf_by_pdb[pdb_id]))
            seen.add(key)

    return tuple(out)


def _default_manifest_path() -> Path:
    candidates = [
        REPO_ROOT / "data" / "deepallo_train_ids_chains.txt",
        REPO_ROOT / "data" / "deepallo_train_ids.txt",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise SystemExit("Missing DeepAllo training manifest (expected deepallo_train_ids[_chains].txt).")


def load_default_targets() -> tuple[Target, ...]:
    """Load the tracked DeepAllo training manifest as PDB:CHAIN tuples."""
    manifest = _default_manifest_path()
    asd_primary = (
        REPO_ROOT
        / "vendor"
        / "deepallo-main"
        / "source_data"
        / "ASD_Release_202309_AS.txt"
    )

    asd_pool: list[Path] = []
    if asd_primary.exists():
        asd_pool = [asd_primary, *fallback_candidates(asd_primary)]

    targets: list[Target] = []
    seen: set[str] = set()
    pending_no_chain: list[str] = []

    def _append(pdb_id: str, chain: str) -> None:
        key = f"{pdb_id.upper()}_{chain.upper()}"
        if key in seen:
            return
        targets.append(Target(pdb_id.upper(), chain.upper()))
        seen.add(key)

    for raw in manifest.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            pdb_id, chain = line.split(":", 1)
            _append(pdb_id, chain)
        else:
            pending_no_chain.append(line.upper())

    if pending_no_chain and not asd_pool:
        raise SystemExit("ASD annotations not found; cannot expand DeepAllo manifest without chains.")

    for pdb_id in pending_no_chain:
        chains = collect_truth_chains(pdb_id, asd_pool) if asd_pool else set()
        if chains:
            for chain in sorted(chains):
                _append(pdb_id, chain)
        else:
            _append(pdb_id, "A")

    if not targets:
        raise SystemExit(f"No targets found in {manifest}")

    return tuple(targets)


DEFAULT_TARGETS: tuple[Target, ...] = load_default_targets()


def parse_targets(specs: Sequence[str] | None) -> Sequence[Target]:
    """Parse CLI target specs `PDB:CHAIN`; fall back to the default manifest."""
    if not specs:
        return DEFAULT_TARGETS

    parsed: list[Target] = []
    for spec in specs:
        if spec is None:
            continue
        value = spec.strip()
        if not value:
            continue
        try:
            pdb_id, chain = value.split(":", 1)
        except ValueError as exc:
            raise SystemExit(f"Invalid target spec '{value}'. Expected format PDB:CHAIN.") from exc
        parsed.append(Target(pdb_id.upper(), chain.upper()))
    return tuple(parsed)
