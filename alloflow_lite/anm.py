"""AlloFlow-Lite (NMA) — ANM conformer generation.

Lightweight ProDy-based ANM sampling to create ensembles of conformers for
downstream pocket detection and aggregation. Defaults follow literature
guidance for cryptic/allosteric pocket discovery: sample along the lowest
30 normal modes with ± displacements (~60 conformers total) as suggested by
Zheng, Proteins (2021; doi:10.1002/prot.26027) and J. Chem. Phys. (2023; doi:10.1063/5.0141630).

Keeps sampling deterministic by seed and avoids modifying the input structure.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple


@dataclass
class ANMConfig:
    # Literature-backed defaults: 30 lowest modes, ± per mode → ~60 conformers.
    # See: 10.1002/prot.26027 (2021); 10.1063/5.0141630 (2023).
    n_conformers: int = 8
    n_modes: int = 30  # non-trivial modes to sample (skipping rigid/zero)
    rmsd_target: float = 1.0  # Å, approximate per-conformer backbone RMSD
    rmsd_min: float = 0.6
    rmsd_max: float = 1.5
    selection: str = "name CA"  # atom selection for ANM (overridden by chain_id)
    chain_id: Optional[str] = None  # if set, restrict ANM to this chain (e.g., 'A')
    cutoff: float = 15.0
    gamma: float = 1.0
    seed: int = 0


def _extract_seqres(pdb_path: Path) -> List[str]:
    if not pdb_path.exists():
        return []
    lines = pdb_path.read_text().splitlines()
    return [line for line in lines if line.startswith("SEQRES")]


def _ensure_seqres(out_path: Path, seqres_lines: List[str]) -> None:
    if not seqres_lines:
        return
    if not out_path.exists():
        return
    lines = out_path.read_text().splitlines()
    if any(line.startswith("SEQRES") for line in lines):
        return
    insert_idx = next(
        (idx for idx, line in enumerate(lines) if line.startswith(("ATOM", "HETATM", "MODEL"))),
        len(lines),
    )
    new_lines = lines[:insert_idx] + seqres_lines + lines[insert_idx:]
    out_path.write_text("\n".join(new_lines) + "\n")


def generate_conformers(
    pdb_path: str,
    out_dir: str,
    cfg: Optional[ANMConfig] = None,
) -> List[Path]:
    """Generate ANM-based conformers using ProDy.

    - Returns a list of written conformer PDB paths (including the original as index 0 if desired in future versions).
    - Does not modify the input PDB.
    - Requires `prody` installed.
    """
    if cfg is None:
        cfg = ANMConfig()

    try:
        import numpy as np
        from prody import ANM, parsePDB, writePDB, confProDy, LOGGER
        from prody.measure import calcRMSD
    except Exception as e:
        raise RuntimeError("ProDy is required for ANM generation. Please install `prody`.") from e

    confProDy(verbosity="none")
    LOGGER.verbosity = "none"

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    structure = parsePDB(pdb_path)
    seqres_lines = _extract_seqres(Path(pdb_path))
    # Restrict the ANM to the working chain when requested (per-chain ensembles)
    sel_str = cfg.selection
    if cfg.chain_id:
        sel_str = f"chain {cfg.chain_id} and ({cfg.selection})"
    sel = structure.select(sel_str)
    if sel is None or sel.numAtoms() < 10:
        raise RuntimeError("Selection too small for ANM (check chain/selection criteria).")

    anm = ANM("AlloFlowLite-ANM")
    anm.buildHessian(sel, cutoff=cfg.cutoff, gamma=cfg.gamma)
    # Request enough modes to include 6 rigid-body + desired non-trivial modes
    anm.calcModes(cfg.n_modes + 6)

    # First non-trivial mode index (skip 6 rigid-body modes)
    mode_offset = 6
    modes = [anm[i] for i in range(mode_offset, mode_offset + cfg.n_modes)]
    # Enumerative ± schedule across the first n_modes (Zheng 2021/2023)
    # If n_conformers < 2*n_modes, cover a prefix of modes; if greater, cycle.
    schedule: List[Tuple[int, float]] = []  # (mode_idx_in_list, sign)
    pair_sequence: List[Tuple[int, float]] = []
    for j in range(len(modes)):
        pair_sequence.append((j, +1.0))
        pair_sequence.append((j, -1.0))
    if cfg.n_conformers <= len(pair_sequence):
        schedule = pair_sequence[: cfg.n_conformers]
    else:
        import math as _math
        reps = int(_math.ceil(cfg.n_conformers / float(len(pair_sequence)))) if pair_sequence else 0
        schedule = (pair_sequence * max(1, reps))[: cfg.n_conformers]

    rng = np.random.default_rng(cfg.seed)
    written: List[Path] = []

    # Coordinates of the selection; keep a copy to compute RMSD
    ref_coords = sel.getCoords().copy()

    for i in range(cfg.n_conformers):
        # Select mode/sign from the enumerative schedule
        j, sign = schedule[i]
        mode = modes[j]

        # Try a few times to avoid zero‑RMSD and keep within [rmsd_min, rmsd_max]
        attempt = 0
        max_attempts = 5
        deformed = sel.copy()
        while attempt < max_attempts:
            trial_amp = 1.0 * sign
            test_coords = ref_coords + mode.getEigvec().reshape(-1, 3) * trial_amp
            deformed.setCoords(test_coords)
            rmsd = float(calcRMSD(deformed.getCoords(), ref_coords))

            if rmsd <= 1e-8:
                # Degenerate displacement for this mode/selection; try next mode
                mode = modes[(j + attempt + 1) % len(modes)]
                attempt += 1
                continue

            # Scale to target and jitter a bit to avoid identical RMSDs
            scale = (cfg.rmsd_target / rmsd) * float(rng.uniform(0.9, 1.1))
            amp = trial_amp * scale
            new_coords = ref_coords + mode.getEigvec().reshape(-1, 3) * amp
            deformed.setCoords(new_coords)
            final_rmsd = float(calcRMSD(deformed.getCoords(), ref_coords))
            if cfg.rmsd_min <= final_rmsd <= cfg.rmsd_max:
                break
            attempt += 1

        # Write a copy of the full structure with deformed selection only
        # Map selection coordinates back into the full structure
        full = structure.copy()
        # Map back using the same selection string used to build the ANM
        full_sel = full.select(sel_str)
        if full_sel is None:
            raise RuntimeError("Unexpected selection failure on full structure.")
        full_sel.setCoords(deformed.getCoords())

        out_path = out / f"conformer_{i:02d}.pdb"
        writePDB(str(out_path), full)
        _ensure_seqres(out_path, seqres_lines)
        written.append(out_path)

    return written
