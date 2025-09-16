"""AlloFlow-Lite (NMA) — ANM conformer generation.

Lightweight ProDy-based ANM sampling to create small ensembles of conformers
for downstream pocket detection and aggregation. Keeps sampling deterministic
by seed and avoids modifying the input structure.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional


@dataclass
class ANMConfig:
    n_conformers: int = 8
    n_modes: int = 6  # non-trivial modes to sample (skipping rigid/zero)
    rmsd_target: float = 1.0  # Å, approximate per-conformer backbone RMSD
    rmsd_min: float = 0.6
    rmsd_max: float = 1.5
    selection: str = "name CA"  # atom selection for ANM
    cutoff: float = 15.0
    gamma: float = 1.0
    seed: int = 0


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
        from prody import ANM, calcModes, parsePDB, writePDB
        from prody import confProDy, LOGGER
        from prody.measure import calcRMSD
    except Exception as e:
        raise RuntimeError("ProDy is required for ANM generation. Please install `prody`.") from e

    confProDy(verbosity="none")
    LOGGER.verbosity = "none"

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    structure = parsePDB(pdb_path)
    sel = structure.select(cfg.selection)
    if sel is None or sel.numAtoms() < 10:
        raise RuntimeError("Selection too small for ANM (selection='name CA').")

    anm = ANM("AlloFlowLite-ANM")
    anm.buildHessian(sel, cutoff=cfg.cutoff, gamma=cfg.gamma)
    calcModes(anm, n_modes=cfg.n_modes + 6)  # add extra to skip rigid modes

    # Determine the first non-trivial mode index (skip 6 rigid-body modes)
    mode_offset = 6
    modes = [anm[i] for i in range(mode_offset, mode_offset + cfg.n_modes)]

    rng = np.random.default_rng(cfg.seed)
    written: List[Path] = []

    # Coordinates of the selection; keep a copy to compute RMSD
    ref_coords = sel.getCoords().copy()

    for i in range(cfg.n_conformers):
        # Select a mode (cycle) and a sign; sample amplitude towards target RMSD
        mode = modes[i % len(modes)]
        sign = -1.0 if (i % 2) else 1.0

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
                mode = modes[(i + attempt + 1) % len(modes)]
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
        full_sel = full.select(cfg.selection)
        if full_sel is None:
            raise RuntimeError("Unexpected selection failure on full structure.")
        full_sel.setCoords(deformed.getCoords())

        out_path = out / f"conformer_{i:02d}.pdb"
        writePDB(str(out_path), full)
        written.append(out_path)

    return written
