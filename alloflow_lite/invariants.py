from dataclasses import dataclass
from typing import Dict, List


@dataclass
class MappingReport:
    total_pockets: int
    total_residues: int
    mapped_residues: int
    mapping_fraction: float
    pockets_dropped: int


def residue_mapping_invariants(
    pockets_residue_indices: List[List[str]],
    seq_indices_map: Dict[str, int],
) -> MappingReport:
    total_res = 0
    mapped = 0
    dropped = 0
    for residues in pockets_residue_indices:
        total_res += len(residues)
        m = sum(1 for r in residues if r in seq_indices_map)
        mapped += m
        if m == 0:
            dropped += 1

    frac = 0.0 if total_res == 0 else mapped / total_res
    return MappingReport(
        total_pockets=len(pockets_residue_indices),
        total_residues=total_res,
        mapped_residues=mapped,
        mapping_fraction=frac,
        pockets_dropped=dropped,
    )

