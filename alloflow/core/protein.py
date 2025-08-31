"""Protein data structures and validation."""

from typing import Optional

import numpy as np
from pydantic import BaseModel, Field, validator


class Protein(BaseModel):
    """Protein structure representation with validation."""

    pdb_id: str = Field(..., description="PDB identifier or custom ID")
    sequence: str = Field(
        ..., min_length=10, description="Single-letter amino acid sequence"
    )
    structure: np.ndarray = Field(..., description="3D coordinates (N, 3)")
    chain_id: str = Field("A", description="Chain identifier")
    resolution: Optional[float] = Field(
        None, ge=0.5, le=10.0, description="Structure resolution (Å)"
    )
    method: Optional[str] = Field(
        None, description="Structure determination method (X-ray, NMR, etc.)"
    )
    organism: Optional[str] = Field(None, description="Source organism")
    
    class Config:
        arbitrary_types_allowed = True  # For numpy arrays
        validate_assignment = True

    @validator("sequence")
    def validate_sequence(cls, v: str) -> str:
        """Ensure valid amino acid sequence."""
        valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
        v = v.upper().strip()
        
        if not all(aa in valid_aa for aa in v):
            invalid_chars = set(v) - valid_aa
            raise ValueError(f"Invalid amino acid characters: {invalid_chars}")
        
        return v

    @validator("structure")
    def validate_structure(cls, v: np.ndarray) -> np.ndarray:
        """Validate 3D coordinate array."""
        if not isinstance(v, np.ndarray):
            raise ValueError("Structure must be a numpy array")
        
        if v.ndim != 2 or v.shape[1] != 3:
            raise ValueError("Structure must have shape (N, 3)")
        
        if v.shape[0] == 0:
            raise ValueError("Structure cannot be empty")
        
        # Check for reasonable coordinate ranges (in Angstroms)
        if np.any(np.abs(v) > 1000):
            raise ValueError("Coordinates exceed reasonable range (±1000 Å)")
        
        # Check for NaN or infinite values
        if not np.isfinite(v).all():
            raise ValueError("Structure contains NaN or infinite values")
        
        return v

    @validator("pdb_id")
    def validate_pdb_id(cls, v: str) -> str:
        """Validate PDB ID format."""
        v = v.strip().upper()
        
        if len(v) < 1:
            raise ValueError("PDB ID cannot be empty")
        
        if len(v) > 20:
            raise ValueError("PDB ID too long (max 20 characters)")
        
        return v

    def get_residue_count(self) -> int:
        """Get number of residues."""
        return len(self.sequence)

    def get_atom_count(self) -> int:
        """Get number of atoms in structure."""
        return self.structure.shape[0]

    def is_large_protein(self, threshold: int = 500) -> bool:
        """Check if protein exceeds size threshold."""
        return self.get_residue_count() > threshold

    def is_membrane_protein(self) -> bool:
        """Heuristic check for membrane proteins based on hydrophobicity."""
        hydrophobic_aa = set("AILMFPVW")
        hydrophobic_fraction = sum(
            1 for aa in self.sequence if aa in hydrophobic_aa
        ) / len(self.sequence)
        
        # Membrane proteins typically have >40% hydrophobic residues
        return hydrophobic_fraction > 0.4

    def get_center_of_mass(self) -> np.ndarray:
        """Calculate center of mass of the protein."""
        return np.mean(self.structure, axis=0)

    def get_bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        """Get bounding box coordinates (min, max)."""
        return np.min(self.structure, axis=0), np.max(self.structure, axis=0)

    def get_radius_of_gyration(self) -> float:
        """Calculate radius of gyration."""
        center = self.get_center_of_mass()
        distances_sq = np.sum((self.structure - center) ** 2, axis=1)
        return np.sqrt(np.mean(distances_sq))

    def sequence_matches_structure(self) -> bool:
        """Check if sequence length matches structure (for CA-only structures)."""
        # For CA-only structures, atom count should equal residue count
        expected_atoms = self.get_residue_count()
        actual_atoms = self.get_atom_count()
        
        # Allow some flexibility for different atom representations
        return abs(actual_atoms - expected_atoms) <= expected_atoms * 0.1