"""Ensemble and conformer data structures."""

from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field, validator


class Conformer(BaseModel):
    """Single protein conformation within an ensemble."""

    id: str = Field(..., description="Unique conformer identifier")
    coordinates: np.ndarray = Field(..., description="3D coordinates (N, 3)")
    energy: Optional[float] = Field(
        None, description="Conformer energy (kcal/mol) if available"
    )
    weight: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Statistical weight in ensemble"
    )
    rmsd_from_reference: Optional[float] = Field(
        None, ge=0.0, description="RMSD from reference structure (Å)"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional conformer metadata"
    )

    class Config:
        arbitrary_types_allowed = True

    @validator("coordinates")
    def validate_coordinates(cls, v: np.ndarray) -> np.ndarray:
        """Validate coordinate array."""
        if not isinstance(v, np.ndarray):
            raise ValueError("Coordinates must be a numpy array")
        
        if v.ndim != 2 or v.shape[1] != 3:
            raise ValueError("Coordinates must have shape (N, 3)")
        
        if v.shape[0] == 0:
            raise ValueError("Coordinates cannot be empty")
        
        if not np.isfinite(v).all():
            raise ValueError("Coordinates contain NaN or infinite values")
        
        return v

    def get_atom_count(self) -> int:
        """Get number of atoms in conformer."""
        return self.coordinates.shape[0]

    def get_center_of_mass(self) -> np.ndarray:
        """Calculate center of mass."""
        return np.mean(self.coordinates, axis=0)

    def calculate_rmsd(self, other: "Conformer") -> float:
        """Calculate RMSD to another conformer."""
        if self.coordinates.shape != other.coordinates.shape:
            raise ValueError("Conformers must have same number of atoms")
        
        diff = self.coordinates - other.coordinates
        return np.sqrt(np.mean(np.sum(diff**2, axis=1)))


class Ensemble(BaseModel):
    """Conformational ensemble containing multiple protein structures."""

    protein_id: str = Field(..., description="Associated protein identifier")
    conformers: List[Conformer] = Field(
        ..., min_items=1, description="List of conformers in ensemble"
    )
    method: str = Field(..., description="Ensemble generation method")
    parameters: Dict[str, Any] = Field(
        default_factory=dict, description="Generation parameters"
    )
    temperature: Optional[float] = Field(
        None, gt=0.0, description="Sampling temperature (K)"
    )
    creation_timestamp: Optional[str] = Field(
        None, description="ISO timestamp of ensemble creation"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional ensemble metadata"
    )

    class Config:
        validate_assignment = True

    @validator("conformers")
    def validate_conformers(cls, v: List[Conformer]) -> List[Conformer]:
        """Validate conformer list consistency."""
        if not v:
            raise ValueError("Ensemble must contain at least one conformer")
        
        # Check coordinate dimensions consistency
        first_shape = v[0].coordinates.shape
        for i, conformer in enumerate(v[1:], 1):
            if conformer.coordinates.shape != first_shape:
                raise ValueError(
                    f"Conformer {i} has inconsistent coordinate shape: "
                    f"{conformer.coordinates.shape} vs {first_shape}"
                )
        
        # Check for duplicate IDs
        ids = [conf.id for conf in v]
        if len(set(ids)) != len(ids):
            raise ValueError("Conformer IDs must be unique")
        
        return v

    def get_size(self) -> int:
        """Get number of conformers in ensemble."""
        return len(self.conformers)

    def get_atom_count(self) -> int:
        """Get number of atoms per conformer."""
        return self.conformers[0].get_atom_count() if self.conformers else 0

    def get_reference_conformer(self) -> Conformer:
        """Get reference conformer (first in ensemble)."""
        if not self.conformers:
            raise ValueError("Empty ensemble has no reference conformer")
        return self.conformers[0]

    def calculate_diversity_metrics(self) -> Dict[str, float]:
        """Calculate ensemble diversity metrics."""
        if len(self.conformers) < 2:
            return {"mean_rmsd": 0.0, "max_rmsd": 0.0, "diversity_index": 0.0}
        
        # Calculate pairwise RMSDs
        rmsds = []
        n_conformers = len(self.conformers)
        
        for i in range(n_conformers):
            for j in range(i + 1, n_conformers):
                rmsd = self.conformers[i].calculate_rmsd(self.conformers[j])
                rmsds.append(rmsd)
        
        mean_rmsd = np.mean(rmsds)
        max_rmsd = np.max(rmsds)
        
        # Diversity index: normalized mean RMSD
        # Higher values indicate more diverse ensembles
        diversity_index = mean_rmsd / (1.0 + mean_rmsd)
        
        return {
            "mean_rmsd": float(mean_rmsd),
            "max_rmsd": float(max_rmsd), 
            "diversity_index": float(diversity_index),
            "n_comparisons": len(rmsds),
        }

    def filter_by_energy(self, max_energy: float) -> "Ensemble":
        """Filter ensemble to conformers below energy threshold."""
        filtered_conformers = [
            conf for conf in self.conformers
            if conf.energy is None or conf.energy <= max_energy
        ]
        
        if not filtered_conformers:
            raise ValueError(f"No conformers below energy threshold {max_energy}")
        
        return Ensemble(
            protein_id=self.protein_id,
            conformers=filtered_conformers,
            method=f"{self.method}_filtered",
            parameters={**self.parameters, "max_energy": max_energy},
            temperature=self.temperature,
            metadata={**self.metadata, "filtered": True},
        )

    def get_boltzmann_weights(self, temperature: Optional[float] = None) -> np.ndarray:
        """Calculate Boltzmann weights from energies."""
        temp = temperature or self.temperature or 300.0  # Default 300K
        kb = 0.001987204  # Boltzmann constant in kcal/mol/K
        
        energies = []
        for conf in self.conformers:
            if conf.energy is None:
                raise ValueError("Cannot calculate Boltzmann weights without energies")
            energies.append(conf.energy)
        
        energies = np.array(energies)
        
        # Shift energies to prevent numerical overflow
        min_energy = np.min(energies)
        shifted_energies = energies - min_energy
        
        # Calculate weights
        weights = np.exp(-shifted_energies / (kb * temp))
        weights = weights / np.sum(weights)  # Normalize
        
        return weights

    def get_weighted_average_coordinates(self) -> np.ndarray:
        """Get Boltzmann-weighted average coordinates."""
        try:
            weights = self.get_boltzmann_weights()
        except ValueError:
            # Use uniform weights if no energies available
            weights = np.ones(len(self.conformers)) / len(self.conformers)
        
        weighted_coords = np.zeros_like(self.conformers[0].coordinates)
        
        for weight, conformer in zip(weights, self.conformers):
            weighted_coords += weight * conformer.coordinates
        
        return weighted_coords