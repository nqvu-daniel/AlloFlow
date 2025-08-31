"""ProDy-based Normal Mode Analysis ensemble generation."""

import asyncio
import logging
from typing import Any, Dict, List, Optional

import numpy as np

from ..core.ensemble import Conformer, Ensemble
from ..core.exceptions import EnsembleGenerationError, ProteinValidationError
from ..core.protein import Protein
from .base_engine import BaseEnsembleEngine

try:
    import prody as pd
except ImportError:
    raise ImportError(
        "ProDy is required for NMA ensemble generation. "
        "Install with: pip install prody"
    )


class ProDyNMAEngine(BaseEnsembleEngine):
    """ProDy-based Normal Mode Analysis ensemble generation for Lite mode."""

    def __init__(
        self,
        n_modes: int = 20,
        cutoff: float = 15.0,
        gamma: float = 1.0,
        temperature: float = 300.0,
        remove_translation: bool = True,
        remove_rotation: bool = True,
        **kwargs: Any,
    ):
        """Initialize ProDy NMA engine.
        
        Args:
            n_modes: Number of normal modes to use
            cutoff: Interaction cutoff distance (Å)
            gamma: Spring constant (kcal/mol/Å²)
            temperature: Sampling temperature (K)
            remove_translation: Remove translational modes
            remove_rotation: Remove rotational modes
        """
        super().__init__("prody_nma", **kwargs)
        
        self.n_modes = n_modes
        self.cutoff = cutoff
        self.gamma = gamma
        self.temperature = temperature
        self.remove_translation = remove_translation
        self.remove_rotation = remove_rotation
        
        # Boltzmann constant in kcal/mol/K
        self.kb = 0.0019872041
        
        self.logger = logging.getLogger(__name__)

    async def generate_ensemble(
        self,
        protein: Protein,
        n_conformers: int,
        **kwargs: Any,
    ) -> Ensemble:
        """Generate NMA-based conformational ensemble."""
        
        # Validate input
        if not self.validate_input(protein):
            raise ProteinValidationError(
                f"Protein {protein.pdb_id} is invalid for ProDy NMA"
            )

        try:
            # Build ANM model
            self.logger.info(f"Building ANM model for {protein.pdb_id}")
            anm_model = await self._build_anm_model(protein)
            
            # Generate conformers
            self.logger.info(f"Generating {n_conformers} conformers")
            conformers = await self._generate_conformers(
                protein, anm_model, n_conformers
            )
            
            ensemble = Ensemble(
                protein_id=protein.pdb_id,
                conformers=conformers,
                method="prody_nma",
                temperature=self.temperature,
                parameters={
                    "n_modes": self.n_modes,
                    "cutoff": self.cutoff,
                    "gamma": self.gamma,
                    "temperature": self.temperature,
                    "n_conformers": n_conformers,
                },
                metadata={
                    "engine": "ProDyNMAEngine",
                    "prody_version": pd.__version__,
                },
            )
            
            self.logger.info(f"Generated ensemble with {len(conformers)} conformers")
            return ensemble
            
        except Exception as e:
            raise EnsembleGenerationError(
                f"Failed to generate NMA ensemble for {protein.pdb_id}: {e}"
            ) from e

    async def _build_anm_model(self, protein: Protein) -> pd.ANM:
        """Build Anisotropic Network Model."""
        
        # Run in executor to avoid blocking
        def _build():
            # Create AtomGroup from coordinates
            atoms = pd.AtomGroup()
            atoms.setCoords(protein.structure)
            atoms.setNames(['CA'] * len(protein.structure))
            atoms.setResnums(list(range(1, len(protein.structure) + 1)))
            atoms.setChids([protein.chain_id] * len(protein.structure))
            
            # Select CA atoms (assuming CA-only structure)
            ca_atoms = atoms.select('name CA')
            if ca_atoms is None or len(ca_atoms) == 0:
                raise ValueError("No CA atoms found in protein structure")
            
            # Build ANM
            anm = pd.ANM(f'{protein.pdb_id}_anm')
            anm.buildHessian(ca_atoms, cutoff=self.cutoff, gamma=self.gamma)
            
            # Calculate modes
            anm.calcModes(n_modes=self.n_modes)
            
            return anm
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _build)

    async def _generate_conformers(
        self, 
        protein: Protein, 
        anm_model: pd.ANM, 
        n_conformers: int
    ) -> List[Conformer]:
        """Generate conformers using normal mode thermal sampling."""
        
        def _generate():
            conformers = []
            reference_coords = protein.structure
            
            # Skip first 6 modes if removing translation/rotation
            start_mode = 6 if (self.remove_translation and self.remove_rotation) else 0
            end_mode = min(start_mode + self.n_modes, len(anm_model))
            
            for i in range(n_conformers):
                # Sample displacement amplitudes from Boltzmann distribution
                displacements = np.zeros_like(reference_coords)
                
                for mode_idx in range(start_mode, end_mode):
                    try:
                        mode = anm_model[mode_idx]
                        eigenval = mode.getEigval()
                        eigenvec = mode.getEigvec()
                        
                        # Skip zero eigenvalues
                        if eigenval <= 1e-8:
                            continue
                        
                        # Reshape eigenvector to match coordinate dimensions
                        eigenvec = eigenvec.reshape((-1, 3))
                        
                        # Thermal amplitude scaling
                        amplitude = np.sqrt(self.kb * self.temperature / eigenval)
                        
                        # Random coefficient from normal distribution
                        random_coeff = np.random.normal(0, amplitude)
                        
                        # Add contribution from this mode
                        displacements += random_coeff * eigenvec
                        
                    except Exception as e:
                        self.logger.warning(
                            f"Skipping mode {mode_idx} due to error: {e}"
                        )
                        continue
                
                # Apply displacements to reference structure
                new_coords = reference_coords + displacements
                
                # Calculate RMSD from reference
                rmsd = np.sqrt(np.mean(np.sum((new_coords - reference_coords)**2, axis=1)))
                
                conformer = Conformer(
                    id=f"{protein.pdb_id}_nma_{i:03d}",
                    coordinates=new_coords,
                    energy=None,  # Not available for NMA
                    rmsd_from_reference=rmsd,
                    metadata={
                        "method": "prody_nma",
                        "n_modes": self.n_modes,
                        "temperature": self.temperature,
                        "mode_range": f"{start_mode}-{end_mode}",
                    }
                )
                
                conformers.append(conformer)
            
            return conformers
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _generate)

    def validate_input(self, protein: Protein) -> bool:
        """Validate protein for NMA analysis."""
        
        # Check minimum size
        if protein.get_residue_count() < 10:
            self.logger.warning(f"Protein {protein.pdb_id} too small for NMA")
            return False
        
        # Check maximum size (memory considerations)
        if protein.get_residue_count() > 2000:
            self.logger.warning(f"Protein {protein.pdb_id} too large for NMA")
            return False
        
        # Check sequence-structure consistency
        if not protein.sequence_matches_structure():
            self.logger.warning(
                f"Sequence-structure mismatch for {protein.pdb_id}"
            )
            return False
        
        # Check for reasonable coordinates
        coords = protein.structure
        if np.any(np.isnan(coords)) or np.any(np.isinf(coords)):
            self.logger.warning(f"Invalid coordinates in {protein.pdb_id}")
            return False
        
        return True

    @property
    def supported_protein_sizes(self) -> tuple[int, int]:
        """Get supported protein size range."""
        return (10, 2000)

    @property 
    def expected_runtime_seconds(self) -> float:
        """Expected runtime for typical 300-residue protein."""
        # Rough estimate based on ProDy performance
        return 60.0  # 1 minute for 300 residues

    def calculate_perturbation_response_matrix(
        self, protein: Protein, anm_model: pd.ANM
    ) -> np.ndarray:
        """Calculate perturbation-response matrix for allosteric analysis.
        
        Returns:
            PRS matrix where element (i,j) represents response of residue j
            to perturbation at residue i.
        """
        try:
            # Use ProDy's PRS calculation
            prs_matrix = pd.calcPerturbResponse(anm_model)
            return prs_matrix
        except Exception as e:
            self.logger.error(f"Failed to calculate PRS matrix: {e}")
            # Return zero matrix as fallback
            n_residues = protein.get_residue_count()
            return np.zeros((n_residues, n_residues))

    def get_allosteric_coupling_scores(
        self, protein: Protein, active_site_residues: List[int]
    ) -> Dict[int, float]:
        """Calculate allosteric coupling scores to active site.
        
        Args:
            protein: Input protein structure
            active_site_residues: List of active site residue indices
            
        Returns:
            Dictionary mapping residue index to coupling score
        """
        try:
            # Build ANM model synchronously for this analysis
            atoms = pd.AtomGroup()
            atoms.setCoords(protein.structure)
            atoms.setNames(['CA'] * len(protein.structure))
            
            ca_atoms = atoms.select('name CA')
            anm = pd.ANM(f'{protein.pdb_id}_coupling')
            anm.buildHessian(ca_atoms, cutoff=self.cutoff, gamma=self.gamma)
            anm.calcModes(n_modes=self.n_modes)
            
            # Calculate PRS matrix
            prs_matrix = self.calculate_perturbation_response_matrix(protein, anm)
            
            # Calculate coupling to active site
            coupling_scores = {}
            for i in range(len(protein.sequence)):
                if i in active_site_residues:
                    coupling_scores[i] = 0.0  # Active site residues have zero self-coupling
                else:
                    # Average coupling to all active site residues
                    couplings = [prs_matrix[i, j] for j in active_site_residues if j < prs_matrix.shape[1]]
                    coupling_scores[i] = float(np.mean(couplings)) if couplings else 0.0
            
            return coupling_scores
            
        except Exception as e:
            self.logger.error(f"Failed to calculate coupling scores: {e}")
            return {i: 0.0 for i in range(len(protein.sequence))}