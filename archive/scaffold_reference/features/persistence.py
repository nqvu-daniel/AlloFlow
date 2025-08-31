"""Persistent homology feature extraction for pocket analysis."""

import asyncio
import logging
from typing import Any, Dict, List

import numpy as np

from ..core.ensemble import Ensemble
from ..core.exceptions import FeatureExtractionError
from ..core.features import FeatureMatrix
from .base_extractor import BaseFeatureExtractor

try:
    import ripser
    import persim
except ImportError:
    raise ImportError(
        "Ripser and persim are required for persistent homology features. "
        "Install with: pip install ripser persim"
    )


class PersistenceExtractor(BaseFeatureExtractor):
    """Extract persistent homology features from pocket structures."""

    def __init__(
        self,
        grid_resolution: float = 1.0,
        persistence_threshold: float = 0.5,
        max_dimension: int = 2,
        alpha_shape_radius: float = 5.0,
        **kwargs: Any,
    ):
        """Initialize persistence extractor.
        
        Args:
            grid_resolution: Grid resolution for alpha complex (Å)
            persistence_threshold: Minimum persistence for features
            max_dimension: Maximum homological dimension to compute
            alpha_shape_radius: Alpha shape parameter (Å)
        """
        super().__init__("persistence", **kwargs)
        
        self.grid_resolution = grid_resolution
        self.persistence_threshold = persistence_threshold
        self.max_dimension = max_dimension
        self.alpha_shape_radius = alpha_shape_radius

    async def extract_features(
        self, ensemble: Ensemble, **kwargs: Any
    ) -> FeatureMatrix:
        """Extract persistent homology features from ensemble."""
        
        self.logger.info(f"Extracting persistence features from {len(ensemble.conformers)} conformers")
        
        try:
            # Get pocket information from ensemble metadata
            pocket_residues = ensemble.metadata.get("pocket_residues", [])
            
            if not pocket_residues:
                # Create features for whole protein if no pockets defined
                features = await self._extract_global_persistence_features(ensemble)
            else:
                # Extract features for each pocket
                features = await self._extract_pocket_persistence_features(
                    ensemble, pocket_residues
                )
            
            return FeatureMatrix(
                matrix=features,
                feature_names=self.get_feature_names(),
                extractor_info=[{
                    "name": self.name,
                    "dimension": self.feature_dimension,
                    "start_idx": 0,
                    "end_idx": self.feature_dimension,
                }],
                ensemble_id=ensemble.protein_id,
                n_pockets=features.shape[0],
                metadata={
                    "extractor": "PersistenceExtractor",
                    "max_dimension": self.max_dimension,
                    "persistence_threshold": self.persistence_threshold,
                },
            )
            
        except Exception as e:
            raise FeatureExtractionError(f"Persistence feature extraction failed: {e}") from e

    async def _extract_global_persistence_features(self, ensemble: Ensemble) -> np.ndarray:
        """Extract persistence features for entire protein."""
        
        # Use representative conformer (first one)
        conformer = ensemble.conformers[0]
        coordinates = conformer.coordinates
        
        # Compute persistence diagram
        persistence_diagram = await self._compute_persistence_diagram(coordinates)
        
        # Extract features from diagram
        features = self._extract_features_from_diagram(persistence_diagram)
        
        # Return as single row matrix
        return features.reshape(1, -1)

    async def _extract_pocket_persistence_features(
        self, ensemble: Ensemble, pocket_residues: List[Dict[str, Any]]
    ) -> np.ndarray:
        """Extract persistence features for each pocket."""
        
        features_list = []
        
        for pocket_info in pocket_residues:
            residue_ids = pocket_info.get("residue_ids", [])
            
            if not residue_ids:
                # Use global features for empty pockets
                features = await self._extract_global_persistence_features(ensemble)
                features_list.append(features.flatten())
            else:
                # Extract coordinates for pocket residues
                pocket_features = await self._extract_pocket_features(
                    ensemble, residue_ids
                )
                features_list.append(pocket_features)
        
        return np.array(features_list)

    async def _extract_pocket_features(
        self, ensemble: Ensemble, residue_ids: List[int]
    ) -> np.ndarray:
        """Extract persistence features for specific pocket residues."""
        
        # Collect coordinates from all conformers for these residues
        pocket_coords = []
        
        for conformer in ensemble.conformers:
            valid_ids = [i for i in residue_ids if 0 <= i < len(conformer.coordinates)]
            if valid_ids:
                coords = conformer.coordinates[valid_ids]
                pocket_coords.extend(coords)
        
        if not pocket_coords:
            # Return zero features if no valid coordinates
            return np.zeros(self.feature_dimension)
        
        pocket_coords = np.array(pocket_coords)
        
        # Compute persistence diagram
        persistence_diagram = await self._compute_persistence_diagram(pocket_coords)
        
        # Extract features
        return self._extract_features_from_diagram(persistence_diagram)

    async def _compute_persistence_diagram(self, coordinates: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute persistence diagram from coordinates."""
        
        def _compute():
            # Subsample coordinates if too many points (for performance)
            if len(coordinates) > 1000:
                indices = np.random.choice(len(coordinates), 1000, replace=False)
                coords = coordinates[indices]
            else:
                coords = coordinates
            
            # Add small amount of noise to avoid degeneracies
            coords = coords + np.random.normal(0, 0.01, coords.shape)
            
            # Compute Rips persistence
            diagrams = ripser.ripser(
                coords,
                maxdim=self.max_dimension,
                thresh=self.alpha_shape_radius * 2,  # Distance threshold
            )
            
            return diagrams
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _compute)

    def _extract_features_from_diagram(self, persistence_diagram: Dict[str, np.ndarray]) -> np.ndarray:
        """Extract numerical features from persistence diagram."""
        
        features = []
        
        diagrams = persistence_diagram["dgms"]
        
        # Process each dimension
        for dim in range(min(len(diagrams), self.max_dimension + 1)):
            diagram = diagrams[dim]
            
            if len(diagram) == 0:
                # No features in this dimension
                features.extend([0.0, 0.0])  # birth_stats, death_stats
                continue
            
            # Filter by persistence threshold
            births = diagram[:, 0]
            deaths = diagram[:, 1]
            persistences = deaths - births
            
            significant_features = persistences >= self.persistence_threshold
            
            if not np.any(significant_features):
                features.extend([0.0, 0.0])
                continue
            
            sig_births = births[significant_features]
            sig_deaths = deaths[significant_features]
            sig_persistences = persistences[significant_features]
            
            # Statistical features
            features.extend([
                np.mean(sig_persistences),  # Mean persistence
                np.max(sig_persistences),   # Max persistence
            ])
        
        # Pad with zeros if we have fewer features than expected
        while len(features) < self.feature_dimension:
            features.append(0.0)
        
        # Truncate if we have more features than expected
        features = features[:self.feature_dimension]
        
        return np.array(features)

    @property
    def feature_dimension(self) -> int:
        """Persistence features: 2 statistics × (max_dimension + 1) dimensions."""
        return 2 * (self.max_dimension + 1)

    @property
    def requires_pockets(self) -> bool:
        """Persistence can work with or without pocket definitions."""
        return False

    def get_feature_names(self) -> List[str]:
        """Get descriptive names for persistence features."""
        names = []
        
        for dim in range(self.max_dimension + 1):
            names.extend([
                f"persistence_dim{dim}_mean",
                f"persistence_dim{dim}_max",
            ])
        
        return names