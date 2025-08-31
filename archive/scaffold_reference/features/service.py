"""Feature extraction service orchestration."""

import asyncio
import logging
from typing import Any, Dict, List, Optional

import numpy as np

from ..core.base import AbstractFeatureExtractor
from ..core.ensemble import Ensemble
from ..core.exceptions import ConfigurationError, FeatureExtractionError
from ..core.features import FeatureMatrix
from .fpocket import FPocketExtractor
from .persistence import PersistenceExtractor
from .protbert import ProtBERTExtractor


class FeatureExtractionService:
    """Service for orchestrating multi-modal feature extraction."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self._extractors: List[AbstractFeatureExtractor] = []
        self._initialized = False

    async def extract_features(
        self,
        ensemble: Ensemble,
        extractor_names: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> FeatureMatrix:
        """Extract features using configured or specified extractors."""
        
        # Initialize extractors if needed
        if not self._initialized:
            await self._initialize_extractors(extractor_names)
        
        self.logger.info(
            f"Extracting features for {ensemble.protein_id} "
            f"using {len(self._extractors)} extractors"
        )
        
        try:
            # Extract features from all extractors in parallel
            feature_results = await self._extract_all_features(ensemble)
            
            # Combine feature matrices
            combined_matrix = await self._combine_features(feature_results)
            
            return combined_matrix
            
        except Exception as e:
            self.logger.error(f"Feature extraction failed: {e}")
            raise FeatureExtractionError(f"Feature extraction failed: {e}") from e

    async def _initialize_extractors(self, extractor_names: Optional[List[str]] = None) -> None:
        """Initialize feature extractors."""
        
        names = extractor_names or self.config.get("feature_extractors", ["fpocket"])
        feature_params = self.config.get("feature_params", {})
        
        self.logger.info(f"Initializing extractors: {names}")
        
        self._extractors = []
        
        for name in names:
            params = feature_params.get(name, {})
            extractor = await self._create_extractor(name, params)
            self._extractors.append(extractor)
        
        self._initialized = True
        
        self.logger.info(f"Initialized {len(self._extractors)} extractors")

    async def _create_extractor(self, name: str, params: Dict[str, Any]) -> AbstractFeatureExtractor:
        """Create feature extractor by name."""
        
        if name == "fpocket":
            return FPocketExtractor(**params)
        elif name == "protbert":
            return ProtBERTExtractor(**params)
        elif name == "persistence":
            return PersistenceExtractor(**params)
        else:
            raise ConfigurationError(f"Unknown feature extractor: {name}")

    async def _extract_all_features(self, ensemble: Ensemble) -> List[FeatureMatrix]:
        """Extract features using all extractors in parallel."""
        
        # Run extractors concurrently with semaphore to limit resource usage
        semaphore = asyncio.Semaphore(2)  # Limit concurrent extractors
        
        async def extract_with_semaphore(extractor):
            async with semaphore:
                try:
                    return await extractor.extract_features(ensemble)
                except Exception as e:
                    self.logger.error(f"Extractor {extractor.name} failed: {e}")
                    raise
        
        tasks = [extract_with_semaphore(extractor) for extractor in self._extractors]
        results = await asyncio.gather(*tasks)
        
        return results

    async def _combine_features(self, feature_results: List[FeatureMatrix]) -> FeatureMatrix:
        """Combine multiple feature matrices into one."""
        
        if not feature_results:
            raise FeatureExtractionError("No feature results to combine")
        
        # Get ensemble ID and determine number of pockets
        ensemble_id = feature_results[0].ensemble_id
        n_pockets = feature_results[0].get_n_samples()
        
        # Verify all results have same number of samples
        for i, result in enumerate(feature_results):
            if result.get_n_samples() != n_pockets:
                raise FeatureExtractionError(
                    f"Feature matrix {i} has {result.get_n_samples()} samples, "
                    f"expected {n_pockets}"
                )
        
        # Combine feature matrices horizontally
        feature_blocks = [result.matrix for result in feature_results]
        combined_matrix = np.hstack(feature_blocks)
        
        # Combine feature names
        combined_names = []
        for result in feature_results:
            combined_names.extend(result.feature_names)
        
        # Create combined extractor info with proper indexing
        combined_extractor_info = []
        current_idx = 0
        
        for result in feature_results:
            for info in result.extractor_info:
                new_info = info.copy()
                new_info["start_idx"] = current_idx
                new_info["end_idx"] = current_idx + new_info["dimension"]
                combined_extractor_info.append(new_info)
                current_idx += new_info["dimension"]
        
        # Combine metadata
        combined_metadata = {
            "service": "FeatureExtractionService",
            "n_extractors": len(feature_results),
            "extractors": [result.metadata.get("extractor", "unknown") for result in feature_results],
        }
        
        return FeatureMatrix(
            matrix=combined_matrix,
            feature_names=combined_names,
            extractor_info=combined_extractor_info,
            ensemble_id=ensemble_id,
            n_pockets=n_pockets,
            metadata=combined_metadata,
        )

    def get_total_feature_dimension(self) -> int:
        """Get total number of features from all extractors."""
        if not self._initialized:
            return 0
        return sum(extractor.feature_dimension for extractor in self._extractors)

    def get_extractor_info(self) -> List[Dict[str, Any]]:
        """Get information about configured extractors."""
        if not self._initialized:
            return []
        
        return [
            {
                "name": extractor.name,
                "class": extractor.__class__.__name__,
                "dimension": extractor.feature_dimension,
                "requires_pockets": extractor.requires_pockets,
                "config": extractor.get_config() if hasattr(extractor, "get_config") else {},
            }
            for extractor in self._extractors
        ]

    async def cleanup(self) -> None:
        """Clean up extractor resources."""
        for extractor in self._extractors:
            if hasattr(extractor, "cleanup"):
                try:
                    await extractor.cleanup()
                except Exception as e:
                    self.logger.warning(f"Failed to cleanup {extractor.name}: {e}")
        
        self._extractors.clear()
        self._initialized = False
        
        self.logger.info("Feature extraction service cleaned up")

    def validate_config(self) -> bool:
        """Validate feature extraction configuration."""
        
        extractors = self.config.get("feature_extractors", [])
        if not extractors:
            self.logger.error("No feature extractors configured")
            return False
        
        # Check for unknown extractors
        known_extractors = {"fpocket", "protbert", "persistence", "mdpocket", "conservation", "dynamics"}
        unknown = set(extractors) - known_extractors
        if unknown:
            self.logger.error(f"Unknown feature extractors: {unknown}")
            return False
        
        # Validate individual extractor configurations
        feature_params = self.config.get("feature_params", {})
        
        for extractor_name in extractors:
            params = feature_params.get(extractor_name, {})
            
            if not self._validate_extractor_params(extractor_name, params):
                return False
        
        return True

    def _validate_extractor_params(self, extractor_name: str, params: Dict[str, Any]) -> bool:
        """Validate parameters for specific extractor."""
        
        if extractor_name == "protbert":
            model_path = params.get("model_path")
            if not model_path:
                self.logger.error("ProtBERT extractor requires model_path")
                return False
        
        elif extractor_name == "fpocket":
            min_radius = params.get("min_radius", 3.0)
            max_radius = params.get("max_radius", 6.0)
            if min_radius >= max_radius:
                self.logger.error("FPocket min_radius must be < max_radius")
                return False
        
        return True