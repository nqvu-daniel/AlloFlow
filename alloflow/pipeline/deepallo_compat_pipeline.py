"""DeepAllo compatibility pipeline for direct comparison."""

import asyncio
import logging
from typing import Any, Dict, List, Optional

from ..core.ensemble import Conformer, Ensemble
from ..core.exceptions import PipelineError, TimeoutError as AlloFlowTimeoutError
from ..core.features import FeatureMatrix
from ..core.predictions import PredictionResult
from ..core.protein import Protein
from ..features.service import FeatureExtractionService
from ..predictors.alloflow import AlloFlowPredictor
from .base_pipeline import BasePipeline


class DeepAlloCompatPipeline(BasePipeline):
    """Pipeline that mimics DeepAllo's exact approach for comparison."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize DeepAllo compatibility pipeline.
        
        Args:
            config: Pipeline configuration dictionary
        """
        max_runtime = config.get("max_runtime", 120)  # 2 minutes like DeepAllo
        super().__init__("deepallo_compat", max_runtime)
        
        self.config = config
        
        # Initialize services (no ensemble service - single structure only)
        self.feature_service = FeatureExtractionService(config)
        
        # Initialize predictor with DeepAllo-compatible settings
        prediction_config = config.get("prediction_params", {})
        self.predictor = AlloFlowPredictor(**prediction_config)
        
        # DeepAllo compatibility flags
        self.compat_config = config.get("deepallo_compat", {})
        self.exact_replication = self.compat_config.get("exact_feature_replication", True)
        self.validation_mode = self.compat_config.get("validation_mode", False)

    async def predict(
        self,
        protein: Protein,
        n_conformers: Optional[int] = None,
        **kwargs: Any,
    ) -> PredictionResult:
        """Execute DeepAllo-compatible pipeline (no ensemble generation)."""
        
        self._start_timer()
        
        self.logger.info(
            f"Starting DeepAllo compatibility pipeline for {protein.pdb_id} "
            f"(timeout: {self.max_runtime}s)"
        )
        
        try:
            # Step 1: Create single-structure "ensemble" (no actual ensemble generation)
            self.logger.info("Step 1: Creating single-structure representation")
            ensemble = await self._create_single_structure_ensemble(protein, **kwargs)
            self._check_timeout()
            
            # Step 2: Extract features (FPocket + ProtBERT only)
            self.logger.info("Step 2: Extracting DeepAllo-compatible features")
            features = await self._extract_deepallo_features(ensemble, **kwargs)
            self._check_timeout()
            
            # Step 3: Make predictions using DeepAllo-compatible model
            self.logger.info("Step 3: Making DeepAllo-style predictions")
            predictions = await self._make_deepallo_predictions(features, **kwargs)
            self._check_timeout()
            
            # Format output like DeepAllo (top 3 pockets)
            predictions = await self._format_deepallo_output(predictions)
            
            # Add pipeline metadata
            elapsed_time = self._get_elapsed_time()
            predictions.runtime_seconds = elapsed_time
            predictions.metadata.update({
                "pipeline": "deepallo_compat",
                "config": self.config,
                "runtime_seconds": elapsed_time,
                "ensemble_info": {
                    "method": "single_structure",
                    "n_conformers": 1,
                    "parameters": {},
                },
                "feature_info": {
                    "n_features": features.get_n_features(),
                    "extractors": [info["name"] for info in features.extractor_info],
                },
                "compatibility": {
                    "mode": "deepallo_exact",
                    "validation_mode": self.validation_mode,
                },
            })
            
            self.logger.info(
                f"DeepAllo compatibility pipeline completed for {protein.pdb_id} in {elapsed_time:.1f}s "
                f"({len(predictions.site_predictions)} sites predicted)"
            )
            
            return predictions
            
        except asyncio.TimeoutError:
            elapsed = self._get_elapsed_time()
            raise AlloFlowTimeoutError(
                f"DeepAllo compatibility pipeline timeout after {elapsed:.1f}s "
                f"(limit: {self.max_runtime}s)",
                elapsed_time=elapsed,
            )
        except Exception as e:
            elapsed = self._get_elapsed_time()
            self.logger.error(
                f"DeepAllo compatibility pipeline failed for {protein.pdb_id} "
                f"after {elapsed:.1f}s: {e}"
            )
            raise PipelineError(
                f"DeepAllo compatibility pipeline failed: {e}",
                elapsed_time=elapsed,
            ) from e

    async def _create_single_structure_ensemble(
        self, protein: Protein, **kwargs: Any
    ) -> Ensemble:
        """Create a single-conformer 'ensemble' from the input protein."""
        
        # Create a single conformer from the protein structure
        conformer = Conformer(
            id="original",
            coordinates=protein.structure,
            energy=0.0,  # No energy calculation needed
            metadata={
                "method": "original_structure",
                "source": "input_pdb",
            }
        )
        
        # Create ensemble with single conformer
        ensemble = Ensemble(
            protein_id=protein.pdb_id,
            conformers=[conformer],
            method="single_structure",
            parameters={
                "compatibility_mode": "deepallo",
                "n_conformers": 1,
            },
            metadata={
                "sequence": protein.sequence,
                "original_pdb_id": protein.pdb_id,
                "compatibility_mode": "deepallo",
            }
        )
        
        return ensemble

    async def _extract_deepallo_features(
        self, ensemble: Ensemble, **kwargs: Any
    ) -> FeatureMatrix:
        """Extract features using only FPocket and ProtBERT (DeepAllo style)."""
        
        # Force feature extractors to only include FPocket and ProtBERT
        deepallo_extractors = ["fpocket", "protbert"]
        
        features = await self.feature_service.extract_features(
            ensemble,
            extractor_names=deepallo_extractors,
            **kwargs
        )
        
        if self.exact_replication:
            # Apply any DeepAllo-specific feature transformations here
            features = await self._apply_deepallo_feature_transformations(features)
        
        return features

    async def _apply_deepallo_feature_transformations(
        self, features: FeatureMatrix
    ) -> FeatureMatrix:
        """Apply DeepAllo-specific feature transformations for exact replication."""
        
        # DeepAllo-specific preprocessing could go here
        # For now, return features as-is
        self.logger.debug("Applying DeepAllo feature transformations")
        
        # Could add normalization, scaling, or other transformations
        # that match DeepAllo's exact preprocessing
        
        return features

    async def _make_deepallo_predictions(
        self, features: FeatureMatrix, **kwargs: Any
    ) -> PredictionResult:
        """Make predictions using DeepAllo-compatible model."""
        
        # Use the AlloFlow predictor but with DeepAllo-compatible settings
        predictions = await self.predictor.predict(features)
        
        return predictions

    async def _format_deepallo_output(
        self, predictions: PredictionResult
    ) -> PredictionResult:
        """Format output to match DeepAllo's style (top 3 pockets)."""
        
        # Get top 3 predictions like DeepAllo
        top_k = self.config.get("output_format", {}).get("top_k_pockets", 3)
        top_sites = predictions.get_top_sites(top_k)
        
        # Update predictions to only include top sites
        predictions.site_predictions = top_sites
        
        # Add DeepAllo-style metadata
        predictions.metadata.update({
            "output_format": "deepallo_compatible",
            "top_k_reported": len(top_sites),
            "deepallo_style": True,
        })
        
        return predictions

    async def cleanup(self) -> None:
        """Clean up pipeline resources."""
        await super().cleanup()
        if hasattr(self.feature_service, 'cleanup'):
            await self.feature_service.cleanup()
        if hasattr(self.predictor, 'cleanup'):
            await self.predictor.cleanup()