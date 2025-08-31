"""Lite pipeline implementation for fast CPU-based allosteric site prediction."""

import asyncio
import logging
from typing import Any, Dict, List, Optional

from ..core.ensemble import Ensemble
from ..core.exceptions import PipelineError, TimeoutError as AlloFlowTimeoutError
from ..core.features import FeatureMatrix
from ..core.predictions import PredictionResult
from ..core.protein import Protein
from ..ensemble.service import EnsembleService
from ..features.service import FeatureExtractionService
from ..predictors.alloflow import AlloFlowPredictor
from .base_pipeline import BasePipeline


class LitePipeline(BasePipeline):
    """Fast CPU-based pipeline for screening applications."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize Lite pipeline.
        
        Args:
            config: Pipeline configuration dictionary
        """
        max_runtime = config.get("max_runtime", 300)  # 5 minutes default
        super().__init__("lite", max_runtime)
        
        self.config = config
        
        # Initialize services
        self.ensemble_service = EnsembleService(config)
        self.feature_service = FeatureExtractionService(config)
        
        # Initialize predictor
        prediction_config = config.get("prediction_params", {})
        self.predictor = AlloFlowPredictor(**prediction_config)

    async def predict(
        self,
        protein: Protein,
        n_conformers: Optional[int] = None,
        **kwargs: Any,
    ) -> PredictionResult:
        """Execute complete Lite pipeline."""
        
        self._start_timer()
        
        self.logger.info(
            f"Starting Lite pipeline for {protein.pdb_id} "
            f"(timeout: {self.max_runtime}s)"
        )
        
        try:
            # Step 1: Generate ensemble
            self.logger.info("Step 1: Generating conformational ensemble")
            ensemble = await self._generate_ensemble(protein, n_conformers, **kwargs)
            self._check_timeout()
            
            # Step 2: Extract features
            self.logger.info("Step 2: Extracting multi-modal features")
            features = await self._extract_features(ensemble, **kwargs)
            self._check_timeout()
            
            # Step 3: Make predictions
            self.logger.info("Step 3: Making allosteric site predictions")
            predictions = await self._make_predictions(features, **kwargs)
            self._check_timeout()
            
            # Add pipeline metadata
            elapsed_time = self._get_elapsed_time()
            predictions.runtime_seconds = elapsed_time
            predictions.metadata.update({
                "pipeline": "lite",
                "config": self.config,
                "runtime_seconds": elapsed_time,
                "ensemble_info": {
                    "method": ensemble.method,
                    "n_conformers": len(ensemble.conformers),
                    "parameters": ensemble.parameters,
                },
                "feature_info": {
                    "n_features": features.get_n_features(),
                    "extractors": [info["name"] for info in features.extractor_info],
                },
            })
            
            self.logger.info(
                f"Lite pipeline completed for {protein.pdb_id} in {elapsed_time:.1f}s "
                f"({len(predictions.site_predictions)} sites predicted)"
            )
            
            return predictions
            
        except asyncio.TimeoutError:
            elapsed = self._get_elapsed_time()
            raise AlloFlowTimeoutError(
                f"Lite pipeline timeout after {elapsed:.1f}s "
                f"(limit: {self.max_runtime}s)",
                details={"protein_id": protein.pdb_id, "elapsed_time": elapsed}
            )
        except Exception as e:
            elapsed = self._get_elapsed_time()
            self.logger.error(f"Lite pipeline failed after {elapsed:.1f}s: {e}")
            raise PipelineError(
                f"Lite pipeline failed: {e}",
                details={"protein_id": protein.pdb_id, "elapsed_time": elapsed}
            ) from e

    async def _generate_ensemble(
        self, 
        protein: Protein, 
        n_conformers: Optional[int],
        **kwargs: Any
    ) -> Ensemble:
        """Generate conformational ensemble."""
        
        # Use configured conformer count if not specified
        conformer_count = n_conformers or self.config.get("n_conformers", 20)
        
        # Add protein sequence to metadata for feature extraction
        ensemble = await asyncio.wait_for(
            self.ensemble_service.generate_ensemble(
                protein, 
                n_conformers=conformer_count,
                **kwargs
            ),
            timeout=self.max_runtime * 0.4  # 40% of total time
        )
        
        # Add sequence to ensemble metadata for downstream processing
        ensemble.metadata["sequence"] = protein.sequence
        
        return ensemble

    async def _extract_features(
        self, ensemble: Ensemble, **kwargs: Any
    ) -> FeatureMatrix:
        """Extract multi-modal features."""
        
        features = await asyncio.wait_for(
            self.feature_service.extract_features(ensemble, **kwargs),
            timeout=self.max_runtime * 0.4  # 40% of total time
        )
        
        return features

    async def _make_predictions(
        self, features: FeatureMatrix, **kwargs: Any
    ) -> PredictionResult:
        """Make allosteric site predictions."""
        
        predictions = await asyncio.wait_for(
            self.predictor.predict(features),
            timeout=self.max_runtime * 0.2  # 20% of total time
        )
        
        return predictions

    @property
    def mode(self) -> str:
        """Pipeline mode identifier."""
        return "lite"

    async def validate_configuration(self) -> bool:
        """Validate pipeline configuration."""
        
        self.logger.info("Validating Lite pipeline configuration")
        
        # Check ensemble configuration
        ensemble_engine = self.config.get("ensemble_engine", "prody_nma")
        if ensemble_engine != "prody_nma":
            self.logger.error(f"Lite mode only supports prody_nma, got {ensemble_engine}")
            return False
        
        # Check feature extractors
        if not self.feature_service.validate_config():
            return False
        
        # Check conformer count
        n_conformers = self.config.get("n_conformers", 20)
        if not (1 <= n_conformers <= 100):
            self.logger.error(f"Invalid conformer count for Lite mode: {n_conformers}")
            return False
        
        # Check runtime limit
        if self.max_runtime > 600:  # 10 minutes max for Lite
            self.logger.warning(f"Runtime limit {self.max_runtime}s is high for Lite mode")
        
        self.logger.info("Lite pipeline configuration is valid")
        return True

    async def get_performance_estimate(self, protein: Protein) -> Dict[str, float]:
        """Estimate performance metrics for given protein."""
        
        n_residues = protein.get_residue_count()
        n_conformers = self.config.get("n_conformers", 20)
        
        # Rough time estimates based on protein size
        ensemble_time = min(30.0, n_residues * 0.1)  # Max 30s for ensemble
        feature_time = min(60.0, n_conformers * 2.0)  # Max 60s for features
        prediction_time = 5.0  # Usually very fast
        
        total_time = ensemble_time + feature_time + prediction_time
        
        return {
            "estimated_runtime_seconds": total_time,
            "ensemble_time": ensemble_time,
            "feature_time": feature_time,
            "prediction_time": prediction_time,
            "probability_success": 0.95 if total_time < self.max_runtime else 0.7,
        }

    async def cleanup(self) -> None:
        """Clean up pipeline resources."""
        
        try:
            await self.feature_service.cleanup()
        except Exception as e:
            self.logger.warning(f"Failed to cleanup feature service: {e}")
        
        self.logger.info("Lite pipeline cleaned up")

    def get_supported_protein_sizes(self) -> tuple[int, int]:
        """Get supported protein size range."""
        # Based on ProDy NMA limitations and performance considerations
        return (10, 1000)

    def estimate_memory_usage(self, protein: Protein) -> Dict[str, float]:
        """Estimate memory usage for given protein."""
        
        n_residues = protein.get_residue_count()
        n_conformers = self.config.get("n_conformers", 20)
        
        # Memory estimates in MB
        ensemble_memory = n_residues * n_conformers * 0.001  # Coordinates
        feature_memory = n_conformers * 0.1  # Feature matrices
        model_memory = 50.0  # XGBoost model and features
        
        return {
            "total_mb": ensemble_memory + feature_memory + model_memory,
            "ensemble_mb": ensemble_memory,
            "features_mb": feature_memory,
            "model_mb": model_memory,
        }