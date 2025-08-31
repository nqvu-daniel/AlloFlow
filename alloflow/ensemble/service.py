"""Ensemble generation service orchestration."""

import logging
from typing import Any, Dict, Optional

from ..core.base import AbstractEnsembleEngine
from ..core.ensemble import Ensemble
from ..core.exceptions import ConfigurationError, EnsembleGenerationError
from ..core.protein import Protein
from .prody_nma import ProDyNMAEngine


class EnsembleService:
    """Service for orchestrating ensemble generation with different engines."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self._engine: Optional[AbstractEnsembleEngine] = None

    async def generate_ensemble(
        self,
        protein: Protein,
        n_conformers: Optional[int] = None,
        engine_name: Optional[str] = None,
        **kwargs: Any,
    ) -> Ensemble:
        """Generate ensemble using specified or configured engine."""
        
        # Get engine
        engine = await self._get_engine(engine_name)
        
        # Use configured or provided conformer count
        conformer_count = n_conformers or self.config.get("n_conformers", 20)
        
        self.logger.info(
            f"Generating ensemble for {protein.pdb_id} "
            f"with {engine.name} engine ({conformer_count} conformers)"
        )
        
        try:
            ensemble = await engine.generate_ensemble(
                protein, conformer_count, **kwargs
            )
            
            # Add service metadata
            ensemble.metadata.update({
                "service": "EnsembleService",
                "config": self.config,
            })
            
            return ensemble
            
        except Exception as e:
            self.logger.error(f"Ensemble generation failed: {e}")
            raise EnsembleGenerationError(f"Ensemble generation failed: {e}") from e

    async def _get_engine(self, engine_name: Optional[str] = None) -> AbstractEnsembleEngine:
        """Get ensemble generation engine."""
        
        name = engine_name or self.config.get("ensemble_engine", "prody_nma")
        
        if self._engine is None or self._engine.name != name:
            self._engine = await self._create_engine(name)
        
        return self._engine

    async def _create_engine(self, engine_name: str) -> AbstractEnsembleEngine:
        """Create ensemble generation engine by name."""
        
        engine_params = self.config.get("ensemble_params", {})
        
        if engine_name == "prody_nma":
            return ProDyNMAEngine(**engine_params)
        elif engine_name == "p2dflow":
            # Import here to avoid dependencies in lite mode
            try:
                from .p2dflow import P2DFlowEngine
                return P2DFlowEngine(**engine_params)
            except ImportError:
                raise ConfigurationError(
                    "P2DFlow engine requires full mode dependencies"
                )
        elif engine_name == "alphaflow":
            try:
                from .alphaflow import AlphaFlowEngine
                return AlphaFlowEngine(**engine_params)
            except ImportError:
                raise ConfigurationError(
                    "AlphaFlow engine requires full mode dependencies"
                )
        else:
            raise ConfigurationError(f"Unknown ensemble engine: {engine_name}")

    def get_supported_engines(self) -> Dict[str, str]:
        """Get supported ensemble engines and their descriptions."""
        return {
            "prody_nma": "ProDy Normal Mode Analysis (Lite mode)",
            "p2dflow": "P2DFlow SE(3)-equivariant flow matching (Full mode)",
            "alphaflow": "AlphaFlow ensemble generation (Full mode)",
        }

    def validate_engine_config(self, engine_name: str) -> bool:
        """Validate configuration for specific engine."""
        
        engine_params = self.config.get("ensemble_params", {})
        
        if engine_name == "prody_nma":
            required_params = ["n_modes", "cutoff", "gamma", "temperature"]
            return all(param in engine_params for param in required_params)
        elif engine_name in ["p2dflow", "alphaflow"]:
            required_params = ["model_path", "batch_size"]
            return all(param in engine_params for param in required_params)
        
        return False