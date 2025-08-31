"""Abstract base classes defining AlloFlow's core interfaces."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from .ensemble import Ensemble
from .features import FeatureMatrix
from .predictions import PredictionResult
from .protein import Protein


class AbstractEnsembleEngine(ABC):
    """Abstract base class for ensemble generation engines."""

    @abstractmethod
    async def generate_ensemble(
        self,
        protein: Protein,
        n_conformers: int,
        **kwargs: Any,
    ) -> Ensemble:
        """Generate conformational ensemble for protein.
        
        Args:
            protein: Input protein structure
            n_conformers: Number of conformers to generate
            **kwargs: Engine-specific parameters
            
        Returns:
            Generated conformational ensemble
            
        Raises:
            ValueError: If protein is invalid for this engine
            RuntimeError: If ensemble generation fails
        """
        pass

    @abstractmethod
    def validate_input(self, protein: Protein) -> bool:
        """Validate protein structure for this engine.
        
        Args:
            protein: Protein to validate
            
        Returns:
            True if protein is valid for this engine
        """
        pass

    @property
    @abstractmethod
    def supported_protein_sizes(self) -> tuple[int, int]:
        """Get supported protein size range (min_residues, max_residues)."""
        pass

    @property
    @abstractmethod
    def expected_runtime_seconds(self) -> float:
        """Expected runtime in seconds for typical protein (300 residues)."""
        pass


class AbstractFeatureExtractor(ABC):
    """Abstract base class for feature extraction from ensembles."""

    @abstractmethod
    async def extract_features(
        self,
        ensemble: Ensemble,
        **kwargs: Any,
    ) -> FeatureMatrix:
        """Extract features from conformational ensemble.
        
        Args:
            ensemble: Input conformational ensemble
            **kwargs: Extractor-specific parameters
            
        Returns:
            Extracted feature matrix
            
        Raises:
            ValueError: If ensemble is invalid
            RuntimeError: If feature extraction fails
        """
        pass

    @property
    @abstractmethod
    def feature_dimension(self) -> int:
        """Number of features produced by this extractor."""
        pass

    @abstractmethod
    def get_feature_names(self) -> List[str]:
        """Get human-readable names for each feature."""
        pass

    @property
    @abstractmethod
    def requires_pockets(self) -> bool:
        """Whether this extractor requires pre-computed pockets."""
        pass


class AbstractPredictor(ABC):
    """Abstract base class for allosteric site prediction models."""

    @abstractmethod
    async def predict(self, features: FeatureMatrix) -> PredictionResult:
        """Generate predictions from features.
        
        Args:
            features: Input feature matrix
            
        Returns:
            Prediction results with confidence estimates
            
        Raises:
            ValueError: If features are invalid
            RuntimeError: If prediction fails
        """
        pass

    @abstractmethod
    def is_calibrated(self) -> bool:
        """Whether predictor outputs calibrated probabilities."""
        pass

    @property
    @abstractmethod
    def expected_features(self) -> int:
        """Expected number of input features."""
        pass

    @abstractmethod
    def get_uncertainty_estimate(self, features: FeatureMatrix) -> Dict[str, float]:
        """Get uncertainty estimates for predictions.
        
        Args:
            features: Input feature matrix
            
        Returns:
            Dictionary of uncertainty metrics
        """
        pass


class AbstractPipeline(ABC):
    """Abstract base class for end-to-end prediction pipelines."""

    @abstractmethod
    async def predict(
        self,
        protein: Protein,
        n_conformers: Optional[int] = None,
        **kwargs: Any,
    ) -> PredictionResult:
        """Execute complete prediction pipeline.
        
        Args:
            protein: Input protein structure
            n_conformers: Number of conformers to generate (optional)
            **kwargs: Pipeline-specific parameters
            
        Returns:
            Complete prediction result
        """
        pass

    @property
    @abstractmethod
    def mode(self) -> str:
        """Pipeline mode ('lite' or 'full')."""
        pass

    @property
    @abstractmethod
    def max_runtime_seconds(self) -> int:
        """Maximum allowed runtime in seconds."""
        pass