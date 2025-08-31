"""Core data structures and abstractions for AlloFlow."""

from .base import (
    AbstractEnsembleEngine,
    AbstractFeatureExtractor,
    AbstractPredictor,
)
from .ensemble import Conformer, Ensemble
from .features import FeatureMatrix
from .predictions import AllostericSite, PredictionResult
from .protein import Protein

__all__ = [
    "AbstractEnsembleEngine",
    "AbstractFeatureExtractor", 
    "AbstractPredictor",
    "Conformer",
    "Ensemble",
    "FeatureMatrix",
    "AllostericSite",
    "PredictionResult",
    "Protein",
]