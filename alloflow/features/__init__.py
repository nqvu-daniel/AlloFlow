"""Feature extraction components for AlloFlow."""

from .base_extractor import BaseFeatureExtractor
from .fpocket import FPocketExtractor
from .protbert import ProtBERTExtractor
from .service import FeatureExtractionService

__all__ = [
    "BaseFeatureExtractor",
    "FPocketExtractor",
    "ProtBERTExtractor",
    "FeatureExtractionService",
]