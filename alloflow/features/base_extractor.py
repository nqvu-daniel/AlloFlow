"""Base feature extractor implementation."""

import logging
from abc import ABC
from typing import Any, Dict, List

from ..core.base import AbstractFeatureExtractor


class BaseFeatureExtractor(AbstractFeatureExtractor, ABC):
    """Base implementation of feature extractor with common functionality."""

    def __init__(self, name: str, **kwargs: Any):
        self.name = name
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self._configure(**kwargs)

    def _configure(self, **kwargs: Any) -> None:
        """Configure extractor with parameters."""
        self.config = kwargs

    def get_config(self) -> Dict[str, Any]:
        """Get extractor configuration."""
        return {
            "name": self.name,
            "class": self.__class__.__name__,
            "dimension": self.feature_dimension,
            **self.config,
        }

    def get_feature_names(self) -> List[str]:
        """Get default feature names if not overridden."""
        return [f"{self.name}_feature_{i}" for i in range(self.feature_dimension)]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, dim={self.feature_dimension})"