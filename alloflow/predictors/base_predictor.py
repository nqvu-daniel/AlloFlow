"""Base predictor implementation."""

import logging
from abc import ABC
from typing import Any, Dict

from ..core.base import AbstractPredictor


class BasePredictor(AbstractPredictor, ABC):
    """Base implementation of predictor with common functionality."""

    def __init__(self, name: str, **kwargs: Any):
        self.name = name
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self._configure(**kwargs)

    def _configure(self, **kwargs: Any) -> None:
        """Configure predictor with parameters."""
        self.config = kwargs

    def get_config(self) -> Dict[str, Any]:
        """Get predictor configuration."""
        return {
            "name": self.name,
            "class": self.__class__.__name__,
            "expected_features": self.expected_features,
            "calibrated": self.is_calibrated(),
            **self.config,
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"