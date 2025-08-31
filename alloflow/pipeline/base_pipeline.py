"""Base pipeline implementation."""

import logging
import time
from abc import ABC
from typing import Any, Dict

from ..core.base import AbstractPipeline


class BasePipeline(AbstractPipeline, ABC):
    """Base implementation of prediction pipeline with common functionality."""

    def __init__(self, name: str, max_runtime: int = 300):
        self.name = name
        self.max_runtime = max_runtime
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self._start_time: float = 0.0

    def _start_timer(self) -> None:
        """Start pipeline timer."""
        self._start_time = time.time()

    def _get_elapsed_time(self) -> float:
        """Get elapsed time since timer start."""
        return time.time() - self._start_time

    def _check_timeout(self) -> None:
        """Check if pipeline has exceeded timeout."""
        elapsed = self._get_elapsed_time()
        if elapsed > self.max_runtime:
            raise TimeoutError(
                f"Pipeline {self.name} exceeded timeout of {self.max_runtime}s "
                f"(elapsed: {elapsed:.1f}s)"
            )

    @property
    def max_runtime_seconds(self) -> int:
        """Maximum allowed runtime in seconds."""
        return self.max_runtime

    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get pipeline information."""
        return {
            "name": self.name,
            "class": self.__class__.__name__,
            "mode": self.mode,
            "max_runtime": self.max_runtime,
        }