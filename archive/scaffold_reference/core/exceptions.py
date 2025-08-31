"""Custom exception classes for AlloFlow."""


class AlloFlowError(Exception):
    """Base exception class for AlloFlow."""
    
    def __init__(self, message: str, details: dict = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ProteinValidationError(AlloFlowError):
    """Raised when protein structure validation fails."""
    pass


class EnsembleGenerationError(AlloFlowError):
    """Raised when ensemble generation fails."""
    pass


class FeatureExtractionError(AlloFlowError):
    """Raised when feature extraction fails."""
    pass


class PredictionError(AlloFlowError):
    """Raised when prediction fails."""
    pass


class PipelineError(AlloFlowError):
    """Raised when pipeline execution fails."""
    pass


class ConfigurationError(AlloFlowError):
    """Raised when configuration is invalid."""
    pass


class ResourceError(AlloFlowError):
    """Raised when system resources are insufficient."""
    pass


class CalibrationError(AlloFlowError):
    """Raised when model calibration fails or is invalid."""
    pass


class ModelLoadError(AlloFlowError):
    """Raised when model loading fails."""
    pass


class GPUMemoryError(ResourceError):
    """Raised when GPU memory is insufficient."""
    pass


class TimeoutError(AlloFlowError):
    """Raised when operation times out."""
    pass