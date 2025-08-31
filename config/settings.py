"""Pydantic settings for AlloFlow configuration."""

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseSettings, Field, validator


class PipelineMode(str, Enum):
    """Pipeline operation modes."""
    LITE = "lite"
    FULL = "full"
    DEEPALLO_COMPAT = "deepallo_compat"  # DeepAllo compatibility mode


class LogLevel(str, Enum):
    """Logging levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class AlloFlowSettings(BaseSettings):
    """Main AlloFlow configuration using Pydantic BaseSettings."""

    # Pipeline configuration
    mode: PipelineMode = Field(
        PipelineMode.LITE, 
        description="Pipeline operation mode"
    )
    max_runtime: int = Field(
        300, 
        ge=60, 
        le=3600, 
        description="Maximum runtime in seconds"
    )
    timeout_buffer: float = Field(
        1.2, 
        ge=1.0, 
        le=2.0, 
        description="Timeout buffer factor"
    )
    retry_attempts: int = Field(
        2, 
        ge=0, 
        le=5, 
        description="Number of retry attempts"
    )

    # Ensemble generation
    ensemble_engine: str = Field(
        "prody_nma", 
        description="Ensemble engine type"
    )
    n_conformers: int = Field(
        20, 
        ge=1, 
        le=200, 
        description="Number of conformers to generate"
    )
    ensemble_params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Ensemble generation parameters"
    )

    # Feature extraction
    feature_extractors: List[str] = Field(
        default=["fpocket", "protbert", "persistence"],
        description="Feature extractors to use"
    )
    feature_params: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="Parameters for each feature extractor"
    )

    # Prediction
    prediction_model: str = Field(
        "xgboost", 
        description="Prediction model type"
    )
    prediction_params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Prediction model parameters"
    )
    calibration_required: bool = Field(
        True,
        description="Whether probability calibration is required"
    )

    # Model and data paths
    model_dir: Path = Field(
        Path("models/"),
        description="Directory containing pre-trained models"
    )
    data_dir: Path = Field(
        Path("data/"),
        description="Directory for input/output data"
    )
    cache_dir: Path = Field(
        Path("cache/"),
        description="Directory for caching intermediate results"
    )

    # Infrastructure settings
    redis_url: str = Field(
        "redis://localhost:6379/0",
        description="Redis connection URL"
    )
    postgres_url: Optional[str] = Field(
        None,
        description="PostgreSQL connection URL"
    )
    s3_bucket: Optional[str] = Field(
        None,
        description="S3 bucket for model storage"
    )
    max_workers: int = Field(
        4,
        ge=1,
        le=32,
        description="Maximum number of worker processes"
    )

    # GPU settings (Full mode)
    cuda_device: str = Field(
        "cuda:0",
        description="CUDA device identifier"
    )
    max_gpu_memory_fraction: float = Field(
        0.8,
        ge=0.1,
        le=1.0,
        description="Maximum GPU memory fraction to use"
    )
    gpu_batch_size: int = Field(
        8,
        ge=1,
        le=64,
        description="GPU batch size for ensemble generation"
    )

    # Caching settings
    enable_caching: bool = Field(
        True,
        description="Whether to enable result caching"
    )
    cache_backend: str = Field(
        "redis",
        description="Caching backend (redis/memory/s3)"
    )
    ensemble_cache_ttl: int = Field(
        3600,
        ge=300,
        le=86400,
        description="Ensemble cache TTL in seconds"
    )
    feature_cache_ttl: int = Field(
        7200,
        ge=600,
        le=172800,
        description="Feature cache TTL in seconds"
    )

    # Logging configuration
    log_level: LogLevel = Field(
        LogLevel.INFO,
        description="Logging level"
    )
    structured_logging: bool = Field(
        True,
        description="Whether to use structured JSON logging"
    )
    log_correlation_ids: bool = Field(
        True,
        description="Whether to include correlation IDs in logs"
    )
    log_file: Optional[Path] = Field(
        None,
        description="Log file path (if None, log to stdout)"
    )

    # Performance monitoring
    enable_monitoring: bool = Field(
        False,
        description="Whether to enable performance monitoring"
    )
    prometheus_port: int = Field(
        8000,
        ge=1000,
        le=65535,
        description="Prometheus metrics port"
    )
    enable_profiling: bool = Field(
        False,
        description="Whether to enable performance profiling"
    )

    # Research integrity settings
    random_seed: Optional[int] = Field(
        None,
        description="Random seed for reproducibility"
    )
    pin_versions: bool = Field(
        True,
        description="Whether to enforce pinned dependency versions"
    )
    validate_licenses: bool = Field(
        True,
        description="Whether to validate third-party licenses"
    )

    class Config:
        env_prefix = "ALLOFLOW_"
        env_file = ".env"
        case_sensitive = False
        validate_assignment = True

    @validator("model_dir", "data_dir", "cache_dir", pre=True)
    def create_directories(cls, v: Union[str, Path]) -> Path:
        """Create directories if they don't exist."""
        path = Path(v)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @validator("ensemble_engine")
    def validate_ensemble_engine(cls, v: str) -> str:
        """Validate ensemble engine type."""
        valid_engines = {
            "prody_nma",    # ProDy Normal Mode Analysis
            "p2dflow",      # P2DFlow (SE(3)-equivariant)
            "alphaflow",    # AlphaFlow 
        }
        if v not in valid_engines:
            raise ValueError(f"Invalid ensemble engine: {v}. Must be one of {valid_engines}")
        return v

    @validator("feature_extractors")
    def validate_feature_extractors(cls, v: List[str]) -> List[str]:
        """Validate feature extractor types."""
        valid_extractors = {
            "fpocket",      # FPocket geometric features
            "protbert",     # ProtBERT language model embeddings  
            "persistence",  # Persistent homology features
            "mdpocket",     # MDPocket ensemble features
            "conservation", # Evolutionary conservation
            "dynamics",     # Dynamic coupling features
        }
        
        invalid = set(v) - valid_extractors
        if invalid:
            raise ValueError(f"Invalid feature extractors: {invalid}")
        
        return v

    @validator("prediction_model")
    def validate_prediction_model(cls, v: str) -> str:
        """Validate prediction model type."""
        valid_models = {
            "xgboost",      # XGBoost classifier
            "lightgbm",     # LightGBM classifier
            "deepallo",     # DeepAllo (containerized)
            "passer2",      # PASSer2.0 AutoGluon
            "pocketminer",  # PocketMiner GNN
            "ensemble",     # Ensemble voting
        }
        if v not in valid_models:
            raise ValueError(f"Invalid prediction model: {v}. Must be one of {valid_models}")
        return v

    @validator("cache_backend")
    def validate_cache_backend(cls, v: str) -> str:
        """Validate cache backend."""
        valid_backends = {"redis", "memory", "s3", "disabled"}
        if v not in valid_backends:
            raise ValueError(f"Invalid cache backend: {v}. Must be one of {valid_backends}")
        return v

    def get_mode_specific_params(self) -> Dict[str, Any]:
        """Get parameters specific to current mode."""
        if self.mode == PipelineMode.LITE:
            return {
                "max_runtime": min(self.max_runtime, 300),  # Cap at 5 minutes
                "ensemble_engine": "prody_nma",
                "n_conformers": min(self.n_conformers, 50),
                "feature_extractors": [
                    ext for ext in self.feature_extractors 
                    if ext in ["fpocket", "protbert", "persistence"]
                ],
                "gpu_required": False,
            }
        else:  # FULL mode
            return {
                "max_runtime": self.max_runtime,  # Full runtime allowed
                "ensemble_engine": self.ensemble_engine,
                "n_conformers": self.n_conformers,
                "feature_extractors": self.feature_extractors,
                "gpu_required": True,
                "batch_size": self.gpu_batch_size,
                "memory_fraction": self.max_gpu_memory_fraction,
            }

    def get_cache_config(self) -> Dict[str, Any]:
        """Get caching configuration."""
        if not self.enable_caching or self.cache_backend == "disabled":
            return {"enabled": False}
        
        return {
            "enabled": True,
            "backend": self.cache_backend,
            "redis_url": self.redis_url,
            "ensemble_ttl": self.ensemble_cache_ttl,
            "feature_ttl": self.feature_cache_ttl,
            "cache_dir": self.cache_dir,
        }

    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return {
            "level": self.log_level.value,
            "structured": self.structured_logging,
            "correlation_ids": self.log_correlation_ids,
            "log_file": str(self.log_file) if self.log_file else None,
        }

    def validate_for_mode(self) -> None:
        """Validate configuration for current mode."""
        if self.mode == PipelineMode.FULL:
            if self.ensemble_engine == "prody_nma":
                raise ValueError("Full mode cannot use ProDy NMA engine")
            
            # Check GPU-related settings
            if not self.cuda_device.startswith("cuda"):
                raise ValueError("Full mode requires CUDA device")

        # Validate model paths exist
        if not self.model_dir.exists():
            raise ValueError(f"Model directory does not exist: {self.model_dir}")

    @classmethod
    def load_from_yaml(cls, config_path: Union[str, Path]) -> "AlloFlowSettings":
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        
        return cls(**config_data)

    def save_to_yaml(self, output_path: Union[str, Path]) -> None:
        """Save configuration to YAML file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to dict and handle special types
        config_dict = self.dict()
        
        # Convert Path objects to strings
        for key, value in config_dict.items():
            if isinstance(value, Path):
                config_dict[key] = str(value)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(
                config_dict, 
                f, 
                default_flow_style=False,
                indent=2,
                sort_keys=True
            )


@lru_cache()
def get_settings() -> AlloFlowSettings:
    """Get cached settings instance."""
    return AlloFlowSettings()