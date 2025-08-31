"""Feature matrix data structures and utilities."""

from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field, validator


class FeatureMatrix(BaseModel):
    """Feature matrix with metadata for machine learning."""

    matrix: np.ndarray = Field(..., description="Feature matrix (n_samples, n_features)")
    feature_names: List[str] = Field(
        default_factory=list, description="Human-readable feature names"
    )
    extractor_info: List[Dict[str, Any]] = Field(
        default_factory=list, description="Information about feature extractors used"
    )
    ensemble_id: str = Field(..., description="Associated ensemble identifier")
    n_pockets: Optional[int] = Field(
        None, description="Number of pockets/sites analyzed"
    )
    normalization_params: Optional[Dict[str, Any]] = Field(
        None, description="Parameters used for feature normalization"
    )
    creation_timestamp: Optional[str] = Field(
        None, description="ISO timestamp of feature extraction"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional feature metadata"
    )

    class Config:
        arbitrary_types_allowed = True
        validate_assignment = True

    @validator("matrix")
    def validate_matrix(cls, v: np.ndarray) -> np.ndarray:
        """Validate feature matrix."""
        if not isinstance(v, np.ndarray):
            raise ValueError("Feature matrix must be a numpy array")
        
        if v.ndim != 2:
            raise ValueError("Feature matrix must be 2-dimensional")
        
        if v.shape[0] == 0 or v.shape[1] == 0:
            raise ValueError("Feature matrix cannot be empty")
        
        if not np.isfinite(v).all():
            raise ValueError("Feature matrix contains NaN or infinite values")
        
        return v

    @validator("feature_names")
    def validate_feature_names(cls, v: List[str], values: dict) -> List[str]:
        """Validate feature names match matrix dimensions."""
        if "matrix" in values and v:
            matrix_cols = values["matrix"].shape[1]
            if len(v) != matrix_cols:
                raise ValueError(
                    f"Number of feature names ({len(v)}) must match "
                    f"number of matrix columns ({matrix_cols})"
                )
        return v

    def get_shape(self) -> tuple[int, int]:
        """Get feature matrix shape (n_samples, n_features)."""
        return self.matrix.shape

    def get_n_samples(self) -> int:
        """Get number of samples (pockets/sites)."""
        return self.matrix.shape[0]

    def get_n_features(self) -> int:
        """Get number of features."""
        return self.matrix.shape[1]

    def get_feature_statistics(self) -> Dict[str, np.ndarray]:
        """Get basic statistics for each feature."""
        return {
            "mean": np.mean(self.matrix, axis=0),
            "std": np.std(self.matrix, axis=0),
            "min": np.min(self.matrix, axis=0),
            "max": np.max(self.matrix, axis=0),
            "median": np.median(self.matrix, axis=0),
        }

    def normalize_features(
        self, method: str = "standard", inplace: bool = False
    ) -> "FeatureMatrix":
        """Normalize features using specified method."""
        from sklearn.preprocessing import MinMaxScaler, StandardScaler

        if method == "standard":
            scaler = StandardScaler()
        elif method == "minmax":
            scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown normalization method: {method}")

        normalized_matrix = scaler.fit_transform(self.matrix)

        # Store normalization parameters
        norm_params = {
            "method": method,
            "scaler_params": {
                "mean_": getattr(scaler, "mean_", None),
                "scale_": getattr(scaler, "scale_", None),
                "min_": getattr(scaler, "min_", None),
                "data_min_": getattr(scaler, "data_min_", None),
                "data_max_": getattr(scaler, "data_max_", None),
                "data_range_": getattr(scaler, "data_range_", None),
            },
        }

        if inplace:
            self.matrix = normalized_matrix
            self.normalization_params = norm_params
            return self
        else:
            return FeatureMatrix(
                matrix=normalized_matrix,
                feature_names=self.feature_names.copy(),
                extractor_info=self.extractor_info.copy(),
                ensemble_id=self.ensemble_id,
                n_pockets=self.n_pockets,
                normalization_params=norm_params,
                creation_timestamp=self.creation_timestamp,
                metadata={**self.metadata, "normalized": True},
            )

    def select_features(
        self, feature_indices: List[int], inplace: bool = False
    ) -> "FeatureMatrix":
        """Select subset of features by indices."""
        if not all(0 <= idx < self.get_n_features() for idx in feature_indices):
            raise ValueError("Feature indices out of range")

        selected_matrix = self.matrix[:, feature_indices]
        selected_names = [self.feature_names[i] for i in feature_indices] if self.feature_names else []

        if inplace:
            self.matrix = selected_matrix
            self.feature_names = selected_names
            return self
        else:
            return FeatureMatrix(
                matrix=selected_matrix,
                feature_names=selected_names,
                extractor_info=self.extractor_info.copy(),
                ensemble_id=self.ensemble_id,
                n_pockets=self.n_pockets,
                normalization_params=self.normalization_params,
                creation_timestamp=self.creation_timestamp,
                metadata={**self.metadata, "feature_selected": True},
            )

    def get_extractor_feature_ranges(self) -> Dict[str, tuple[int, int]]:
        """Get feature index ranges for each extractor."""
        ranges = {}
        for info in self.extractor_info:
            name = info.get("name", "unknown")
            start_idx = info.get("start_idx", 0)
            end_idx = info.get("end_idx", self.get_n_features())
            ranges[name] = (start_idx, end_idx)
        return ranges

    def get_features_by_extractor(self, extractor_name: str) -> np.ndarray:
        """Get features from a specific extractor."""
        ranges = self.get_extractor_feature_ranges()
        if extractor_name not in ranges:
            raise ValueError(f"Extractor '{extractor_name}' not found")
        
        start_idx, end_idx = ranges[extractor_name]
        return self.matrix[:, start_idx:end_idx]

    def detect_constant_features(self, tolerance: float = 1e-8) -> List[int]:
        """Detect features with constant values."""
        feature_std = np.std(self.matrix, axis=0)
        return [i for i, std in enumerate(feature_std) if std < tolerance]

    def detect_correlated_features(self, threshold: float = 0.95) -> List[tuple[int, int]]:
        """Detect highly correlated feature pairs."""
        correlation_matrix = np.corrcoef(self.matrix.T)
        
        # Find pairs with correlation above threshold
        correlated_pairs = []
        n_features = self.get_n_features()
        
        for i in range(n_features):
            for j in range(i + 1, n_features):
                if abs(correlation_matrix[i, j]) > threshold:
                    correlated_pairs.append((i, j))
        
        return correlated_pairs

    def get_quality_report(self) -> Dict[str, Any]:
        """Generate comprehensive feature quality report."""
        stats = self.get_feature_statistics()
        constant_features = self.detect_constant_features()
        correlated_pairs = self.detect_correlated_features()
        
        return {
            "shape": self.get_shape(),
            "n_samples": self.get_n_samples(),
            "n_features": self.get_n_features(),
            "has_feature_names": bool(self.feature_names),
            "statistics": {
                "mean_range": (float(np.min(stats["mean"])), float(np.max(stats["mean"]))),
                "std_range": (float(np.min(stats["std"])), float(np.max(stats["std"]))),
                "min_value": float(np.min(stats["min"])),
                "max_value": float(np.max(stats["max"])),
            },
            "quality_issues": {
                "n_constant_features": len(constant_features),
                "constant_feature_indices": constant_features,
                "n_correlated_pairs": len(correlated_pairs),
                "correlated_pairs": correlated_pairs[:10],  # Show first 10 pairs
            },
            "normalization": {
                "is_normalized": self.normalization_params is not None,
                "method": self.normalization_params.get("method") if self.normalization_params else None,
            },
            "extractors": [
                {
                    "name": info.get("name", "unknown"),
                    "dimension": info.get("dimension", 0),
                }
                for info in self.extractor_info
            ],
        }