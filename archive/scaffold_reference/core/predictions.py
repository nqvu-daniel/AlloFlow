"""Prediction result data structures."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field, validator


class AllostericSite(BaseModel):
    """Single allosteric site prediction."""

    site_id: str = Field(..., description="Unique site identifier")
    residue_ids: List[int] = Field(
        ..., min_items=1, description="Residue indices defining the site"
    )
    pocket_center: Optional[Tuple[float, float, float]] = Field(
        None, description="3D coordinates of pocket center (x, y, z)"
    )
    pocket_volume: Optional[float] = Field(
        None, ge=0.0, description="Pocket volume (Å³)"
    )
    probability: float = Field(
        ..., ge=0.0, le=1.0, description="Allosteric probability"
    )
    confidence_interval: Optional[Tuple[float, float]] = Field(
        None, description="95% confidence interval for probability"
    )
    is_cryptic: Optional[bool] = Field(
        None, description="Whether site is predicted to be cryptic"
    )
    cryptic_probability: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Cryptic pocket formation probability"
    )
    druggability_score: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Druggability assessment"
    )
    conservation_score: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Evolutionary conservation score"
    )
    dynamic_coupling: Optional[float] = Field(
        None, ge=0.0, description="Dynamic coupling to active site"
    )
    pocket_descriptors: Dict[str, float] = Field(
        default_factory=dict, description="Geometric and physicochemical descriptors"
    )
    evidence_score: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Combined evidence score"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional site metadata"
    )

    class Config:
        validate_assignment = True

    @validator("residue_ids")
    def validate_residue_ids(cls, v: List[int]) -> List[int]:
        """Validate residue indices."""
        if not all(isinstance(rid, int) and rid >= 0 for rid in v):
            raise ValueError("Residue IDs must be non-negative integers")
        
        if len(set(v)) != len(v):
            raise ValueError("Residue IDs must be unique")
        
        return sorted(v)  # Keep sorted for consistency

    @validator("pocket_center")
    def validate_pocket_center(cls, v: Optional[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
        """Validate pocket center coordinates."""
        if v is not None:
            x, y, z = v
            if not all(np.isfinite([x, y, z])):
                raise ValueError("Pocket center coordinates must be finite")
            if any(abs(coord) > 1000 for coord in [x, y, z]):
                raise ValueError("Pocket center coordinates exceed reasonable range")
        return v

    @validator("confidence_interval")
    def validate_confidence_interval(cls, v: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        """Validate confidence interval."""
        if v is not None:
            lower, upper = v
            if not (0.0 <= lower <= upper <= 1.0):
                raise ValueError("Confidence interval must be [lower, upper] within [0, 1]")
        return v

    def get_site_size(self) -> int:
        """Get number of residues in site."""
        return len(self.residue_ids)

    def get_uncertainty(self) -> float:
        """Get uncertainty estimate from confidence interval."""
        if self.confidence_interval is None:
            return 0.0
        
        lower, upper = self.confidence_interval
        return (upper - lower) / 2.0

    def is_high_confidence(self, threshold: float = 0.8) -> bool:
        """Check if prediction is high confidence."""
        return self.probability >= threshold

    def is_well_calibrated(self, uncertainty_threshold: float = 0.2) -> bool:
        """Check if prediction has low uncertainty."""
        return self.get_uncertainty() <= uncertainty_threshold


class PredictionResult(BaseModel):
    """Complete allosteric site prediction results."""

    protein_id: str = Field(..., description="Associated protein identifier")
    site_predictions: List[AllostericSite] = Field(
        default_factory=list, description="Predicted allosteric sites"
    )
    is_calibrated: bool = Field(
        ..., description="Whether predictions are probability calibrated"
    )
    calibration_metrics: Optional[Dict[str, float]] = Field(
        None, description="Calibration quality metrics (ECE, Brier, etc.)"
    )
    model_info: Dict[str, Any] = Field(
        default_factory=dict, description="Information about prediction models used"
    )
    ensemble_info: Dict[str, Any] = Field(
        default_factory=dict, description="Information about ensemble used"
    )
    feature_info: Dict[str, Any] = Field(
        default_factory=dict, description="Information about features extracted"
    )
    pipeline_mode: str = Field(..., description="Pipeline mode used (lite/full)")
    runtime_seconds: Optional[float] = Field(
        None, ge=0.0, description="Total prediction runtime"
    )
    creation_timestamp: Optional[str] = Field(
        None, description="ISO timestamp of prediction"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional prediction metadata"
    )

    class Config:
        validate_assignment = True

    @validator("pipeline_mode")
    def validate_pipeline_mode(cls, v: str) -> str:
        """Validate pipeline mode."""
        valid_modes = {"lite", "full"}
        if v.lower() not in valid_modes:
            raise ValueError(f"Pipeline mode must be one of {valid_modes}")
        return v.lower()

    def get_n_predictions(self) -> int:
        """Get number of predicted sites."""
        return len(self.site_predictions)

    def get_top_sites(self, n: int = 3) -> List[AllostericSite]:
        """Get top N predicted sites by probability."""
        sorted_sites = sorted(
            self.site_predictions, 
            key=lambda s: s.probability, 
            reverse=True
        )
        return sorted_sites[:n]

    def get_high_confidence_sites(self, threshold: float = 0.8) -> List[AllostericSite]:
        """Get sites with probability above threshold."""
        return [
            site for site in self.site_predictions 
            if site.probability >= threshold
        ]

    def get_cryptic_sites(self) -> List[AllostericSite]:
        """Get sites predicted to be cryptic."""
        return [
            site for site in self.site_predictions
            if site.is_cryptic is True
        ]

    def get_druggable_sites(self, threshold: float = 0.5) -> List[AllostericSite]:
        """Get sites with druggability above threshold."""
        return [
            site for site in self.site_predictions
            if site.druggability_score is not None 
            and site.druggability_score >= threshold
        ]

    def calculate_ranking_metrics(self, true_sites: List[int]) -> Dict[str, float]:
        """Calculate ranking metrics against true allosteric sites."""
        if not true_sites or not self.site_predictions:
            return {"precision": 0.0, "recall": 0.0, "f1_score": 0.0}

        # Convert true sites to set for efficient lookup
        true_sites_set = set(true_sites)
        
        # Get predicted residues from all sites
        predicted_residues = set()
        for site in self.site_predictions:
            predicted_residues.update(site.residue_ids)

        # Calculate overlap
        overlap = predicted_residues.intersection(true_sites_set)
        
        precision = len(overlap) / len(predicted_residues) if predicted_residues else 0.0
        recall = len(overlap) / len(true_sites_set) if true_sites_set else 0.0
        f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "n_predicted_residues": len(predicted_residues),
            "n_true_residues": len(true_sites_set),
            "n_overlap_residues": len(overlap),
        }

    def calculate_top_k_accuracy(self, true_sites: List[int], k: int = 3) -> float:
        """Calculate top-k accuracy."""
        if not true_sites or not self.site_predictions:
            return 0.0

        true_sites_set = set(true_sites)
        top_k_sites = self.get_top_sites(k)
        
        # Check if any top-k predictions contain true sites
        for site in top_k_sites:
            if any(res_id in true_sites_set for res_id in site.residue_ids):
                return 1.0
        
        return 0.0

    def get_prediction_summary(self) -> Dict[str, Any]:
        """Generate comprehensive prediction summary."""
        sites = self.site_predictions
        
        if not sites:
            return {
                "n_predictions": 0,
                "has_predictions": False,
                "calibrated": self.is_calibrated,
                "runtime_seconds": self.runtime_seconds,
            }

        probabilities = [site.probability for site in sites]
        uncertainties = [site.get_uncertainty() for site in sites]
        
        return {
            "n_predictions": len(sites),
            "has_predictions": True,
            "probability_stats": {
                "mean": float(np.mean(probabilities)),
                "std": float(np.std(probabilities)),
                "min": float(np.min(probabilities)),
                "max": float(np.max(probabilities)),
                "median": float(np.median(probabilities)),
            },
            "uncertainty_stats": {
                "mean": float(np.mean(uncertainties)) if uncertainties else 0.0,
                "max": float(np.max(uncertainties)) if uncertainties else 0.0,
            },
            "site_counts": {
                "high_confidence": len(self.get_high_confidence_sites()),
                "cryptic": len(self.get_cryptic_sites()),
                "druggable": len(self.get_druggable_sites()),
            },
            "calibrated": self.is_calibrated,
            "calibration_quality": self.calibration_metrics,
            "runtime_seconds": self.runtime_seconds,
            "pipeline_mode": self.pipeline_mode,
        }