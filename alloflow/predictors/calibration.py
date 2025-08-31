"""Model calibration utilities."""

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class TemperatureScaling:
    """Temperature scaling for probability calibration."""

    def __init__(self, method: str = "temperature_scaling"):
        """Initialize calibration method.
        
        Args:
            method: Calibration method ('temperature_scaling' or 'isotonic')
        """
        self.method = method
        self.calibrator: Optional[Any] = None
        self.temperature: Optional[float] = None
        self.is_fitted = False
        self.logger = logging.getLogger(__name__)

    def fit(self, probabilities: np.ndarray, true_labels: np.ndarray) -> None:
        """Fit calibration model.
        
        Args:
            probabilities: Uncalibrated probabilities (n_samples,)
            true_labels: True binary labels (n_samples,)
        """
        
        if len(probabilities) != len(true_labels):
            raise ValueError("Probabilities and labels must have same length")
        
        if self.method == "temperature_scaling":
            self._fit_temperature_scaling(probabilities, true_labels)
        elif self.method == "isotonic":
            self._fit_isotonic_regression(probabilities, true_labels)
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")
        
        self.is_fitted = True
        self.logger.info(f"Fitted {self.method} calibration")

    def _fit_temperature_scaling(self, probabilities: np.ndarray, true_labels: np.ndarray) -> None:
        """Fit temperature scaling calibration."""
        
        # Convert probabilities to logits
        # Add epsilon to avoid log(0)
        eps = 1e-8
        probabilities = np.clip(probabilities, eps, 1 - eps)
        logits = np.log(probabilities / (1 - probabilities))
        
        # Fit logistic regression to find optimal temperature
        # Temperature scaling: p_calibrated = sigmoid(logits / T)
        # Equivalent to fitting sigmoid(logits * w) where w = 1/T
        
        lr = LogisticRegression(fit_intercept=False)
        lr.fit(logits.reshape(-1, 1), true_labels)
        
        # Extract temperature (inverse of coefficient)
        self.temperature = 1.0 / lr.coef_[0, 0] if lr.coef_[0, 0] != 0 else 1.0
        
        self.logger.info(f"Fitted temperature: {self.temperature:.4f}")

    def _fit_isotonic_regression(self, probabilities: np.ndarray, true_labels: np.ndarray) -> None:
        """Fit isotonic regression calibration."""
        
        self.calibrator = IsotonicRegression(out_of_bounds="clip")
        self.calibrator.fit(probabilities, true_labels)

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        """Transform probabilities using fitted calibration.
        
        Args:
            probabilities: Uncalibrated probabilities
            
        Returns:
            Calibrated probabilities
        """
        
        if not self.is_fitted:
            raise ValueError("Calibration model must be fitted before transformation")
        
        if self.method == "temperature_scaling":
            return self._transform_temperature_scaling(probabilities)
        elif self.method == "isotonic":
            return self._transform_isotonic_regression(probabilities)
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")

    def _transform_temperature_scaling(self, probabilities: np.ndarray) -> np.ndarray:
        """Apply temperature scaling transformation."""
        
        # Convert to logits, apply temperature, convert back to probabilities
        eps = 1e-8
        probabilities = np.clip(probabilities, eps, 1 - eps)
        logits = np.log(probabilities / (1 - probabilities))
        
        # Apply temperature scaling
        scaled_logits = logits / self.temperature
        
        # Convert back to probabilities
        calibrated_probs = 1.0 / (1.0 + np.exp(-scaled_logits))
        
        return calibrated_probs

    def _transform_isotonic_regression(self, probabilities: np.ndarray) -> np.ndarray:
        """Apply isotonic regression transformation."""
        
        return self.calibrator.transform(probabilities)

    def get_calibration_params(self) -> Dict[str, Any]:
        """Get calibration parameters for saving/loading."""
        
        params = {
            "method": self.method,
            "is_fitted": self.is_fitted,
        }
        
        if self.method == "temperature_scaling":
            params["temperature"] = self.temperature
        elif self.method == "isotonic" and self.calibrator is not None:
            params["calibrator"] = self.calibrator
        
        return params

    def set_calibration_params(self, params: Dict[str, Any]) -> None:
        """Set calibration parameters from saved state."""
        
        self.method = params["method"]
        self.is_fitted = params["is_fitted"]
        
        if self.method == "temperature_scaling":
            self.temperature = params.get("temperature")
        elif self.method == "isotonic":
            self.calibrator = params.get("calibrator")


def calculate_calibration_metrics(
    probabilities: np.ndarray, 
    true_labels: np.ndarray,
    n_bins: int = 10
) -> Dict[str, float]:
    """Calculate calibration metrics.
    
    Args:
        probabilities: Predicted probabilities
        true_labels: True binary labels
        n_bins: Number of bins for ECE calculation
        
    Returns:
        Dictionary of calibration metrics
    """
    
    if len(probabilities) != len(true_labels):
        raise ValueError("Probabilities and labels must have same length")
    
    # Expected Calibration Error (ECE)
    ece = calculate_expected_calibration_error(probabilities, true_labels, n_bins)
    
    # Brier Score
    brier_score = np.mean((probabilities - true_labels) ** 2)
    
    # Maximum Calibration Error (MCE)
    mce = calculate_maximum_calibration_error(probabilities, true_labels, n_bins)
    
    # Reliability (average calibration error)
    reliability = calculate_reliability(probabilities, true_labels, n_bins)
    
    return {
        "expected_calibration_error": ece,
        "maximum_calibration_error": mce,
        "brier_score": brier_score,
        "reliability": reliability,
    }


def calculate_expected_calibration_error(
    probabilities: np.ndarray,
    true_labels: np.ndarray,
    n_bins: int = 10
) -> float:
    """Calculate Expected Calibration Error (ECE)."""
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (probabilities > bin_lower) & (probabilities <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            # Calculate accuracy and confidence in this bin
            accuracy_in_bin = true_labels[in_bin].mean()
            avg_confidence_in_bin = probabilities[in_bin].mean()
            
            # Add weighted difference to ECE
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece


def calculate_maximum_calibration_error(
    probabilities: np.ndarray,
    true_labels: np.ndarray,
    n_bins: int = 10
) -> float:
    """Calculate Maximum Calibration Error (MCE)."""
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    mce = 0.0
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (probabilities > bin_lower) & (probabilities <= bin_upper)
        
        if in_bin.sum() > 0:
            accuracy_in_bin = true_labels[in_bin].mean()
            avg_confidence_in_bin = probabilities[in_bin].mean()
            
            mce = max(mce, np.abs(avg_confidence_in_bin - accuracy_in_bin))
    
    return mce


def calculate_reliability(
    probabilities: np.ndarray,
    true_labels: np.ndarray,
    n_bins: int = 10
) -> float:
    """Calculate reliability (weighted average calibration error)."""
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    reliability = 0.0
    total_samples = len(probabilities)
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (probabilities > bin_lower) & (probabilities <= bin_upper)
        n_in_bin = in_bin.sum()
        
        if n_in_bin > 0:
            accuracy_in_bin = true_labels[in_bin].mean()
            avg_confidence_in_bin = probabilities[in_bin].mean()
            
            reliability += (n_in_bin / total_samples) * (avg_confidence_in_bin - accuracy_in_bin) ** 2
    
    return reliability


def generate_reliability_diagram_data(
    probabilities: np.ndarray,
    true_labels: np.ndarray,
    n_bins: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate data for reliability diagram plotting.
    
    Returns:
        Tuple of (bin_centers, accuracies, confidences)
    """
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    bin_centers = (bin_lowers + bin_uppers) / 2
    
    accuracies = []
    confidences = []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (probabilities > bin_lower) & (probabilities <= bin_upper)
        
        if in_bin.sum() > 0:
            accuracy_in_bin = true_labels[in_bin].mean()
            avg_confidence_in_bin = probabilities[in_bin].mean()
        else:
            accuracy_in_bin = 0.0
            avg_confidence_in_bin = (bin_lower + bin_upper) / 2
        
        accuracies.append(accuracy_in_bin)
        confidences.append(avg_confidence_in_bin)
    
    return bin_centers, np.array(accuracies), np.array(confidences)