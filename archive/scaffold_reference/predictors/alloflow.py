"""AlloFlow internal XGBoost predictor with calibration."""

import asyncio
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..core.exceptions import ModelLoadError, PredictionError
from ..core.features import FeatureMatrix
from ..core.predictions import AllostericSite, PredictionResult
from .base_predictor import BasePredictor
from .calibration import TemperatureScaling, calculate_calibration_metrics

try:
    import xgboost as xgb
    from sklearn.metrics import classification_report
except ImportError:
    raise ImportError(
        "XGBoost and scikit-learn are required for AlloFlow predictor. "
        "Install with: pip install xgboost scikit-learn"
    )


class AlloFlowPredictor(BasePredictor):
    """AlloFlow internal XGBoost predictor with temperature scaling."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        calibrated: bool = True,
        confidence_threshold: float = 0.5,
        **xgb_params: Any,
    ):
        """Initialize AlloFlow predictor.
        
        Args:
            model_path: Path to saved model file
            calibrated: Whether to use calibrated probabilities
            confidence_threshold: Minimum confidence for predictions
            **xgb_params: XGBoost parameters
        """
        super().__init__("alloflow_xgb", **xgb_params)
        
        self.model_path = model_path
        self._calibrated = calibrated
        self.confidence_threshold = confidence_threshold
        
        self.model: Optional[xgb.Booster] = None
        self.calibrator: Optional[TemperatureScaling] = None
        self._feature_names: Optional[List[str]] = None
        self._n_features: Optional[int] = None
        
        # XGBoost parameters
        self.xgb_params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": 6,
            "learning_rate": 0.1,
            "n_estimators": 100,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            **xgb_params,
        }

    async def predict(self, features: FeatureMatrix) -> PredictionResult:
        """Generate predictions from features."""
        
        self.logger.info(f"Making predictions for {features.get_n_samples()} samples")
        
        try:
            # Load model if needed
            if self.model is None and self.model_path:
                await self._load_model()
            
            if self.model is None:
                raise PredictionError("No model available for prediction")
            
            # Validate features
            self._validate_features(features)
            
            # Get raw predictions
            raw_probabilities = await self._predict_probabilities(features.matrix)
            
            # Apply calibration if available
            if self._calibrated and self.calibrator is not None:
                calibrated_probs = self.calibrator.transform(raw_probabilities)
            else:
                calibrated_probs = raw_probabilities
            
            # Create prediction result
            result = await self._create_prediction_result(
                features, calibrated_probs, raw_probabilities
            )
            
            self.logger.info(f"Generated predictions for {len(result.site_predictions)} sites")
            return result
            
        except Exception as e:
            raise PredictionError(f"Prediction failed: {e}") from e

    async def _load_model(self) -> None:
        """Load trained model and calibration parameters."""
        
        if not self.model_path or not Path(self.model_path).exists():
            raise ModelLoadError(f"Model file not found: {self.model_path}")
        
        self.logger.info(f"Loading model from {self.model_path}")
        
        def _load():
            with open(self.model_path, 'rb') as f:
                saved_data = pickle.load(f)
            
            # Load model
            if isinstance(saved_data, dict):
                self.model = saved_data["model"]
                self._feature_names = saved_data.get("feature_names")
                self._n_features = saved_data.get("n_features")
                
                # Load calibration parameters
                if "calibration" in saved_data and self._calibrated:
                    calibration_params = saved_data["calibration"]
                    self.calibrator = TemperatureScaling()
                    self.calibrator.set_calibration_params(calibration_params)
            else:
                # Backwards compatibility - just the model
                self.model = saved_data
        
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _load)
        
        self.logger.info("Model loaded successfully")

    async def _predict_probabilities(self, features: np.ndarray) -> np.ndarray:
        """Get raw probability predictions from model."""
        
        def _predict():
            # Create DMatrix for XGBoost
            dmatrix = xgb.DMatrix(features, feature_names=self._feature_names)
            
            # Get predictions
            predictions = self.model.predict(dmatrix)
            
            return predictions
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _predict)

    def _validate_features(self, features: FeatureMatrix) -> None:
        """Validate feature matrix against model requirements."""
        
        if self._n_features is not None:
            if features.get_n_features() != self._n_features:
                raise ValueError(
                    f"Model expects {self._n_features} features, "
                    f"got {features.get_n_features()}"
                )
        
        # Check for NaN or infinite values
        if not np.isfinite(features.matrix).all():
            raise ValueError("Feature matrix contains NaN or infinite values")

    async def _create_prediction_result(
        self,
        features: FeatureMatrix,
        calibrated_probs: np.ndarray,
        raw_probs: np.ndarray,
    ) -> PredictionResult:
        """Create structured prediction result."""
        
        site_predictions = []
        
        for i in range(len(calibrated_probs)):
            probability = float(calibrated_probs[i])
            raw_probability = float(raw_probs[i])
            
            # Calculate confidence interval (simple bootstrap estimate)
            confidence_interval = self._estimate_confidence_interval(probability)
            
            # Create site prediction
            site = AllostericSite(
                site_id=f"site_{i:03d}",
                residue_ids=[i],  # Placeholder - should be mapped to actual residues
                probability=probability,
                confidence_interval=confidence_interval,
                metadata={
                    "raw_probability": raw_probability,
                    "model": "alloflow_xgb",
                    "calibrated": self._calibrated,
                },
            )
            
            # Only include sites above confidence threshold
            if probability >= self.confidence_threshold:
                site_predictions.append(site)
        
        # Sort by probability (descending)
        site_predictions.sort(key=lambda x: x.probability, reverse=True)
        
        # Calculate calibration metrics if we have ground truth
        calibration_metrics = None
        if hasattr(features, "true_labels"):
            calibration_metrics = calculate_calibration_metrics(
                calibrated_probs, features.true_labels
            )
        
        return PredictionResult(
            protein_id=features.ensemble_id,
            site_predictions=site_predictions,
            is_calibrated=self._calibrated and self.calibrator is not None,
            calibration_metrics=calibration_metrics,
            model_info={
                "type": "xgboost",
                "calibrated": self._calibrated,
                "confidence_threshold": self.confidence_threshold,
                "n_features": features.get_n_features(),
                "xgb_params": self.xgb_params,
            },
            feature_info={
                "n_features": features.get_n_features(),
                "feature_extractors": [info["name"] for info in features.extractor_info],
            },
            pipeline_mode="lite",  # This predictor is used in lite mode
        )

    def _estimate_confidence_interval(
        self, probability: float, alpha: float = 0.05
    ) -> tuple[float, float]:
        """Estimate confidence interval for prediction."""
        
        # Simple approximation using Wilson score interval
        # For more accurate intervals, would need bootstrap or model ensemble
        
        z = 1.96  # 95% confidence interval
        n = 100   # Assumed effective sample size
        
        # Wilson score interval
        center = (probability + z**2 / (2*n)) / (1 + z**2 / n)
        margin = z * np.sqrt(probability * (1 - probability) / n + z**2 / (4*n**2)) / (1 + z**2 / n)
        
        lower = max(0.0, center - margin)
        upper = min(1.0, center + margin)
        
        return (lower, upper)

    def train(
        self,
        train_features: FeatureMatrix,
        train_labels: np.ndarray,
        val_features: Optional[FeatureMatrix] = None,
        val_labels: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Train the XGBoost model."""
        
        self.logger.info(f"Training XGBoost model on {len(train_labels)} samples")
        
        # Create DMatrix for training
        dtrain = xgb.DMatrix(
            train_features.matrix,
            label=train_labels,
            feature_names=train_features.feature_names,
        )
        
        # Create validation DMatrix if provided
        evals = [(dtrain, "train")]
        if val_features is not None and val_labels is not None:
            dval = xgb.DMatrix(
                val_features.matrix,
                label=val_labels,
                feature_names=train_features.feature_names,
            )
            evals.append((dval, "val"))
        
        # Train model
        self.model = xgb.train(
            params=self.xgb_params,
            dtrain=dtrain,
            num_boost_round=self.xgb_params.get("n_estimators", 100),
            evals=evals,
            early_stopping_rounds=20,
            verbose_eval=False,
        )
        
        # Store feature information
        self._feature_names = train_features.feature_names
        self._n_features = train_features.get_n_features()
        
        # Train calibration if requested
        if self._calibrated:
            self._train_calibration(train_features, train_labels)
        
        # Evaluate model
        metrics = self._evaluate_model(train_features, train_labels)
        
        self.logger.info("Model training completed")
        return metrics

    def _train_calibration(self, features: FeatureMatrix, labels: np.ndarray) -> None:
        """Train temperature scaling calibration."""
        
        self.logger.info("Training temperature scaling calibration")
        
        # Get raw predictions
        dtrain = xgb.DMatrix(features.matrix, feature_names=self._feature_names)
        raw_probs = self.model.predict(dtrain)
        
        # Fit calibration
        self.calibrator = TemperatureScaling(method="temperature_scaling")
        self.calibrator.fit(raw_probs, labels)

    def _evaluate_model(self, features: FeatureMatrix, labels: np.ndarray) -> Dict[str, Any]:
        """Evaluate trained model."""
        
        # Get predictions
        dtrain = xgb.DMatrix(features.matrix, feature_names=self._feature_names)
        raw_probs = self.model.predict(dtrain)
        
        # Apply calibration if available
        if self.calibrator is not None:
            probs = self.calibrator.transform(raw_probs)
        else:
            probs = raw_probs
        
        # Binary predictions
        predictions = (probs >= 0.5).astype(int)
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        metrics = {
            "accuracy": accuracy_score(labels, predictions),
            "precision": precision_score(labels, predictions, zero_division=0),
            "recall": recall_score(labels, predictions, zero_division=0),
            "f1_score": f1_score(labels, predictions, zero_division=0),
            "roc_auc": roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.0,
        }
        
        # Calibration metrics
        if self.calibrator is not None:
            calibration_metrics = calculate_calibration_metrics(probs, labels)
            metrics.update(calibration_metrics)
        
        return metrics

    def save_model(self, path: str) -> None:
        """Save trained model and calibration parameters."""
        
        if self.model is None:
            raise ValueError("No trained model to save")
        
        save_data = {
            "model": self.model,
            "feature_names": self._feature_names,
            "n_features": self._n_features,
            "xgb_params": self.xgb_params,
        }
        
        # Add calibration parameters
        if self.calibrator is not None:
            save_data["calibration"] = self.calibrator.get_calibration_params()
        
        with open(path, 'wb') as f:
            pickle.dump(save_data, f)
        
        self.logger.info(f"Model saved to {path}")

    def is_calibrated(self) -> bool:
        """Whether predictor outputs calibrated probabilities."""
        return self._calibrated and self.calibrator is not None

    @property
    def expected_features(self) -> int:
        """Expected number of input features."""
        return self._n_features or -1

    def get_uncertainty_estimate(self, features: FeatureMatrix) -> Dict[str, float]:
        """Get uncertainty estimates for predictions."""
        
        if self.model is None:
            return {"mean_uncertainty": 1.0, "max_uncertainty": 1.0}
        
        # Simple uncertainty based on prediction confidence
        dtrain = xgb.DMatrix(features.matrix, feature_names=self._feature_names)
        probs = self.model.predict(dtrain)
        
        # Uncertainty as distance from 0.5 (maximum uncertainty)
        uncertainties = 1.0 - 2 * np.abs(probs - 0.5)
        
        return {
            "mean_uncertainty": float(np.mean(uncertainties)),
            "max_uncertainty": float(np.max(uncertainties)),
            "std_uncertainty": float(np.std(uncertainties)),
        }