"""
Purpose: Train a simple, well-regularized pocket-level classifier (e.g., XGBoost/LightGBM).
Include:
- Train/validation splits that respect protein grouping.
- Calibration via temperature scaling or isotonic regression.
- Save: model, calibration params, and training metrics.
"""
