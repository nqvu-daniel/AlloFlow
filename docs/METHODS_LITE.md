# METHODS — Lite (What to Implement)

**Goal:** Cheap ensembles (ANM/NMA + PRS) → pocket detection (fpocket) across conformers → persistence features + pLM embeddings → calibrated pocket classifier.

**Implement:**
- Ensemble generation (ProDy ANM/NMA + PRS); seeds and amplitudes documented.
- Pocketing each conformer with `fpocket`; cross-conformer pocket matching.
- Feature schema: volume/druggability stats, persistence (p_open), and pooled pLM features (ESM‑2/ProtT5) per pocket cluster.
- Classifier (e.g., XGBoost/LightGBM) + temperature scaling.
- Outputs: ranked pockets with probabilities; reliability plots; pocket evolution visuals.
