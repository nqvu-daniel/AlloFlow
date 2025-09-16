# METHODS — Lite (What to Implement)

Status: Lite (NMA) in development; Full is a hypothesis (unpinned)

**Goal:** Cheap ensembles (ANM/NMA + PRS) → pocket detection (fpocket) across conformers → persistence features + pLM embeddings → calibrated pocket classifier.

**Implement:**
- Ensemble generation (ProDy ANM/NMA + PRS); seeds and amplitudes documented.
- Pocketing each conformer with `fpocket`; cross-conformer pocket matching.
- Feature schema: volume/druggability stats, persistence (p_open), and pooled pLM features (ESM‑2/ProtT5) per pocket cluster.
- Classifier (e.g., XGBoost/LightGBM) + temperature scaling.
- Outputs: ranked pockets with probabilities; reliability plots; pocket evolution visuals.

- **Phase-0 validation (implemented PoC):**
  - Deterministic ANM ensembles (ProDy) + DeepAllo pocket probabilities per conformer.
  - Residue-set clustering with optional centroid gating; persistence and probability summaries.
  - JSON artifact layout with evaluation helper `python -m alloflow_lite.eval` for top-k hit rates given curated residue sets.
- **Still outstanding:**
  - Persistent homology / PRS feature extraction and aggregation across clusters.
  - Training a Lite-specific classifier with calibration (temperature scaling or similar).
  - Dataset manifests, remote-homology splits, and benchmark scripts for ASD/CryptoBench.
  - Reliability plots, ablations, and documentation updates contingent on real evaluation runs.
