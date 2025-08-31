# METHODS — Full (What to Implement)

**Goal:** Sequence/structure-conditioned learned ensembles (flow/diffusion) and head-to-head evaluation vs Lite.

**Implement:**
- Wrap a public model (e.g., P2DFlow): environment isolation, sampling driver, rejection/sanitization filters.
- Sampling plan: 50–100 conformers/protein (small eval set first).
- Reuse Lite pocketing/feature stack; add rare-state metrics (tail volumes, opening frequency).
- Head-to-head metrics: cryptic‑recall@fixed‑FP, AUPR/ROC; compute cost vs performance.
