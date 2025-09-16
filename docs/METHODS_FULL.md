# METHODS — Full (What to Implement)

Status: Lite (NMA) in development; Full is a hypothesis (not implemented)

STATUS NOTE (Research Hypothesis)

- The Full/flow‑mode is currently a hypothesis-level design. We have not pinned a specific public flow/diffusion model or checkpoint to integrate yet, and this mode is not under active implementation.
- Near-term work focuses on the Lite (NMA) path; this document captures forward-looking plans to enable a future upgrade once the flow path is concretely pinned.

**Goal:** Sequence/structure-conditioned learned ensembles (flow/diffusion) and head-to-head evaluation vs Lite.

**Implement (future):**
- Wrap a public model (e.g., P2DFlow): environment isolation, sampling driver, rejection/sanitization filters.
- Sampling plan: 50–100 conformers/protein (small eval set first).
- Reuse Lite pocketing/feature stack; add rare-state metrics (tail volumes, opening frequency).
- Head-to-head metrics: cryptic‑recall@fixed‑FP, AUPR/ROC; compute cost vs performance.
