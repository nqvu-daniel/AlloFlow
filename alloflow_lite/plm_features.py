"""
Purpose: Compute pocket-level pLM features (ESM‑2 / ProtT5).
Method:
- Map pocket residues; extract per-residue embeddings.
- Pooling strategies: mean, attention-weighted, or neighborhood-aware pooling.
- Normalize and cache to avoid recomputation.
"""
