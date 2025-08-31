"""
Purpose: Wrap a learned conformational generator (e.g., P2DFlow).
Implement:
- Environment isolation (container or venv) and exact commit pinning.
- Sampling API: given sequence/structure, produce N conformers with RNG control.
- Rejection criteria and physical sanity checks (clashes, bond lengths, SS content).
"""
