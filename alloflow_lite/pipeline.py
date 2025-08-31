"""
Purpose: Orchestrate the Lite pipeline end-to-end:
1) Load seed structure(s).
2) Generate ensembles (ANM/NMA + PRS).
3) Pocket detection per conformer (fpocket).
4) Cross-conformer pocket clustering + feature aggregation.
5) pLM feature extraction and fusion.
6) Train classifier + calibrate.
7) Emit ranked pockets, metrics, and figures.
"""
