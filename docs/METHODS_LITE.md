# METHODS — Lite (What to Implement)

Status: Lite (NMA) in development; Full is a hypothesis (unpinned)

**Goal:** Cheap ensembles (ANM/NMA + PRS) → pocket detection (fpocket) across conformers → persistence features + pLM embeddings → calibrated pocket classifier.

**Currently implemented (Phase-0 scope):**
- Deterministic ANM ensembles (ProDy) targeting ~1 Å backbone RMSD with reproducible seeds.
- Vendored DeepAllo pipeline invoked via `alloflow_lite.deepallo_api` (fpocket subprocess + PLM features + AutoGluon head).
- Cross-conformer residue-set clustering (`alloflow_lite.aggregate`) with optional centroid gating, persistence metrics, and ranked output.
- JSON artifact layout plus evaluation helper (`python -m alloflow_lite.eval`) for top-k/Jaccard metrics against curated residue sets.
- Batch orchestration script (`scripts/run_phase0_benchmark.py`) to compare vendor vs. PoC predictions on multiple targets.

**Planned additions (not yet implemented):**
- Persistent homology / PRS feature extraction and aggregation across clusters.
- Lite-specific classifier training with calibration (temperature scaling or similar) beyond the vendored checkpoints.
- Dataset manifests, remote-homology splits, and benchmark scripts for ASD/CryptoBench-scale evaluation.
- Reliability plots, ablations, pocket evolution visuals, and documentation updates contingent on real evaluation runs.
