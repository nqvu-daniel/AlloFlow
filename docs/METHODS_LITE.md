# METHODS — Lite (What to Implement)

Status: Lite (NMA) entering Phase‑1 “Topo & Generalisation”; Full remains a hypothesis (unpinned).

**Tier context:**

- **POC (Phase‑0 skeleton)** – ANM + DeepAllo vendor inference, minimum viable experiments needed to bring the pipeline up before Lite extras.
- **Base** – POC with locked hyperparameters, reproducible eval logs, serves as the control configuration.
- **Lite** – Base **plus** the method additions below (persistent homology, diagnostics, retrained AutoML head). This document tracks those incremental pieces so Lite doesn’t regress to the Base level.

**Goal:** Cheap ensembles (ANM/NMA + PRS) → pocket detection (fpocket) across conformers → persistence features + pLM embeddings → calibrated pocket classifier.

**Currently implemented (Phase-0 scope / Base):**
- Deterministic ANM ensembles (ProDy) targeting ~1 Å backbone RMSD with reproducible seeds.
- Vendored DeepAllo pipeline invoked via `alloflow_lite.deepallo_api` (fpocket subprocess + PLM features + AutoGluon head).
- Cross-conformer residue-set clustering (`alloflow_lite.aggregate`) with optional centroid gating, persistence metrics, and ranked output.
- JSON artifact layout plus evaluation helper (`python -m alloflow_lite.eval`) for top-k/Jaccard metrics against curated residue sets.
- Batch orchestration script (`scripts/run_phase0_benchmark.py`) to compare vendor vs. PoC predictions on multiple targets.

**Phase‑1 objectives (SOTA push):**
- Upgrade the geometric lane with topology on actual 3‑D pocket geometry (alpha/VR complexes, multi-scale PH) and expose interpretable statistics (lifetimes, Betti curves, PH variance). Current implementation gates PH by persistence/energy and logs `ph_stats`; next steps add coordinate-derived topology.
- Retrain and calibrate AutoML heads with stratified cross-target validation (train vs DeepAllo test set), plus optional LambdaRank ensembles. Training/eval now use the vendor MTL manifests (`data/deepallo_train_ids_chains.txt`, `data/deepallo_test_ids_chains.txt`) with `--no-auto-chain` to keep one chain per PDB.
- Extend diagnostics: per-cluster conformer contributions, PH gating signals, failure-mode dashboards, and richer evaluation exports.
- Establish reproducible manifests (train/val/test, remote-homology splits) and external benchmarks beyond DeepAllo.
- Document every experiment in `research_paper/progress_core.md` and keep scripts authoritative for automation.
