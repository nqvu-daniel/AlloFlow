# AlloFlow Project Plan — Skeleton → Lite → Full

Status: Lite (NMA) in development; Full is a hypothesis (unpinned)

Reality check (2025-02): Only the Phase-0 PoC loop (ANM + DeepAllo aggregation)
is implemented. Everything else in this plan remains prospective work.

## Executive Summary
- Build a non-invasive skeleton that inherits DeepAllo end-to-end behavior while introducing a clean, extendable architecture.
- Implement AlloFlow‑Lite (NMA/ANM-based) as a modular upgrade on top of the skeleton.
- Keep the design pluggable so AlloFlow‑Full (learned ensembles via flow/diffusion) can drop in later without refactoring upstream stages.
- Maintain strict license separation and reproducibility from day one.

## Objectives
- Inherit DeepAllo’s working pipeline and IO contract for pocket prediction.
- Add ensemble dynamics and topological features (GUDHI) in Lite mode.
- Define stable interfaces for ensemble generation, pocketing, features, classification, calibration, and reporting.
- Provide a single CLI/config surface for all modes with deterministic caching.
- Prepare the path to AlloFlow‑Full with a vendor-agnostic learned-ensemble wrapper.

## Scope & Phases
1. Skeleton that proxies DeepAllo predictions (no functional changes).
2. AlloFlow‑Lite: ProDy ANM ensembles, cross-conformer pocket matching, topology features, calibration.
3. AlloFlow‑Full: plug-in for learned ensemble generators (e.g., flow/diffusion models).

## Current Codebase Audit (DeepAllo vendor)
- Location: `vendor/deepallo-main/`
  - `inference.py`: fpocket pockets → ProtBERT-BFD embeddings (transformers) → AutoGluon/XGBoost classifier; downloads HF models.
  - `utils/`: pocket features (19 fpocket descriptors), pocket coordinates (Bio.PDB), sequence index mapping (mmCIF).
  - Data examples: `source_data/` includes ASD file and example PDB/pockets for 3BCR.
- License: GPLv3. We must respect GPL when combining or redistributing.

## Architectural Principles
- Non-invasive vendor integration: call DeepAllo via subprocess initially.
- Clear contracts: implement abstract interfaces to decouple components.
- Single CLI and YAML configs; deterministic runs via seeds and cached artifacts.
- Mode modularity: Lite/Full implement the same interfaces as the skeleton.
- Reproducibility: pinned versions, run manifests, environment files.

## Skeleton = DeepAllo (Fork-In-Tree)

Direction: the skeleton is literally DeepAllo, cloned into a working folder `alloflow/` inside this repo. We will then extend and modify that copy directly.

Implications:
- Create `alloflow/` as a mirror of `vendor/deepallo-main/` (initially identical).
- Preserve DeepAllo LICENSE and notices inside `alloflow/` (GPLv3) and clearly mark modified files going forward.
- Use `alloflow/inference.py` as the baseline entrypoint; evolve it into a parameterized pipeline callable from both CLI and code.

Operational notes (skeleton):
- Inputs: initially hardcoded in `alloflow/inference.py` (`pdb_id`, `chain_id`). We will parameterize them early (CLI flags/env/config) but keep defaults to match DeepAllo.
- Outputs: pockets under `alloflow/data/pockets/<pdb_id>_out/`; predictions printed to stdout (top‑3), plus a JSON/CSV option once we wire it.

Rationale:
- Working “fork-in-tree” keeps development simple (edit in one place) and matches the intent to “use what they did and code on it itself”.

Minimal changes in the first pass:
- Add a thin `main()` in `alloflow/inference.py` that reads `--pdb_id/--chain_id` and calls current logic (preserving default values).
- Factor key blocks into functions (sequence extraction, pocketing, embedding, feature join, prediction) without altering behavior.
- Add an optional `--emit all` flag to dump full pocket scores, enabling ensemble aggregation later.

License considerations:
- Since we modify the copy under `alloflow/`, the modified subtree remains under GPLv3. We keep the original LICENSE in `alloflow/` and annotate modified files with a short header noting changes (no license removal).

## Core Interfaces (stable contracts)
- `EnsembleBackend.generate(pdb: Path, chain: str, n:int, seed:int) -> Ensemble`
- `PocketDetector.detect(struct_or_pdb) -> list[Pocket]`
- `FeatureBackend.extract(pockets, structure, sequence, embeddings) -> np.ndarray`
- `ClassifierBackend.predict(features) -> np.ndarray`
- `Calibrator.apply(probs, validation=None) -> np.ndarray`
- `Aggregator.rank(pockets, probs, strategies) -> list[Prediction]`
- `Reporter.render(preds, artifacts_dir) -> dict`

## AlloFlow‑Lite (NMA/ANM mode)
- Ensemble generation: ProDy ANM (optionally PRS); 20 conformers default; fixed seeds and amplitude scaling.
- Pocketing per conformer: run `fpocket`, cache outputs; extract pocket centers/meshes.
- Pocket clustering/matching across conformers: spatial clustering on centers, optional RMSD/overlap checks; produce pocket clusters.
- Dynamics statistics per cluster: `p_open`, volume/druggability mean/var, extremes, dwell time.
- Features:
  - Reuse DeepAllo: pooled ProtBERT-BFD residue embeddings + 19 fpocket descriptors.
  - Add topology via GUDHI AlphaComplex: vectorize persistence (dims 0/1/2) into fixed-length descriptors.
  - Optional swap-in for ESM-2/ProtT5 embeddings (configurable).
- Prediction:
  - Phase A: compatibility — feed extended vectors through DeepAllo predictor via a mapping/fallback.
  - Phase B: retrain XGBoost/AutoGluon on enhanced features with ASD splits.
- Calibration: temperature scaling on validation; report ECE, reliability plots.
- Outputs: ranked pockets with probabilities and per-cluster dynamics; visuals for pocket evolution and topology.
- Performance: batch conformers; cache embeddings; fpocket parallelization; stage checkpoints.

## AlloFlow‑Full (Flow/Diffusion) — Extension Path
- `full/ensemble_flow.py` implements `EnsembleBackend` using a public learned-ensemble model (e.g., P2DFlow, SE(3)-equivariant diffusion).
- Isolation: separate conda env; subprocess driver; sanity filters (clashes, RMSD bounds) and rejection sampling.
- Sampling plan: 50–100 conformers/protein (start with smaller eval subset).
- Reuse Lite stack: pocketing, clustering, features, calibration, reporting unchanged.
- Evaluation: cryptic‑recall@fixed‑FP, AUPR/ROC, tail-open metrics; compute cost vs performance.

## Licensing & Compliance
- DeepAllo is GPLv3. Our code must be GPL-compatible when combined.
- Tactics:
  - Keep vendor code unmodified under `vendor/deepallo-main`.
  - Prefer subprocess invocation to reduce tight linkage.
  - Mark DeepAllo-dependent features as optional; document license implications.
- Third-party notices:
  - `fpocket`/`mdpocket` (MIT), `ProDy` (MIT), `GUDHI`, `AutoGluon`, `transformers`, `xgboost`, `biopython`.

## Environments & Reproducibility
- Env files:
  - `envs/deepallo.yaml`: Python 3.11, PyTorch 2.2+, CUDA 11.8+, AutoGluon, transformers, xgboost.
  - `envs/enhanced.yaml`: add `prody`, `gudhi`, `mdtraj` (optional), `biopython`.
  - `envs/full.yaml`: flow/diffusion deps (TBD).
- Caching:
  - HF cache (`HF_HOME`), embeddings cache, `fpocket` outputs per conformer; hashed by inputs.
- Determinism: global seeds; pinned versions; run manifests with package versions and artifact hashes.
- CI:
  - Pre-commit (present). Add smoke tests for adapters and utilities; optional `3BCR` run if `fpocket` present.

## Validation & Metrics
- Baseline replication: verify DeepAllo predictions on 3BCR, document outputs.
- Lite targets:
  - F1 ≥ 0.91 (vs 0.8966 baseline), ECE < 0.10, runtime ≤ 5 min/protein.
  - Improved cryptic-pocket recall at fixed false positives.
- Full targets:
  - Head-to-head vs Lite at fixed FP; cost vs performance profiles.

## Risks & Mitigations
- ProDy/fpocket availability: fallback RMSD perturbations; MDAnalysis alternatives.
- Memory/time: conformer batching; reduce counts; cache aggressively.
- Licensing: optional DeepAllo usage; clear user messaging; subprocess boundaries.

## Deliverables
- Skeleton package with CLI, configs, DeepAllo adapter (subprocess), docs.
- Lite mode implementation: ANM ensemble, clustering, topology, calibration, end-to-end inference.
- Full mode stubs + sampling harness; small-scale test readiness.
- Evaluation suite and documentation.

## Timeline (High-Level)
- Week 1 (Skeleton + Foundations)
  - Day 1: Vendor smoke test (3BCR).
  - Day 2: Package scaffold; CLI; DeepAllo subprocess adapter; configs.
  - Day 3: Core interfaces/types; IO and caching primitives.
  - Day 4: Docs and pre-commit/tests setup.
- Week 2 (Lite Mode)
  - Day 1–2: ProDy ANM backend + caching; per-conformer pocketing.
  - Day 3: Pocket clustering/matching; dynamics stats.
  - Day 4: GUDHI topology features, vectorization.
  - Day 5: Calibration; end-to-end Lite inference.
- Week 3 (Training + Eval)
  - Day 1–2: Retrain XGBoost/AutoGluon on enhanced features; calibration.
  - Day 3–4: Eval suite; reliability plots; cryptic recall.
  - Day 5: Optimization and refactors.
- Week 4 (Full Mode Prep)
  - Day 1–2: Flow wrapper stub; env isolation; sample driver.
  - Day 3–5: Small-scale sampling; head-to-head harness wiring.

## Immediate Next Steps (Plan-Only)
- Do not edit vendor code yet.
- Prepare skeleton files and CLI that proxy to DeepAllo (when we move beyond plan).
- Define interface stubs and config schema.
- Draft environment YAMLs and caching policy.

## References & Evidence
- DeepAllo (Bioinformatics): DOI 10.1093/bioinformatics/btaf294 (Crossref validated). Baseline approach and performance claims.
- ProDy ANM/NMA for protein dynamics: methodology widely adopted; plan leverages ANM for efficient conformer generation.
- GUDHI for persistent homology: AlphaComplex suitable for 3D molecular point clouds; adds topological features.
- Local docs (this repo):
  - `docs/METHODS_LITE.md` — NMA/PRS ensembles, fpocket, persistence, calibrated classifier.
  - `docs/METHODS_FULL.md` — learned ensembles, sampling, evaluation vs Lite.
  - `research_paper/PAPER_RELATIONSHIP_DOCUMENTATION.md` — clarifies AlloFlow vs AlloFlow‑Lite roles.

---
This plan is intentionally implementation-ready while keeping the current step plan-only. When greenlit, we will scaffold the package and CLI without modifying the vendor, then proceed to Lite mode.

## DeepAllo Integration Details (Use, Then Extend)

We will “use what DeepAllo did” as-is for prediction and extend it with an ensemble layer that requires no changes to the vendor code. Key facts and extension points:

- Entry we will call: `vendor/deepallo-main/inference.py` (modern path using HF models + AutoGluon)
  - Inputs are hardcoded at top (`pdb_id = "3BCR"`, `chain_id = "A"`), and `pdb_path = ./data/pdbs/<pdb_id>.pdb`.
  - If `pdb_path` exists, it will not re-download from RCSB.
  - It runs `fpocket`, builds pocket residue index sets, computes ProtBERT embeddings at residue level, aggregates to pocket-level, concatenates fpocket descriptors, and predicts with AutoGluon XGBoost.
  - It prints top3 as tuples: `(probability, pocket_residue_indices)`.

### Minimal Extension Strategy (No Retraining)

Goal: Run DeepAllo repeatedly on an ensemble of NMA conformers and aggregate predictions to improve robustness, without changing vendor code or model weights.

Steps per conformer c:
- Write conformer PDB as `vendor/deepallo-main/data/pdbs/3BCR.pdb` (reuse the default id) with target `chain_id = 'A'` (or normalize chain labels when writing the PDB).
- Remove stale pockets: delete `vendor/deepallo-main/data/pockets/3BCR_out` if present.
- Execute `python inference.py` in `vendor/deepallo-main/` as a subprocess; capture stdout.
- Parse `top3` prints: collect `(probability, pocket_residue_indices)` and retain the full pocket list order if available (optional: instrument parsing to capture all probabilities by slightly adapting the execution, see below).
- Compute pocket centers for this conformer using `utils/pocket_coordinates.py` over the generated `./data/pockets/3BCR_out/pockets/*.pdb` and the conformer PDB; store centers for cross-conformer matching.

Pocket matching across conformers:
- Extract centers for every pocket in every conformer; stack into a point set with attributes `(conformer_id, pocket_id, prob)`.
- Cluster by spatial proximity using DBSCAN or agglomerative clustering (e.g., epsilon 3.5–4.0 Å) to form “pocket clusters”.
- For each cluster, aggregate probabilities across conformers using one of:
  - mean-prob (default),
  - max-prob,
  - soft-vote with temperature scaling,
  - p_open-weighted mean (weight by fraction of conformers where pocket appears).
- Rank clusters by aggregated scores; return cluster representatives (e.g., highest-prob pocket instance or centroid).

Outputs (ensemble layer):
- Clustered, ranked pockets with aggregated probabilities.
- Per-cluster metadata: `p_open`, volume/druggability stats (mean/var), conformity metrics (e.g., center variance).
- Keep DeepAllo’s original per-conformer top‑3 for traceability.

Execution options to avoid editing vendor code:
- Preferred: Create a temporary copy `_inference_temp.py` of `inference.py` with replaced `pdb_id`/`chain_id` if needed for non‑A chains, run it, then delete it. Original vendor files remain unmodified.
- Alternative: Always map input to `3BCR/A` by writing the correct chain label and PDB filename; no changes or temp files needed.

Note on full probability vectors:
- `inference.py` prints only top3 by default. If full vectors are needed for better aggregation (beyond top3), we will run a temp-script variant that prints the entire `y_pred` aligned to pocket order (still leaving original vendor code untouched).

### Optional Retraining (Augmented Feature Set)

If we choose to extend features beyond ensemble aggregation:
- Add topological features (GUDHI AlphaComplex persistence) and dynamics statistics (e.g., `p_open`, volume variance) to each pocket cluster’s vector.
- Retrain XGBoost/AutoGluon on ASD with the extended feature schema to fully leverage new signals.
- Maintain a calibrated variant (temperature scaling) with ECE < 0.10.

### Why This Matches “Use and Extend”
- We do not change vendor logic; we orchestrate it multiple times on generated conformers and add a post‑processing ensemble layer.
- Vendor separation preserved (GPL compliance): we run as a subprocess; we may generate a temporary copy only for parameterization and delete it post‑run.
- All new logic (ensembles, clustering, aggregation, calibration) lives outside `vendor/` and can be disabled to reproduce pure DeepAllo.
