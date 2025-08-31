# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AlloFlow is a dual-mode computational framework for allosteric and cryptic pocket discovery in proteins. It combines ensemble generation with machine learning to predict allosteric sites through two complementary approaches:

- **AlloFlow-Lite**: Fast screening using Normal Mode Analysis (NMA) and Perturbation Response Scanning (PRS) with ProDy
- **AlloFlow-Full**: High-accuracy predictions using flow-matched conformational sampling (P2DFlow/AlphaFlow)

This is a **research science project** with strict integrity requirements - no fallbacks, cherry-picking, or silent deviations are permitted.

## Architecture

### Core Components
- `alloflow_lite/` - Fast NMA/PRS-based ensemble generation and pocket analysis
- `alloflow_full/` - Advanced flow-matching ensemble generation for high accuracy
- `datasets/` - Target curation, splits, and leakage control
- `evals/` - Evaluation protocols, metrics, and baseline comparisons
- `third_party/` - External tool integration with license management
- `docs/` - Research protocols, limitations, and reproducibility documentation
- `ci/` - Continuous integration with gold set validation
- `scripts/` - Helper utilities for pipeline execution

### Key Python Modules
- `ensemble_nma.py` - ProDy-based normal mode analysis and conformational sampling
- `pocketing_fpocket.py` - fpocket integration for cavity detection across ensembles
- `plm_features.py` - Protein language model (ESM-2/ProtT5) feature extraction
- `pipeline.py` - Main prediction pipeline coordinating all components
- `model.py` - XGBoost/LightGBM classifier with calibration
- `calibration.py` - Temperature scaling for probability calibration
- `generator_wrapper.py` - Interface for flow-matching models (P2DFlow/AlphaFlow)
- `sanity_checks.py` - Quality control for generated ensembles

## Research Integrity Requirements

**Critical**: This project follows strict research integrity protocols defined in `docs/INTEGRITY_CHARTER.md`:

1. **No fallbacks** - Report failures, don't swap metrics post-hoc
2. **Transparent splits** - Protein-wise grouping, family-wise holdouts (≤40% identity)
3. **Calibration mandatory** - Report ECE/Brier + reliability diagrams
4. **Reproducibility** - Pin environments, seeds, third-party versions
5. **License compliance** - See `third_party/VENDORING_POLICY.md`
6. **Negative results** - Document and publish failures with equal prominence

## Development Workflow

### Implementation Order
1. **Lite Track First** - Complete AlloFlow-Lite before attempting Full mode
2. **Pre-register protocols** - Update `docs/PROTOCOLS.md` before major changes
3. **Validate on gold set** - Use 3-protein CI test set for rapid validation
4. **Family-wise evaluation** - Final metrics require remote homology holdouts

### Key Dependencies
- **ProDy** (MIT) - Normal mode analysis and perturbation response
- **fpocket** (MIT) - Pocket detection across conformational ensembles
- **ESM-2/ProtT5** - Protein language model embeddings
- **XGBoost/LightGBM** - Calibrated classification
- **P2DFlow/AlphaFlow** - Flow-matching ensemble generation (Full mode only)

### License Considerations
- **GPL tools** (e.g., DeepAllo) must be containerized/subprocess - never vendor into permissive repo
- Pin exact versions/commits in `third_party/README.md`
- Store license texts in `third_party/licenses/NOTICE`

## Evaluation Standards

### Required Metrics
- **Performance**: AUPR, ROC-AUC, Top-k@{1,3}, cryptic-recall@fixed-FP
- **Calibration**: ECE (Expected Calibration Error), Brier score, reliability diagrams
- **Computational**: Wall-clock time, GPU-hours

### Baseline Comparisons
- Single-structure fpocket and P2Rank
- PASSerRank (allosteric prediction)
- PocketMiner (cryptic pocket detection)

### Acceptance Criteria
- **Lite**: Improve Top-k hit-rate over baselines on ≥2/3 canonical cryptic targets
- **Full**: Demonstrate cryptic-recall improvement over Lite on at least one target
- **Calibration**: ECE < 0.10 on holdout set
- **Reproducibility**: `make eval-lite` runs end-to-end in Docker

## Target Proteins
Initial evaluation focuses on well-characterized cryptic/allosteric systems:
- PTP1B (cryptic pocket in cosolvent MD)
- SARS-CoV-2 Main Protease (Mpro) - lateral pocket dynamics  
- β2-adrenergic receptor - ligand-induced allosteric pockets

See `datasets/targets.yaml` for complete target specifications.

## File Naming Conventions
- Configuration files: `configs/*.yaml`
- Results: `results/figures/`, `results/tables/`, `results/checkpoints/`
- Documentation: `docs/METHODS_LITE.md`, `docs/METHODS_FULL.md`
- CI validation: `ci/goldset_design.md`

## Important Notes
- This is a **text-only scaffold** - no executable code exists yet
- All implementations must follow pre-registered protocols in `docs/PROTOCOLS.md`
- Any deviations from planned methods must be documented with timestamps and rationale
- Focus on scientific rigor over performance optimization
- fetch online sources to confirm. use mcp if needed