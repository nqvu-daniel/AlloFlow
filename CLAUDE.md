# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Context

This is the **AlloFlow-Lite (NMA mode)** research project - a **Phase 0 proof-of-concept** for ensemble-aware allosteric site prediction. The goal is to develop working scientific code that integrates:
- **DeepAllo baseline** (ProtBERT + fpocket + AutoGluon)
- **ProDy ANM ensembles** for conformational sampling
- **Ensemble aggregation** via pocket matching and voting
- **Systematic evaluation** on benchmark proteins

**Current Phase**: Minimal proof of concept to validate that ensemble aggregation improves upon single-structure baseline before proceeding to full AlloFlow-Lite architecture.

## Implementation Assessment: Solid Phase‑0 Foundation with Open Gaps ⚠️

### Built vs. Planned

The current `alloflow_lite/` package expands the minimalist four-script POC into a reusable module set, but it is still **Phase‑0 research code**. Treat it as a living prototype with active experiments rather than a complete system.

#### Plan (task.md excerpt)
```python
poc/
├── ensemble_generator.py
├── deepallo_runner.py
├── aggregator.py
└── poc.py
```

#### Present layout
```python
alloflow_lite/
├── deepallo_api.py
├── anm.py
├── aggregate.py
├── eval.py
├── poc.py
└── invariants.py
```

### Strengths
- **DeepAllo fidelity** with added caching/mmCIF fallback keeps results aligned with the vendor baseline.
- **ANM ensembles** are reproducible and ProDy‑2.4 compatible.
- **Automation** via `scripts/run_phase0_autoeval.py` covers download → vendor → PoC → evaluation for the full DeepAllo test set (42 targets).

### Active Limitations
- AutoML head needs retraining for multi‑conformer fused features.
- Scores may lack calibration across targets.
- Benchmark coverage remains narrow (a handful of ASD proteins); broader validation is pending.
- Testing is minimal (smoke tests only); no CI/regression safety net.

Keep these caveats visible when proposing work or evaluating success criteria.

## Research Software Engineering Assessment

Strengths:
- Maintains vendor fidelity while adding ergonomics (caching, mmCIF fallback, automation scripts).
- Deterministic seeds and metadata dumps support reproducible experiments.
- Test artifacts live under `test_results/…`, which keeps manual analyses organized.

Gaps to track:
- Automated testing is limited to two smoke tests; refactors in `aggregate.py` / `deepallo_api.py` should come with targeted tests.
- Performance assumptions are tuned for the ASD subset; larger panels may reveal bottlenecks (fpocket runtime, HF downloads).
- Error surfaces still lean on generic `RuntimeError`; consider wrapping long vendor calls with remediation hints when touching those areas.

## Final Research Assessment

**Status (2025‑09‑19): Phase‑0 pipeline online, scoring via AutoML head.**

We can generate ANM ensembles, wrap DeepAllo, and auto-run the full 42-target DeepAllo test set with evaluation summaries. However, the current ranking heuristics rarely beat the vendor on top‑k metrics, so Gate‑0 remains open.

**Immediate priorities**
1. Retrain the AutoML head on fused multi‑conformer features and validate Phase‑0 top‑k vs vendor.
2. Extend evaluator diagnostics (conformer attribution, score breakdowns) for faster failure analysis.
3. Only expand benchmarks or start Phase 1 once the AutoML results are locked and documented in `research_paper/progress.md`.
4. When editing `research_paper/progress.md`, append new dated updates—never rewrite earlier entries.

## Common Development Commands

### Environment Setup
```bash
# Create conda environment
conda create -n alloflow python=3.11
conda activate alloflow

# Install dependencies
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-lite-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu128
conda config --add channels conda-forge  # once per machine
conda install prody=2.6.1 fpocket

# Optional: prefetch HF weights to avoid repeated downloads
huggingface-cli download cosbi-ku/deepallo-mtl --local-dir models/deepallo --local-dir-use-symlinks False
huggingface-cli download danielqvu/deepallo-automl --local-dir models/autogluon --local-dir-use-symlinks False

# Install git hooks
pre-commit install
```

### Testing
```bash
# Run smoke tests
PYTHONPATH=. pytest tests/test_aggregate_smoke.py tests/test_eval_smoke.py

# Or with PYTHONPATH exported
export PYTHONPATH=$PWD
pytest tests/
```

### Code Quality
```bash
# Format code
black .
isort .

# Lint
flake8

# Type check (limited scope)
mypy --pretty alloflow_lite/
```

### Phase 0 PoC Usage
```bash
# Single target run
python -m alloflow_lite.poc --pdb path/to/3BCR.pdb --chain A --out ./runs/3BCR_A --n 8

# Batch benchmark
python scripts/run_phase0_benchmark.py --targets 3BCR:A --cpu --local

# Evaluation
python -m alloflow_lite.eval --aggregate ./runs/3BCR_A/aggregate.json --baseline ./runs/3BCR_A/results/conformer_base.json --truth path/to/3BCR_truth.json

# Batch evaluation
PYTHONPATH=$PWD python scripts/run_phase0_eval.py --topk 1,3 --out test_results/phase0_eval.json

# End-to-end autoeval (download → benchmark → eval)
PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu --local --topk 1,3 --out test_results/phase0_eval.json
```

### AutoML Head Training
```bash
# CPU training with 5-fold CV (prevents overfitting)
PYTHONPATH=$PWD python scripts/train_automl_head.py \
  --poc-root test_results/POC_alloflow \
  --truth-root test_results/ground_truth \
  --out-dir models/autogluon/alloflow_mode \
  --jaccard 0.4 --num-bag-folds 5 --exclude-nn

# GPU training (accelerates LightGBM, XGBoost, CatBoost)
PYTHONPATH=$PWD python scripts/train_automl_head.py \
  --poc-root test_results/POC_alloflow \
  --truth-root test_results/ground_truth \
  --out-dir models/autogluon/alloflow_mode_gpu \
  --jaccard 0.4 --num-bag-folds 5 --exclude-nn --num-gpus 1

# Key options:
#   --num-gpus 1        : Enable GPU for LightGBM, XGBoost, CatBoost (requires CUDA)
#   --exclude-nn        : Exclude neural nets (recommended for <500 samples)
#   --num-bag-folds 5   : Use 5-fold CV bagging (prevents overfitting)
```

## Architecture Overview

### Core Modules (`alloflow_lite/`)
- **`deepallo_api.py`**: Clean JSON wrapper around vendored DeepAllo pipeline. Maintains exact scientific fidelity while providing configurable API
- **`anm.py`**: ProDy ANM-based conformational sampling with deterministic seeding and RMSD targeting
- **`aggregate.py`**: Cross-conformer pocket clustering using residue set overlap and centroid distance
- **`eval.py`**: Evaluation utilities for comparing aggregate vs baseline predictions using top-k and Jaccard metrics
- **`poc.py`**: Phase-0 orchestrator that runs the full ANM → DeepAllo → aggregate pipeline
- **`invariants.py`**: Validation tools for pocket mapping and clustering quality assessment

### Scripts (`scripts/`)
- **`run_phase0_benchmark.py`**: Automated batch runner comparing vendor DeepAllo vs PoC on multiple targets
- **`run_phase0_eval.py`**: Batch evaluation script that processes multiple target results
- **`run_phase0_autoeval.py`**: Combined benchmark + evaluation workflow

### Dependencies
- **Core scientific stack**: PyTorch, transformers, AutoGluon, scikit-learn
- **Structural biology**: ProDy (ANM), Biopython (structure parsing)
- **External tools**: fpocket (pocket detection - installed via conda)
- **Vendor baseline**: DeepAllo in `vendor/deepallo-main/` (GPLv3, subprocess invocation)

### Data Flow
1. **Input**: PDB structure + chain specification
2. **ANM Sampling**: Generate N conformers with target RMSD (~1Å)
3. **Pocket Detection**: Run fpocket + DeepAllo on each conformer
4. **Aggregation**: Cluster pockets across conformers using residue overlap
5. **Output**: Ranked pocket clusters with provenance metadata

### Key Design Principles
- **Research-first**: Optimized for systematic experimentation, not production
- **Scientific fidelity**: Maintains exact vendor pipeline accuracy
- **Reproducibility**: Deterministic seeding throughout pipeline
- **Modularity**: Clean separation allows testing different hypotheses
- **Vendor isolation**: DeepAllo remains unmodified, invoked via subprocess
