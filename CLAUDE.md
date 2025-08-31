# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AlloFlow is a computational framework for allosteric and cryptic pocket discovery in proteins. The project is currently in development phase, building enhanced capabilities on top of DeepAllo's proven baseline (89.66% F1 score).

**Current Status**: The repository contains a scaffold implementation and a detailed implementation plan (`IMPLEMENTATION_PLAN.md`) that builds AlloFlow as an enhanced wrapper around DeepAllo rather than from scratch.

## Implementation Strategy

### Core Philosophy
- **Build on DeepAllo**: Use working DeepAllo baseline (`vendor/deepallo-main/`) as foundation
- **Add Enhancements**: Ensemble dynamics (ProDy NMA) + topological features (persistence diagrams) 
- **Modular Design**: Clean separation between baseline and new contributions
- **Research Integrity**: No fallbacks, transparent methodology, calibrated probabilities

### Architecture Overview

```
Enhanced AlloFlow Pipeline:
PDB → NMA Ensemble → DeepAllo (on each conformer) → 
      Persistence Features → Enhanced Prediction → Calibration → Results
```

## Current Repository Structure

### Working Components
- **`vendor/deepallo-main/`** - Functional DeepAllo implementation (AGPL-3.0)
- **`IMPLEMENTATION_PLAN.md`** - Detailed 6-day implementation roadmap
- **`alloflow/`** - Reference scaffold (not executable)
- **`docs/`** - Architecture and integration documentation

### Development Commands

```bash
# Test DeepAllo baseline (required first step)
cd vendor/deepallo-main/
python inference.py

# Install development dependencies
pip install -e ".[dev]"

# Run tests (when implemented)
pytest tests/

# Code formatting
black alloflow/
isort alloflow/

# Type checking
mypy alloflow/

# Linting
flake8 alloflow/
```

### Implementation Timeline (from IMPLEMENTATION_PLAN.md)

**Phase 1** (Day 1): DeepAllo validation and setup
**Phase 2** (Days 2-3): Core components - NMA ensemble, persistence features, calibration  
**Phase 3** (Day 4): Integration pipeline in `alloflow_impl/`
**Phase 4** (Day 5): Enhanced model training
**Phase 5** (Day 6): Comparative evaluation

## Key Dependencies and Tools

### Required for Implementation
- **ProDy** (MIT) - NMA ensemble generation: `pip install prody`
- **GUDHI/Ripser** - Persistence diagrams: `pip install gudhi ripser`  
- **DeepAllo requirements** - Already in `vendor/deepallo-main/requirements.txt`

### DeepAllo Integration
- **License**: AGPL-3.0 (containerized/subprocess only, never vendored)
- **Models**: Downloads from HuggingFace (`cosbi-ku/deepallo-mtl`)
- **Usage**: Wrapper approach preserves original code

### File Locations for New Implementation
- Create: `alloflow_impl/` (new implementation directory)
- Reference: `alloflow/` (scaffold for interfaces and structure)
- Config: `config/lite_config.yaml` (configuration templates)

## Research Integrity Requirements

**Critical**: This project follows strict research integrity protocols:

1. **No fallbacks** - Report failures, don't swap metrics post-hoc
2. **Transparent splits** - Protein-wise grouping, family-wise holdouts (≤40% identity)  
3. **Calibration mandatory** - Report ECE/Brier + reliability diagrams
4. **Reproducibility** - Pin environments, seeds, third-party versions
5. **License compliance** - DeepAllo (AGPL) containerized, never vendored
6. **Negative results** - Document and publish failures with equal prominence

## Core Implementation Files

### Planned Structure (alloflow_impl/)
Based on IMPLEMENTATION_PLAN.md, the new implementation will consist of:

- **`ensemble_generator.py`** (~100 lines) - ProDy NMA wrapper
- **`deepallo_wrapper.py`** (~150 lines) - DeepAllo integration  
- **`persistence_features.py`** (~100 lines) - Topological features
- **`calibration.py`** (~50 lines) - Temperature scaling
- **`enhanced_pipeline.py`** (~150 lines) - Main orchestration

### Scaffold Reference (Archived)
The original scaffold has been archived but provides useful patterns:

- **`archive/scaffold_reference/`** - Archived original scaffold
- **`useful_stuff_from_old_scaffold.md`** - Mining guide for useful patterns
- **Key Data Structures**: Protein, Ensemble, FeatureMatrix classes with validation
- **Patterns**: Base classes, async patterns, validation logic

### Target Evaluation Metrics
- **F1 Score**: Target 91%+ (vs DeepAllo's 89.66%)
- **Cryptic Recall**: Find ≥1 cryptic site missed by DeepAllo
- **ECE**: < 0.10 (well-calibrated probabilities)
- **Runtime**: < 5 minutes per protein (acceptable for drug discovery)

## Documentation and Architecture

### Key Documentation Files
- **`docs/AlloFlow_Architecture.md`** - Comprehensive beginner's guide
- **`docs/DEEPALLO_INTEGRATION.md`** - Detailed DeepAllo integration
- **`IMPLEMENTATION_PLAN.md`** - Complete development roadmap
- **`docs/INTEGRITY_CHARTER.md`** - Research integrity protocols

### Important Notes
- **Original scaffold** archived to `archive/scaffold_reference/` - mine for patterns
- **Implementation focus**: Build working system in `alloflow_impl/`
- **DeepAllo baseline**: Test in `vendor/deepallo-main/` first
- **Research paper**: Available in `research_paper/alloflow.md`
- **Mining guide**: `useful_stuff_from_old_scaffold.md` catalogs valuable patterns