# AlloFlow: Dual-Mode Allosteric Site Prediction

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

AlloFlow is a dual-mode computational framework for allosteric and cryptic pocket discovery in proteins. It combines ensemble generation with machine learning to predict allosteric sites through two complementary approaches:

- **AlloFlow-Lite**: Fast screening using Normal Mode Analysis (NMA) and Perturbation Response Scanning (PRS) with ProDy
- **AlloFlow-Full**: High-accuracy predictions using flow-matched conformational sampling (P2DFlow/AlphaFlow)

> **Integrity first.** This is a research science project. Absolutely **no fallbacks**, no cherry-picking, and no silent deviations. Negative or null results are reported. See `docs/INTEGRITY_CHARTER.md`.

## Features

- **Dual-mode architecture** balancing speed vs accuracy
- **Physics-informed ensemble generation** using NMA or flow matching
- **Multi-modal feature extraction** (geometric, sequence-based, topological)
- **Calibrated probability outputs** with uncertainty quantification
- **Scientific rigor** following reproducibility best practices
- **Production-ready** with async processing and containerization support

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/AlloFlow/alloflow.git
cd alloflow

# Install in development mode
pip install -e .

# Install mode-specific dependencies
pip install -e ".[lite]"     # For Lite mode (CPU-only)
pip install -e ".[full]"     # For Full mode (requires GPU)
```

### Basic Usage

```bash
# Predict allosteric sites using Lite mode (uses DeepAllo weights by default)
alloflow predict protein.pdb --mode lite --output results.json

# Use DeepAllo compatibility mode for direct comparison
alloflow predict protein.pdb --mode deepallo_compat --output deepallo_results.json

# Generate configuration file
alloflow generate-config config.yaml --mode lite

# Validate protein structure
alloflow validate protein.pdb

# Show configuration info
alloflow info
```

### Python API

```python
import asyncio
from alloflow.pipeline.lite_pipeline import LitePipeline
from alloflow.utils.validation import create_protein_from_pdb
from config.settings import AlloFlowSettings

async def predict_allosteric_sites():
    # Load configuration
    settings = AlloFlowSettings.load_from_yaml("config/lite_config.yaml")
    
    # Create protein from PDB file
    protein = create_protein_from_pdb("examples/protein.pdb")
    
    # Initialize pipeline
    pipeline = LitePipeline(settings.dict())
    
    # Run prediction
    result = await pipeline.predict(protein)
    
    # Display results
    print(f"Found {len(result.site_predictions)} allosteric sites")
    for site in result.get_top_sites(5):
        print(f"Site {site.site_id}: {site.probability:.3f}")
    
    # Cleanup
    await pipeline.cleanup()

# Run prediction
asyncio.run(predict_allosteric_sites())
```

## Architecture

For a complete understanding of AlloFlow's design and implementation, see **[docs/AlloFlow_Architecture.md](docs/AlloFlow_Architecture.md)** - our comprehensive guide for new researchers.

### Core Components

- **`alloflow.core`**: Data structures (Protein, Ensemble, FeatureMatrix, PredictionResult)
- **`alloflow.ensemble`**: Ensemble generation engines (ProDy NMA, P2DFlow, AlphaFlow)  
- **`alloflow.features`**: Feature extraction (FPocket, ProtBERT, persistence)
- **`alloflow.predictors`**: ML models (XGBoost with calibration, ensemble voting)
- **`alloflow.pipeline`**: End-to-end orchestration (Lite/Full modes)

### Legacy Structure
- `alloflow_lite/` — Legacy design notes (now implemented in `alloflow/`)
- `alloflow_full/` — Legacy design notes for Full mode (now implemented)
- `datasets/` — Target curation, splits, and leakage control
- `evals/` — Evaluation protocol, metrics, plots, and baseline expectations
- `third_party/` — Vendor/wrapping policy, licenses, and integration notes
- `docs/` — Protocols, limitations, model card, reproducibility, and figure checklist
- `ci/` — CI principles and gold-set design
- `scripts/` — Helper scripts and utilities

### Pipeline Modes

| Mode | Ensemble Method | Runtime | Accuracy | Use Case |
|------|----------------|---------|----------|----------|
| **Lite** | ProDy NMA + DeepAllo weights | < 5 min | 85-87% F1 | High-throughput screening with dynamics |
| **DeepAllo Compat** | Single structure + DeepAllo weights | < 2 min | 89.66% F1 | Direct DeepAllo comparison |
| **Full** | Flow matching | 8-10 min | 89-92% F1 | Detailed analysis |

## Configuration

AlloFlow uses YAML configuration files with Pydantic validation:

```yaml
# config/lite_config.yaml
mode: lite
max_runtime: 300

ensemble_engine: prody_nma
n_conformers: 20
ensemble_params:
  n_modes: 20
  cutoff: 15.0
  temperature: 300.0

feature_extractors:
  - fpocket
  - protbert
  - persistence

prediction_model: xgboost
calibration_required: true
```

## Scientific Integrity

AlloFlow follows strict research integrity protocols:

- **No fallbacks**: Report failures transparently, don't swap metrics post-hoc
- **Transparent splits**: Protein-wise grouping with remote homology holdouts
- **Calibration mandatory**: Report ECE/Brier + reliability diagrams
- **Reproducibility**: Pin environments, seeds, and dependency versions
- **License compliance**: GPL components containerized, never vendored

## Performance Targets

- **Lite Mode**: < 5 minutes for 300-residue proteins
- **Full Mode**: 8-10 minutes on A100 GPU
- **Calibration**: ECE < 0.10 on holdout sets
- **Accuracy**: 85-87% F1 (Lite), 89-92% F1 (Full)

## Dependencies

### Core Requirements
- Python 3.9+
- NumPy, SciPy, Pandas
- Scikit-learn, XGBoost
- Pydantic, PyYAML

### Lite Mode
- ProDy (NMA)
- Biopython
- Transformers (ProtBERT)
- Ripser (persistence)

### Full Mode  
- PyTorch, PyTorch Geometric
- OpenMM (structure refinement)
- MDTraj (trajectory analysis)

### External Tools
- FPocket (cavity detection)
- DeepAllo (containerized)
- PASSer2.0, PocketMiner

## Development

### Setup Development Environment

```bash
# Install development dependencies
pip install -e ".[dev]"

# Setup pre-commit hooks
pre-commit install

# Run tests
pytest tests/

# Run type checking
mypy alloflow/

# Format code
black alloflow/ tests/
isort alloflow/ tests/
```

### Testing

```bash
# Unit tests
pytest tests/unit/

# Integration tests (requires external tools)
pytest tests/integration/ -m "not slow"

# Full test suite
pytest tests/ --cov=alloflow
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**Note**: This is a research tool. While we strive for accuracy, predictions should be validated experimentally for critical applications.
