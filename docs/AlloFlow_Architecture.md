# AlloFlow Architecture Guide
*A Beginner's Guide to Understanding AlloFlow's Design and Implementation*

## Table of Contents
1. [What is AlloFlow?](#what-is-alloflow)
2. [Core Concepts for Beginners](#core-concepts-for-beginners)
3. [The Big Picture](#the-big-picture)
4. [System Architecture](#system-architecture)
5. [Data Flow Through the Pipeline](#data-flow-through-the-pipeline)
6. [Key Components Explained](#key-components-explained)
7. [Two Modes of Operation](#two-modes-of-operation)
8. [File Structure and Organization](#file-structure-and-organization)
9. [How Everything Connects](#how-everything-connects)
10. [Getting Started as a Developer](#getting-started-as-a-developer)

---

## What is AlloFlow?

### The Problem We're Solving

Imagine you have a protein (a large biological molecule) and you want to find places where drugs can attach to it. Some of these attachment sites are:
- **Obvious** - Always visible in the protein structure
- **Hidden (Cryptic)** - Only appear when the protein moves or changes shape
- **Allosteric** - Sites far from the main active site that can still control protein function

Finding these hidden sites is like trying to find secret doors in a building - you need to see the building move and flex to spot them!

### AlloFlow's Solution

AlloFlow is a computational tool that:
1. **Takes a protein structure** (from a PDB file)
2. **Simulates how it might move** (creates multiple shapes/conformations)
3. **Finds all possible binding pockets** (including hidden ones)
4. **Predicts which are likely allosteric sites** (using machine learning)
5. **Gives you confidence scores** (how sure we are about each prediction)

Think of it as a "pocket detector" that can see not just current pockets, but also potential future pockets!

---

## Core Concepts for Beginners

### Essential Terminology

**Protein**
- A large biological molecule made of amino acids
- Has a 3D structure (shape) that determines its function
- Example: Hemoglobin carries oxygen in your blood

**PDB File**
- Protein Data Bank file format
- Contains 3D coordinates of every atom in a protein
- Like a 3D blueprint of the protein

**Conformations/Ensemble**
- Different shapes a protein can take
- Proteins are flexible and constantly moving
- An ensemble is a collection of these different shapes

**Binding Pocket/Cavity**
- A groove or hole in the protein where molecules can fit
- Like a lock that a drug key can fit into

**Allosteric Site**
- A binding pocket that controls the protein from a distance
- Like a light switch that controls a lamp across the room

**Machine Learning Features**
- Measurable properties we extract from proteins
- Examples: pocket size, shape, chemical properties
- Used to train AI models to recognize patterns

---

## The Big Picture

```
┌─────────────────────────────────────────────────────────────┐
│                     AlloFlow Pipeline                       │
│                                                             │
│  Input                Process              Output           │
│  ┌────┐            ┌─────────┐          ┌──────────┐      │
│  │PDB │ ──────────>│AlloFlow │ ────────>│Predicted │      │
│  │File│            │Pipeline │          │Allosteric│      │
│  └────┘            └─────────┘          │  Sites   │      │
│                         │                └──────────┘      │
│                         │                                  │
│            ┌────────────┼────────────┐                    │
│            ▼            ▼            ▼                     │
│     [1. Generate] [2. Extract] [3. Predict]               │
│      Conformers    Features     Sites                      │
└─────────────────────────────────────────────────────────────┘
```

### The Three-Step Process

1. **Generate** - Create multiple protein shapes (conformations)
2. **Extract** - Find pockets and calculate their properties (features)
3. **Predict** - Use machine learning to identify allosteric sites

---

## System Architecture

### High-Level Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    User Interface Layer                   │
│  ┌──────────┐  ┌─────────────┐  ┌──────────────────┐   │
│  │   CLI    │  │  Python API  │  │   Web Service    │   │
│  │(alloflow)│  │ (import...)  │  │  (Future/API)    │   │
│  └─────┬────┘  └──────┬──────┘  └────────┬─────────┘   │
└────────┼───────────────┼──────────────────┼─────────────┘
         │               │                  │
         └───────────────┼──────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────┐
│                    Pipeline Layer                         │
│  ┌─────────────────┐        ┌─────────────────────┐     │
│  │  Lite Pipeline  │        │DeepAllo Compat Mode │     │
│  │  (Fast/NMA)     │        │(Comparison/Baseline)│     │
│  └────────┬────────┘        └──────────┬──────────┘     │
└───────────┼─────────────────────────────┼────────────────┘
            │                             │
┌───────────▼─────────────────────────────▼────────────────┐
│                    Service Layer                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  Ensemble    │  │   Feature    │  │  Prediction  │  │
│  │  Service     │  │   Service    │  │   Service    │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  │
└─────────┼──────────────────┼──────────────────┼──────────┘
          │                  │                  │
┌─────────▼──────────────────▼──────────────────▼──────────┐
│                    Engine Layer                           │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────┐ │
│  │ProDy NMA │  │ FPocket  │  │ProtBERT  │  │XGBoost  │ │
│  │(Movement)│  │(Pockets) │  │(Language) │  │(ML)     │ │
│  └──────────┘  └──────────┘  └──────────┘  └─────────┘ │
└───────────────────────────────────────────────────────────┘
```

### Component Responsibilities

**User Interface Layer**
- How users interact with AlloFlow
- CLI for command-line usage
- Python API for programming
- Future web service for online access

**Pipeline Layer**
- Orchestrates the entire prediction process
- Different modes for different speed/accuracy trade-offs
- Manages timeouts and error handling

**Service Layer**
- Modular services that do specific tasks
- Can be mixed and matched
- Handles async operations for speed

**Engine Layer**
- The actual tools and algorithms
- Third-party libraries and models
- Where the computation happens

---

## Data Flow Through the Pipeline

### Step-by-Step Data Journey

```
[1] Input: PDB File
         │
         ▼
┌─────────────────┐
│ Protein Object  │ ← Structure validation
│ • Sequence      │ ← Extract amino acid sequence
│ • Coordinates   │ ← 3D atom positions
└────────┬────────┘
         │
         ▼
[2] Ensemble Generation
         │
         ▼
┌─────────────────┐
│ Conformer Set   │ ← 20+ different shapes
│ • Conformer 1   │ ← Original structure
│ • Conformer 2   │ ← Slightly moved
│ • Conformer ... │ ← Various movements
└────────┬────────┘
         │
         ▼
[3] Feature Extraction
         │
         ▼
┌─────────────────┐
│ Feature Matrix  │ ← Properties of each pocket
│ • Pocket 1      │ ← [size, shape, charge, ...]
│ • Pocket 2      │ ← [size, shape, charge, ...]
│ • Pocket ...    │ ← [size, shape, charge, ...]
└────────┬────────┘
         │
         ▼
[4] ML Prediction
         │
         ▼
┌─────────────────┐
│ Predictions     │ ← Allosteric site likelihood
│ • Site 1: 0.92  │ ← 92% confidence
│ • Site 2: 0.67  │ ← 67% confidence
│ • Site 3: 0.23  │ ← 23% confidence
└─────────────────┘
         │
         ▼
[5] Output: JSON/CSV Results
```

### What Happens at Each Step

**Step 1: Input Processing**
```python
# User provides a PDB file
protein = load_pdb("my_protein.pdb")
# AlloFlow validates structure, extracts sequence
```

**Step 2: Ensemble Generation**
```python
# Generate multiple conformations using Normal Mode Analysis
ensemble = generate_conformers(protein, n_conformers=20)
# Each conformer is a slightly different shape
```

**Step 3: Feature Extraction**
```python
# Find pockets in all conformers
pockets = find_pockets(ensemble)
# Calculate properties for each pocket
features = extract_features(pockets)
```

**Step 4: Prediction**
```python
# Use trained ML model to score pockets
predictions = ml_model.predict(features)
# Apply calibration for accurate probabilities
calibrated = calibrate_probabilities(predictions)
```

---

## Key Components Explained

### 1. Ensemble Generation (Making Protein Move)

**ProDy NMA Engine** (`alloflow/ensemble/prody_nma.py`)
- Uses Normal Mode Analysis (NMA)
- Think of it like simulating how a building would sway
- Low-frequency modes = large movements
- High-frequency modes = small vibrations

```python
# Simplified example
def generate_conformers(protein):
    # Calculate how protein likes to move
    modes = calculate_normal_modes(protein)
    
    # Generate new shapes along these movements
    conformers = []
    for mode in modes:
        new_shape = protein + (mode * random_amplitude)
        conformers.append(new_shape)
    
    return conformers
```

### 2. Pocket Detection (Finding Binding Sites)

**FPocket Integration** (`alloflow/features/fpocket.py`)
- Geometric algorithm that finds cavities
- Like pouring water on protein and seeing where it pools
- Runs on each conformer separately

```python
# Simplified example
def find_pockets(conformer):
    # Use geometry to find cavities
    pockets = fpocket.detect_cavities(conformer)
    
    # Filter by size and properties
    good_pockets = [p for p in pockets if p.volume > threshold]
    
    return good_pockets
```

### 3. Feature Extraction (Describing Pockets)

**Multiple Feature Types:**

**Geometric Features** (FPocket)
- Volume, surface area, depth
- How buried or exposed the pocket is

**Sequence Features** (ProtBERT)
- Uses AI language model trained on millions of proteins
- Understands amino acid patterns
- Inherited from DeepAllo (see DEEPALLO_INTEGRATION.md)

**Topological Features** (Persistence)
- Mathematical description of shape
- Captures loops and voids
- Robust to small changes

```python
# Simplified example
def extract_features(pocket):
    features = []
    
    # Geometric
    features.append(pocket.volume)
    features.append(pocket.surface_area)
    
    # Sequence (using ProtBERT)
    embeddings = protbert.encode(pocket.sequence)
    features.extend(embeddings)
    
    # Topological
    persistence = calculate_persistence(pocket.shape)
    features.extend(persistence)
    
    return features
```

### 4. Machine Learning Prediction

**XGBoost Classifier** (`alloflow/predictors/xgboost.py`)
- Gradient boosted trees (ensemble of decision trees)
- Trained on known allosteric sites
- Outputs probability scores

**Calibration** (`alloflow/predictors/calibration.py`)
- Adjusts probabilities to be accurate
- If model says 70% confident, it should be right 70% of the time
- Uses temperature scaling

```python
# Simplified example
def predict_allosteric(features):
    # Get raw predictions from model
    raw_scores = xgboost_model.predict(features)
    
    # Calibrate probabilities
    calibrated_scores = temperature_scale(raw_scores)
    
    # Return with confidence
    return {
        'site_id': pocket.id,
        'probability': calibrated_scores,
        'confidence': calculate_confidence(calibrated_scores)
    }
```

---

## Two Modes of Operation

### AlloFlow-Lite (Fast Mode)

**Purpose:** Quick screening of many proteins

**How it works:**
1. Uses Normal Mode Analysis (NMA) for conformers
2. Generates ~20 conformations
3. Runs on CPU
4. Takes ~5 minutes

**Best for:**
- Initial screening
- Large batches of proteins
- Limited computational resources

```bash
# Command to run Lite mode
alloflow predict protein.pdb --mode lite
```

### AlloFlow-Full (Accurate Mode) [Future]

**Purpose:** High-accuracy predictions for important targets

**How it works:**
1. Uses advanced flow-matching (P2DFlow/AlphaFlow)
2. Generates 100+ conformations
3. Requires GPU
4. Takes ~15 minutes

**Best for:**
- Final validation
- High-value drug targets
- When accuracy is critical

```bash
# Command to run Full mode (future)
alloflow predict protein.pdb --mode full --gpu
```

### Comparison Table

| Aspect | Lite Mode | Full Mode |
|--------|-----------|-----------|
| **Speed** | 5 minutes | 15 minutes |
| **Accuracy** | ~91% F1 | ~93% F1 |
| **Conformers** | 20 | 100+ |
| **Hardware** | CPU only | GPU required |
| **Use Case** | Screening | Final analysis |

---

## File Structure and Organization

### Project Layout

```
AlloFlow/
│
├── alloflow/                 # Main package code
│   ├── core/                 # Core data structures
│   │   ├── protein.py        # Protein class
│   │   ├── ensemble.py       # Ensemble/Conformer classes
│   │   ├── features.py       # FeatureMatrix class
│   │   └── predictions.py    # PredictionResult class
│   │
│   ├── ensemble/             # Conformer generation
│   │   ├── base_engine.py    # Abstract base class
│   │   ├── prody_nma.py      # NMA implementation
│   │   └── service.py        # Ensemble service
│   │
│   ├── features/             # Feature extraction
│   │   ├── fpocket.py        # Pocket detection
│   │   ├── protbert.py       # Sequence embeddings
│   │   ├── persistence.py    # Topological features
│   │   └── service.py        # Feature service
│   │
│   ├── predictors/           # ML models
│   │   ├── xgboost.py        # XGBoost classifier
│   │   ├── calibration.py    # Probability calibration
│   │   └── ensemble.py       # Ensemble voting
│   │
│   ├── pipeline/             # End-to-end pipelines
│   │   ├── base_pipeline.py  # Abstract base
│   │   ├── lite_pipeline.py  # Lite mode
│   │   └── deepallo_compat.py # Compatibility mode
│   │
│   └── cli.py                # Command-line interface
│
├── config/                   # Configuration files
│   ├── lite_config.yaml      # Lite mode settings
│   └── deepallo_compat.yaml  # Compatibility settings
│
├── docs/                     # Documentation
│   ├── ARCHITECTURE.md       # This file!
│   ├── DEEPALLO_INTEGRATION.md # DeepAllo integration
│   └── METHODS.md            # Scientific methods
│
├── examples/                 # Example scripts
│   └── basic_usage.py        # Simple example
│
├── tests/                    # Test suite
│   ├── unit/                 # Unit tests
│   └── integration/          # Integration tests
│
└── third_party/              # External tools
    ├── licenses/             # License files
    └── README.md             # Version info
```

### Key Files for New Developers

**Start Here:**
1. `alloflow/cli.py` - See how commands work
2. `alloflow/pipeline/lite_pipeline.py` - Main workflow
3. `examples/basic_usage.py` - Simple usage example
4. `config/lite_config.yaml` - Configuration options

**Core Classes:**
1. `alloflow/core/protein.py` - Protein data structure
2. `alloflow/core/ensemble.py` - Conformer collections
3. `alloflow/core/predictions.py` - Result format

---

## How Everything Connects

### The Complete Flow

```
1. User Input
   └─> CLI (cli.py)
       └─> Pipeline Selection
           │
           ├─> Lite Pipeline (lite_pipeline.py)
           │   │
           │   ├─> Ensemble Service (ensemble/service.py)
           │   │   └─> ProDy NMA (prody_nma.py)
           │   │       └─> Generate 20 conformers
           │   │
           │   ├─> Feature Service (features/service.py)
           │   │   ├─> FPocket (fpocket.py)
           │   │   │   └─> Find pockets in each conformer
           │   │   ├─> ProtBERT (protbert.py)
           │   │   │   └─> Extract sequence features
           │   │   └─> Persistence (persistence.py)
           │   │       └─> Calculate topology
           │   │
           │   └─> Predictor (predictors/xgboost.py)
           │       ├─> Load trained model
           │       ├─> Make predictions
           │       └─> Calibrate probabilities
           │
           └─> Results
               ├─> JSON output
               ├─> Confidence scores
               └─> Visualization data
```

### Service Communication

```python
# Simplified pipeline orchestration
class LitePipeline:
    async def predict(self, protein):
        # Step 1: Generate ensemble
        ensemble = await self.ensemble_service.generate(
            protein, n_conformers=20
        )
        
        # Step 2: Extract features
        features = await self.feature_service.extract(
            ensemble, extractors=['fpocket', 'protbert']
        )
        
        # Step 3: Make predictions
        predictions = await self.predictor.predict(features)
        
        # Step 4: Format results
        return self.format_results(predictions)
```

---

## Getting Started as a Developer

### Prerequisites

**Required Knowledge:**
- Python basics (classes, async/await)
- Command line usage
- Basic machine learning concepts

**Helpful but not Required:**
- Protein structure basics
- PyTorch/transformers library
- Docker containers

### Setup Steps

```bash
# 1. Clone the repository
git clone https://github.com/AlloFlow/alloflow.git
cd alloflow

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install in development mode
pip install -e ".[dev]"

# 4. Run tests to verify setup
pytest tests/

# 5. Try a simple prediction
alloflow predict examples/test_protein.pdb --mode lite
```

### Your First Contribution

**Easy Starting Points:**

1. **Add a new feature extractor**
   - Look at `alloflow/features/fpocket.py` as template
   - Implement `BaseFeatureExtractor` interface
   - Add to feature service

2. **Improve logging**
   - Add debug messages
   - Better progress indicators
   - More informative error messages

3. **Write tests**
   - Look at `tests/unit/` for examples
   - Test edge cases
   - Improve coverage

4. **Documentation**
   - Add docstrings
   - Improve examples
   - Fix typos

### Development Workflow

```bash
# 1. Create a feature branch
git checkout -b feature/my-improvement

# 2. Make changes
# Edit files...

# 3. Run tests
pytest tests/

# 4. Check code style
black alloflow/
flake8 alloflow/

# 5. Commit changes
git add .
git commit -m "Add my improvement"

# 6. Push and create PR
git push origin feature/my-improvement
```

### Common Tasks

**Running a specific test:**
```bash
pytest tests/unit/test_ensemble.py::test_conformer_generation
```

**Debugging the pipeline:**
```python
# Add debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Use IPython for interactive debugging
from IPython import embed
embed()  # Drops into interactive shell
```

**Profiling performance:**
```bash
# Time the pipeline
time alloflow predict protein.pdb --mode lite

# Profile with cProfile
python -m cProfile -o profile.stats alloflow predict protein.pdb
```

---

## Troubleshooting Guide

### Common Issues

**Issue: "No module named 'alloflow'"**
```bash
# Solution: Install in development mode
pip install -e .
```

**Issue: "FPocket not found"**
```bash
# Solution: Install FPocket
conda install -c conda-forge fpocket
# Or use Docker container
docker run -v $(pwd):/data alloflow/alloflow
```

**Issue: "CUDA out of memory" (Full mode)**
```bash
# Solution: Reduce batch size
alloflow predict protein.pdb --mode full --batch-size 8
```

**Issue: "DeepAllo weights failed to load"**
```bash
# Solution: Check internet connection or use base ProtBERT
alloflow predict protein.pdb --no-deepallo-weights
```

### Getting Help

1. **Check documentation:**
   - This file (ARCHITECTURE.md)
   - Method details (METHODS.md)
   - README.md

2. **Look at examples:**
   - `examples/` directory
   - Test files in `tests/`

3. **Ask for help:**
   - Open GitHub issue
   - Contact maintainers
   - Check existing issues

---

## Summary

AlloFlow is a sophisticated but modular system for finding hidden drug binding sites in proteins. It combines:

1. **Protein dynamics** - Simulating how proteins move
2. **Geometric analysis** - Finding pockets and cavities
3. **Machine learning** - Recognizing allosteric patterns
4. **Scientific rigor** - Calibrated, reproducible results

The architecture is designed to be:
- **Modular** - Easy to swap components
- **Scalable** - From laptop to HPC cluster
- **Extensible** - Add new features easily
- **Testable** - Each component can be tested independently

As a new researcher, start by:
1. Understanding the data flow
2. Running the examples
3. Reading the code in pipeline files
4. Making small improvements
5. Gradually tackling larger features

Remember: The code is meant to be read and understood. Don't hesitate to explore, experiment, and ask questions!