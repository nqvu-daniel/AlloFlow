# Useful Patterns from Old Scaffold

This document catalogs the valuable patterns, data structures, and implementations from the archived scaffold (`archive/scaffold_reference/`) that can be mined for the `alloflow_impl/` development.

**Note**: The old scaffold was a "build from scratch" approach. We've moved to building on DeepAllo, but these patterns are still valuable for data structures and interfaces.

---

## 🏗️ **Core Data Structures (Highly Valuable)**

### Protein Class (`core/protein.py`)

**What's Useful:**
- Excellent Pydantic validation patterns
- Comprehensive amino acid sequence validation
- 3D coordinate validation with numpy
- Metadata handling for PDB properties

**Key Patterns to Copy:**
```python
class Protein(BaseModel):
    pdb_id: str = Field(..., description="PDB identifier")
    sequence: str = Field(..., min_length=10, description="Single-letter amino acid sequence")
    structure: np.ndarray = Field(..., description="3D coordinates (N, 3)")
    chain_id: str = Field("A", description="Chain identifier")
    
    @validator("sequence")
    def validate_sequence(cls, v: str) -> str:
        valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
        if not all(aa in valid_aa for aa in v):
            raise ValueError(f"Invalid amino acid characters")
        return v.upper()
        
    @validator("structure") 
    def validate_structure(cls, v: np.ndarray) -> np.ndarray:
        if v.ndim != 2 or v.shape[1] != 3:
            raise ValueError("Structure must have shape (N, 3)")
        return v
```

**Use For**: Data validation in `alloflow_impl/` when processing PDB files

### Conformer & Ensemble Classes (`core/ensemble.py`)

**What's Useful:**
- Conformer data structure with metadata
- RMSD calculation methods
- Ensemble collection management
- Weight and energy tracking

**Key Patterns to Copy:**
```python
class Conformer(BaseModel):
    id: str = Field(..., description="Unique conformer identifier")
    coordinates: np.ndarray = Field(..., description="3D coordinates (N, 3)")
    energy: Optional[float] = Field(None, description="Energy if available")
    rmsd_from_reference: Optional[float] = Field(None, ge=0.0)
    
    def calculate_rmsd(self, other: "Conformer") -> float:
        diff = self.coordinates - other.coordinates
        return np.sqrt(np.mean(np.sum(diff**2, axis=1)))

class Ensemble(BaseModel):
    protein_id: str
    conformers: List[Conformer]
    method: str  # "prody_nma", "md", etc.
    parameters: Dict[str, Any]
```

**Use For**: Your ProDy NMA ensemble generator (`ensemble_generator.py`)

### FeatureMatrix Class (`core/features.py`)

**What's Useful:**
- Feature matrix validation and metadata
- Extractor information tracking
- Normalization parameter storage
- Matrix operations and utilities

**Key Patterns to Copy:**
```python
class FeatureMatrix(BaseModel):
    matrix: np.ndarray = Field(..., description="Feature matrix (n_samples, n_features)")
    feature_names: List[str] = Field(default_factory=list)
    extractor_info: List[Dict[str, Any]] = Field(default_factory=list)
    ensemble_id: str
    
    def get_n_features(self) -> int:
        return self.matrix.shape[1]
        
    def get_n_samples(self) -> int:
        return self.matrix.shape[0]
        
    def normalize(self, method: str = "standard") -> "FeatureMatrix":
        # Normalization implementation
```

**Use For**: Combining DeepAllo features with persistence features

---

## 🔧 **Base Classes & Interfaces (Moderately Valuable)**

### BaseFeatureExtractor (`features/base_extractor.py`)

**What's Useful:**
- Abstract interface for feature extractors
- Async/await patterns for feature extraction
- Configuration management
- Logging patterns

**Key Patterns to Copy:**
```python
class BaseFeatureExtractor(ABC):
    def __init__(self, name: str, **kwargs):
        self.name = name
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
    
    @abstractmethod
    async def extract_features(self, ensemble: Ensemble) -> FeatureMatrix:
        """Extract features from ensemble"""
        pass
    
    def get_feature_names(self) -> List[str]:
        """Return feature names for interpretability"""
        return []
```

**Use For**: Your persistence feature extractor

### BasePipeline (`pipeline/base_pipeline.py`)

**What's Useful:**
- Pipeline timing and timeout handling
- Async pipeline orchestration
- Error handling patterns
- Performance estimation

**Key Patterns to Copy:**
```python
class BasePipeline(ABC):
    def __init__(self, name: str, max_runtime: int):
        self.name = name
        self.max_runtime = max_runtime
        self._start_time = None
        
    def _start_timer(self):
        self._start_time = time.time()
        
    def _check_timeout(self):
        if self._get_elapsed_time() > self.max_runtime:
            raise TimeoutError("Pipeline timeout")
    
    async def predict(self, protein: Protein) -> PredictionResult:
        """Main prediction method - implement in subclasses"""
```

**Use For**: Your enhanced pipeline structure

---

## 📊 **Prediction & Results (Valuable for Output)**

### PredictionResult (`core/predictions.py`)

**What's Useful:**
- Structured prediction output format
- Site ranking and filtering methods
- Calibration metrics storage
- Performance metadata tracking

**Key Patterns to Copy:**
```python
class SitePrediction(BaseModel):
    site_id: str
    probability: float = Field(..., ge=0.0, le=1.0)
    confidence_interval: Optional[Tuple[float, float]] = None
    residue_ids: List[str] = Field(default_factory=list)
    pocket_volume: Optional[float] = None
    
class PredictionResult(BaseModel):
    protein_id: str
    pipeline_mode: str
    site_predictions: List[SitePrediction]
    runtime_seconds: float
    is_calibrated: bool = False
    calibration_metrics: Optional[Dict[str, float]] = None
    
    def get_top_sites(self, k: int) -> List[SitePrediction]:
        return sorted(self.site_predictions, 
                     key=lambda s: s.probability, reverse=True)[:k]
```

**Use For**: Output format for your enhanced predictions

---

## 🚫 **Stuff to Avoid (Not Useful)**

### Complex Async Architecture
- The scaffold has over-engineered async patterns
- DeepAllo wrapper approach is simpler
- **Skip**: Complex service architectures

### ML Model Training Code
- Scaffold has XGBoost training templates
- You'll retrain on enhanced features anyway
- **Skip**: Training pipelines in predictors/

### API and Web Service Code
- Not needed for your implementation plan
- Focuses on CLI and core functionality
- **Skip**: `api/` directory entirely

---

## 🎯 **Priority Mining List**

### Immediate Use (Copy These First)
1. **`core/protein.py`** - Protein data validation
2. **`core/ensemble.py`** - Conformer and Ensemble classes
3. **`core/features.py`** - FeatureMatrix for combining features
4. **`core/predictions.py`** - PredictionResult output format

### Later Use (Reference When Needed)
1. **`features/base_extractor.py`** - Abstract feature extractor
2. **`pipeline/base_pipeline.py`** - Pipeline timing patterns
3. **`core/exceptions.py`** - Custom exception types
4. **`utils/validation.py`** - PDB file loading utilities

### Study for Patterns (Don't Copy Directly)
1. **`cli.py`** - Command line interface patterns
2. **`predictors/calibration.py`** - Calibration methods
3. **`features/persistence.py`** - Topology calculation ideas

---

## 📝 **How to Mine the Scaffold**

### Step 1: Copy Core Data Structures
```bash
# Copy to your implementation
cp archive/scaffold_reference/core/protein.py alloflow_impl/
cp archive/scaffold_reference/core/ensemble.py alloflow_impl/
cp archive/scaffold_reference/core/features.py alloflow_impl/
```

### Step 2: Adapt to Your Needs
- Remove complex async patterns if not needed
- Simplify for DeepAllo wrapper approach
- Keep validation logic, remove over-engineering

### Step 3: Test Integration
- Ensure data structures work with DeepAllo output
- Test numpy array handling
- Validate Pydantic models work in your context

---

## 🔗 **Connection to Implementation Plan**

### Day 1 (Setup & Validation)
- **Use**: `core/protein.py` for PDB loading validation
- **Use**: `utils/validation.py` patterns for file handling

### Days 2-3 (Core Components)
- **Use**: `core/ensemble.py` for ProDy NMA output structuring
- **Use**: `core/features.py` for combining DeepAllo + persistence features
- **Use**: `features/base_extractor.py` patterns for persistence extractor

### Day 4 (Integration Pipeline)
- **Use**: `pipeline/base_pipeline.py` timing and error handling patterns
- **Use**: `core/predictions.py` for structured output format

### Days 5-6 (Training & Evaluation)
- **Use**: Calibration patterns from `predictors/calibration.py`
- **Use**: Evaluation utilities structure

---

## 💡 **Key Insights from Scaffold Analysis**

1. **Excellent Data Validation**: Pydantic models with numpy validators are gold
2. **Good Error Handling**: Custom exceptions and validation patterns work well
3. **Over-Engineered Architecture**: Service-based async architecture too complex for your needs
4. **Solid Core Patterns**: Base classes and interfaces provide good structure
5. **Comprehensive Metadata**: Tracking of parameters, timing, and provenance is valuable

The scaffold provides excellent **data structure blueprints** and **validation patterns** while being over-engineered for **architectural complexity**. Mine the data models, skip the complex orchestration.

---

*Archive Location: `archive/scaffold_reference/`*
*Created: 2024 for AlloFlow implementation plan*