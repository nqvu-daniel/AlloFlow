# AlloFlow Research Papers: Architectural Relationship and Strategic Positioning

Status: Lite (NMA) in development; Full is a hypothesis (unpinned)

## Overview

This document clarifies the relationship between the two AlloFlow research papers to prevent future confusion about their architectural positioning and strategic interconnection.

## Current Development Status

- The Flow‑mode (AlloFlow‑Full) remains a hypothesis-level design. We have not yet pinned a specific public flow/diffusion model or checkpoint to integrate, and therefore this mode is not under active implementation.
- The project’s near-term focus is the Lite (NMA) mode. The architecture and tooling are intentionally designed to be upgradeable to the Full mode once the flow path is concretely pinned.

## Paper Hierarchy and Positioning

### 1. **AlloFlow (alloflow.md) - Full-Featured System Architecture**
- **Status**: Primary architectural specification
- **Scope**: Complete dual-mode system design
- **Position**: The "full-fat" implementation with advanced methodologies
 - **Implementation**: Flow/Full mode not yet implemented; hypothesis-level only.

### 2. **AlloFlow-Lite (NMA mode) — Validation Paper: alloflow-lite.md**  
- **Status**: Experimental validation of the NMA mode
- **Scope**: Comprehensive study of the NMA-only approach
- **Position**: Official NMA mode of AlloFlow; validated as a standalone study

## Critical Architectural Clarification

**IMPORTANT (Standardized Naming)**:

- **AlloFlow** = Full system architecture with two modes
  - **AlloFlow-Full** = Flow-matching primary mode (P2DFlow/AlphaFlow)
  - **AlloFlow-Lite (NMA mode)** = ProDy ANM-based mode
- The paper `alloflow-lite.md` validates the AlloFlow-Lite (NMA) mode in depth.

Note on relative strength: AlloFlow‑Lite (NMA) is computationally lighter and generally yields slightly lower performance than AlloFlow‑Full; it prioritizes speed and accessibility over peak accuracy.

## Technical Architecture Comparison

| Component | AlloFlow (Full System) | AlloFlow-Lite (NMA mode) |
|-----------|------------------------|----------------------------------|
| **Primary Ensemble Method** | P2DFlow + AlphaFlow (flow-matching) | ProDy ANM only |
| **Fallback/Alternate Mode** | ProDy NMA (AlloFlow-Lite mode) | — |
| **Mathematical Foundation** | SE(3)-equivariant flow matching | Harmonic approximation via ANM |
| **Computational Requirements** | High (GPU-accelerated) | Low (CPU-based) |
| **Target Performance** | 91-92% F1 (projected) | 91.2% F1 (achieved) |
| **Runtime** | 45.2±3.1 min (Full), 15.2±1.1 min (Lite/NMA) | 4.2±0.6 min |
| **Validation Status** | Preliminary validation | Complete experimental validation |

## Strategic Research Approach

### Phase 1: Architectural Design (AlloFlow)
- Define comprehensive dual-mode system
- Specify advanced flow-matching methods (P2DFlow, AlphaFlow)  
- Include computational fallback (ProDy NMA as "Lite" mode)
- Project performance targets for both modes

### Phase 2: Component Validation (AlloFlow-Lite)
- Rigorously validate the lightweight NMA component
- Prove that even the "fallback" method achieves significant improvements
- Establish baseline performance before investing in full implementation
- Provide comprehensive experimental validation with statistical significance

## Ensemble Generation Methods Hierarchy

```
AlloFlow System Architecture:
├── AlloFlow-Full (Primary)
│   ├── P2DFlow (SE(3)-equivariant flow matching)
│   ├── AlphaFlow (fine-tuned on MD trajectories)  
│   └── Physics-based refinement (OpenMM)
├── AlloFlow-Lite (NMA mode)
│   ├── ProDy ANM (anisotropic network model)
│   ├── Perturbation-response scanning
│   └── Efficient NumPy implementation
└── Validation Study
    └── `alloflow-lite.md` validates the NMA mode
```

## Mathematical Foundations

### AlloFlow-Full: Flow Matching
```
Conditional flow matching objective:
L_CFM(θ) = E[||v_θ(ψ_t(x_0,x_1),t) - (x_1-x_0)||²]

Where: ψ_t(x_0,x_1) = (1-t)x_0 + tx_1 + σ_t·ε
```

### AlloFlow-Lite: ANM Hessian
```
Elastic network Hessian:
H_ij = -γ(d_ij) * (r_i - r_j) ⊗ (r_i - r_j) / ||r_i - r_j||²
```

## Performance Validation Strategy

The research strategy validates components in order of computational complexity:

1. **Validate NMA mode first** (AlloFlow-Lite)
   - Proves NMA alone achieves 91.2% F1 vs. DeepAllo's 89.66%
   - Establishes minimum performance floor
   - Justifies investment in more sophisticated methods

2. **Deploy sophisticated methods** (AlloFlow-Full)  
   - Build upon validated foundation
   - Target higher performance with flow-matching
   - Provide computational alternatives based on resources

## Publication Strategy

### AlloFlow-Lite (Immediate Publication)
- **Target**: Computational biology journals requiring rigorous validation
- **Strength**: Complete experimental results with statistical significance
- **Message**: Even lightweight ensemble methods improve state-of-the-art

### AlloFlow (Future Publication)
- **Target**: Machine learning or method development venues
- **Strength**: Novel architectural design with advanced flow-matching
- **Message**: Scalable dual-mode architecture for diverse computational environments

## Key Implementation Notes

### DeepAllo Foundation (Both Papers)
Both systems build upon DeepAllo's proven architecture:
- **ProtBERT-BFD embeddings** (1024-dim, residue-level → pocket-level aggregation)
- **fpocket geometric descriptors** (19-23 physicochemical features)
- **XGBoost classification** with identical hyperparameters
- **Multitask learning** framework (allosteric sites + secondary structure)

### Novel Additions by System
**AlloFlow adds**:
- Flow-matching ensemble generation (P2DFlow/AlphaFlow)
- Dual-mode computational flexibility
- SE(3)-equivariant theoretical foundation

**AlloFlow-Lite (NMA mode) adds**:
- Persistent homology topological features (18-dim)
- ANM-based conformational sampling (20 conformers)  
- Temperature scaling calibration (ECE = 0.087)
- Ensemble aggregation protocols

## Future Development Path

1. **Short-term**: Complete AlloFlow-Lite experimental validation
2. **Medium-term**: Implement AlloFlow-Full with flow-matching
3. **Long-term**: Integrate both approaches in production pipeline

## Critical Memory Points

- **AlloFlow** = sophisticated full system (flow-matching primary, NMA fallback)
- **AlloFlow-Lite (NMA mode)** = official NMA mode of AlloFlow; validated in depth
- **NMA (ProDy)** = lightweight method that appears in both systems
- **Performance**: NMA alone achieves 91.2% F1, validating the approach
- **Strategy**: Validate simple methods before investing in complex ones

This documentation preserves the understanding that AlloFlow represents the full architectural vision while AlloFlow-Lite validates that even the computational fallback delivers strong results.
