# AlloFlow Research Papers Directory

Status: Lite (NMA) in development; Full is a hypothesis (unpinned). Phase‑0 progress and metrics are tracked in `progress.md` (updated 2025‑09‑19).

## Quick Reference: Paper Relationship

⚠️ STATUS NOTE (Development Scope)

- The Flow‑mode (AlloFlow‑Full; flow‑matching) remains a research hypothesis/design at this stage. We have not pinned a specific public model/checkpoint to wrap and are not implementing this mode yet.
- Current active development and validation focus exclusively on the Lite (NMA) mode. The codebase and experiments are intended to be upgradeable to Full mode once the flow path is concretely pinned.

⚠️ **IMPORTANT**: The naming is counterintuitive - read this before working with these papers!

### 📁 `alloflow.md` = **FULL-FEATURED SYSTEM** 
- **What it is**: Complete dual-mode AlloFlow architecture
- **Ensemble modes**: AlloFlow-Full (P2DFlow + AlphaFlow flow-matching) and AlloFlow-Lite (NMA mode via ProDy ANM)
- **Computational requirements**: High for Full (GPU-accelerated), Low for Lite/NMA (CPU)
- **Status**: Architectural specification with projected performance targets (hypothesis-level for Full/flow mode; not implemented yet)
- **Performance targets**: 91–92% F1 (Full), 90–91% F1 (Lite/NMA)

### 📁 `alloflow-lite.md` = **LITE (NMA MODE) PLAN + TODOs**
- **What it is**: Draft validation write-up outlining desired experiments for the AlloFlow-Lite (NMA) mode
- **Ensemble methods**: ProDy ANM (e.g., 20 conformers)
- **Computational requirements**: Low (CPU-based normal mode analysis)  
- **Status**: Prospective documentation; Phase-0 PoC exists in code but full evaluation remains TODO
- **Performance numbers**: Target metrics only (no real measurements yet)

## Naming Map

- **AlloFlow-Full** = Flow-matching mode (P2DFlow/AlphaFlow)
- **AlloFlow-Lite (NMA mode)** = ProDy ANM mode

Note on relative strength: Lite (NMA) is the lighter, generally weaker mode compared to Full; it emphasizes speed and accessibility with modest trade-offs in peak accuracy.

## Strategic Research Flow

```
1. Design full system with two modes (alloflow.md)
   ├── Specify sophisticated flow-matching methods
   ├── Include computational fallback (NMA)
   └── Project performance targets

2. Validate NMA mode first (alloflow-lite.md)  
   ├── **TODO:** Demonstrate NMA aggregation beats baseline (Phase-0 PoC runs pending)
   ├── **TODO:** Establish minimum performance floor with ASD/CryptoBench splits
   └── **TODO:** Justify investment in full system once real metrics land
   
3. Implement full system (future work)
   └── Build upon validated foundation
```

## Key Files

- **`PAPER_RELATIONSHIP_DOCUMENTATION.md`**: Complete technical comparison, naming map, and architecture analysis
- **`alloflow.md`**: Full-featured system specification (317 lines)
- **`alloflow-lite.md`**: NMA component validation (1203 lines)
- **`progress.md`**: Phase‑0 experiment log and metrics (continuous updates)

## Memory Aid

- **AlloFlow** = Full system with two modes (Full and Lite/NMA)
- **AlloFlow-Lite (NMA)** = Official NMA mode of AlloFlow; validated in `alloflow-lite.md`
- **ProDy ANM (NMA)** = The ensemble generator for the Lite (NMA) mode
- **DeepAllo** = The baseline both systems extend (89.66% F1)

---
*Last updated: 2025-09-19*
