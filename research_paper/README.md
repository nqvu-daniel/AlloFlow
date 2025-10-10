# AlloFlow Research Papers Directory

**Current Status**: Phase-0 (Lite/NMA mode) completed and Gate-0 closed. See `progress.md` for detailed implementation log.

## 📍 Quick Navigation

### Implementation Status & Metrics
- **`progress.md`** ← **SOURCE OF TRUTH** for current implementation status, benchmarks, and decisions
  - Phase-0 completed with DeepAllo-aligned AutoML scoring; multi-conformer geometric lane in Lite
  - 55-target training manifest, 10-target evaluation set
  - Gate-0 closed (2025-09-30)
  - Append-only experiment log

### Paper Drafts (Forward-Looking)
- **`alloflow.md`** - Full dual-mode system specification (hypothesis)
  - AlloFlow-Full (flow-matching): **NOT IMPLEMENTED** - no model pinned yet
  - AlloFlow-Lite (NMA mode): Phase-0 validated, full version planned
  - Target metrics: 91-92% F1 (Full), 90-91% F1 (Lite)

- **`alloflow-lite.md`** - Lite (NMA mode) validation paper draft
  - Phase-0 PoC ✅ implemented in `alloflow_lite/` package
  - Topology features, calibration, full benchmarks: TODO
  - Target metrics are placeholders, not validated results

### Supporting Documentation
- **`PAPER_RELATIONSHIP_DOCUMENTATION.md`** - Naming conventions and architecture comparison
- **`bckh.md`** - Background research notes
- **`ETHICS_TEMPLATE.md`** - Ethics statement template

### Archive
- **`archive/`** - Outdated planning documents (refresh_plan.md, PLAN.md)

## ⚠️ Critical Notes

### What EXISTS (Phase-0 in `alloflow_lite/`)
✅ DeepAllo API wrapper with caching
✅ ProDy ANM ensemble generation
✅ Cross-conformer pocket aggregation
✅ DeepAllo AutoML head scoring (no custom ranker)
✅ Evaluation framework
✅ 55-train + 10-eval ASD manifests

### What is PLANNED (not implemented)
❌ GUDHI topology features
❌ Temperature calibration
❌ Full benchmark suite (>100 proteins)
❌ Flow-matching ensembles (P2DFlow/AlphaFlow)
❌ Cryptic pocket-specific evaluation

### Next Steps (from progress_core.md 2025-10-07)
1. Retrain the AutoML head on fused multi‑conformer features
2. Verify Phase‑0 metrics vs vendor baseline and log in progress_core.md
3. Only start Phase‑1 (topology, calibration) after AutoML parity is validated at scale

## Naming Map

- **AlloFlow** = Full system with dual modes (Full + Lite)
- **AlloFlow-Full** = Flow-matching mode (hypothesis, not implemented)
- **AlloFlow-Lite (NMA mode)** = ProDy ANM mode (Phase-0 implemented)
- **DeepAllo** = Baseline we extend (89.66% F1)
- **Phase-0** = Minimal POC (ANM + DeepAllo + aggregation; AutoML scoring) ✅ DONE

---
*Last updated: 2025-10-02 (consolidated structure)*
