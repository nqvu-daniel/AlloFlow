# Phase-0 Evaluation Log

## 2025-09-19 — DeepAllo Vendor Set (9 proteins)
- Command: `PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu`
- Targets: 2FPL:A, 2R1R:A, 3BCR:A, 4PFK:A, 1Q5O:A, 3PEE:A, 4HO6:A, 1XMV:A, 2OZ6:A
- Artefacts: `test_results/vendor_deepallo/`, `test_results/POC_alloflow/`, `test_results/phase0_eval.json`

### Aggregate Metrics
| Metric | Ensemble | Baseline |
| --- | --- | --- |
| Mean best Jaccard | 0.564 | 0.536 |
| Top-1 hit rate | 0.56 | 0.33 |
| Top-3 hit rate | 0.78 | 0.67 |
| Mean cluster/pocket count | 31.89 | 23.22 |

### Target Notes
- **2FPL:A** — Ensemble J=0.40 vs baseline 0.36, promotes ASD site to top-1 (baseline misses).
- **4HO6:A** — Ensemble J=0.75 (baseline 0.69), lands inside top-3; double-check persistence weighting.
- **1XMV:A** — Ensemble top-1 hit while baseline needs top-3; persistence ≈0.76.
- **2OZ6:A** — Ensemble J=0.65 but ranked outside top-3; revisit scoring heuristics.
- Others (2R1R, 1Q5O, 3PEE) remain ties with baseline at top-1; 3BCR still below threshold for both.

### Follow-ups
1. Tune ranking/persistence weighting so 2OZ6-style high-overlap clusters rise above threshold.
2. Instrument per-conformer contributions in `aggregate.json` to aid debugging.
3. Extend evaluation to additional ASD targets once ranking tweaks stabilize.

