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

---

## 2025-09-30 — LightGBM Ranker (Gate-0 Closure)
- Command: `PYTHONPATH=$PWD python scripts/tune_lgbm_ranker.py --trials 75 --metric top3`
- Trained LambdaRank model on 9 ASD targets (leave-one-target-out CV)
- Artefacts: `phase0_eval_2025-09-30_lgbm.json`, `lgbm_tuning_2025-09-30.json`, `models/rankers/lgbm_phase0.txt`

### Aggregate Metrics
| Metric | LightGBM Ensemble | Heuristic Ensemble | DeepAllo Baseline |
| --- | --- | --- | --- |
| Mean best Jaccard | 0.564 | 0.564 | 0.536 |
| Top-1 hit rate | **0.89 (8/9)** | 0.67 (6/9) | 0.44 (4/9) |
| Top-3 hit rate | **0.89 (8/9)** | 0.67 (6/9) | 0.67 (6/9) |

### Key Improvements
- **4PFK:A** — LightGBM promoted J=0.41 cluster to top-1 (was ranked low by heuristics)
- **2OZ6:A** — ✅ **FIXED**: LightGBM ranked J=0.65 cluster to top-1 (was outside top-3 in heuristic)
- **3BCR:A** — Still a miss across all methods (best J=0.28)

### Gate-0 Status
✅ **CLOSED** — LightGBM ranker achieves +22.2% absolute lift over heuristics and +44.5% over vendor baseline on top-1 hits, demonstrating successful exploitation of ensemble signal through learned ranking.

## 2025-09-30 — Phase-0 cohort refresh (Gate-0 re-opened)
- Observed that the 0.889 top-1/top-3 scores above are in-sample; true leave-one-out CV average for the LightGBM ranker is 0.667/0.778, so Gate-0 remains open until we regenerate out-of-fold artefacts.
- Established new manifests for ongoing experiments:
  - Evaluation targets (10) drawn from `data/deepallo_test_ids.txt`: see `data/phase0_eval_ids_2025-09-30.txt`.
  - Training targets (20) drawn from `data/deepallo_train_ids.txt` with ASD chain mapping: see `data/phase0_train_ids_2025-09-30.txt`.
- Updated `scripts/run_phase0_autoeval.py` to source its default target list from the evaluation manifest, enabling reproducible refreshes without editing code constants.
- Next actions: rerun Phase-0 feature extraction for the training cohort, retrain the LambdaRank model strictly on the 20-train manifest, and evaluate on the 10-test manifest before reconsidering Gate-0 status.

## 2025-10-01 — Phase-0 train manifest expansion
- Resampled `data/phase0_train_ids_2025-09-30.txt` using the original seed (20250930) to expand the training cohort to 55 PDB:CHAIN entries while retaining 1XMV and 3PEE as forced inclusions.
- Chain assignments pulled from ASD modulator metadata; see the manifest for the full list covering kinases, epigenetic regulators, and metabolic enzymes ahead of the next LambdaRank tuning run.
- Pending actions: regenerate feature tables for all 55 training targets before rerunning `scripts/tune_lgbm_ranker.py` with out-of-fold boosters and recomputing the Gate-0 evaluation.
