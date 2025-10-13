# AlloFlow-Lite (NMA) — Core Progress Log

Scope
- Core-only, append-only digest of: architecture changes, scientific findings, and evaluation/logging outcomes.
- This is now the core source of truth for progress updates; `research_paper/progress.md` is a stub pointer and `research_paper/progress_archive_2025-10-07.md` holds the historical archive.

Entry Template
- Date — [Category] Short title
  - Change/Result: one sentence
  - Evidence: file:line or script/log path

Historical Core Entries

2025‑10‑12 — [Plan] Phase‑1 “Topo & Generalisation” roadmap locked
- Change/Result: Consolidated documentation for the new SOTA push—README, playbooks, protocols, and agent guidance now position Lite (NMA) Phase‑1 as the active focus, with topology/diagnostics/calibration objectives front and centre.
- Evidence: README.md, docs/LITE_PHASE0.md, docs/METHODS_LITE.md, docs/PROTOCOLS.md, AGENTS.md (2025‑10‑12 updates).

2025‑10‑12 — [Architecture] Ensemble size reset + PH gating
- Change/Result: Restored the small ANM ensemble default (8 conformers spanning ± displacements of the lowest four modes) and introduced PH gating (persistence/norm thresholds plus stats logging) to curb noisy PH augmentation.
- Evidence: alloflow_lite/anm.py, alloflow_lite/aggregate.py, docs/LITE_PHASE0.md, docs/METHODS_LITE.md.

2025‑10‑12 — [Research Plan] Literature-backed parameter sweep & PH calibration
- Change/Result: Logged the transition from ad-hoc to literature-driven defaults. Plan to validate ensemble size against Greener & Sternberg 2015 (AlloPred, DOI 10.1186/s12859-015-0771-1), Yao et al. 2016 (DOI 10.1021/acs.jpcb.6b01991), and Zheng 2020/2023 (DOIs 10.1002/prot.26027, 10.1063/5.0141630) and to calibrate PH gates using persistence stability/confidence results (Cohen-Steiner et al. 2007, DOI 10.1007/s00454-006-1276-5; Fasy et al. 2014, DOI 10.1214/14-AOS1252; Bubenik 2015).
- Data alignment: Added explicit chain manifests (`data/deepallo_train_ids_chains.txt`, `data/deepallo_test_ids_chains.txt`) and now run `scripts/run_phase0_autoeval.py --no-auto-chain` so we match the vendor MTL train/test splits exactly (one chain per PDB).
- Next experiments:
  1. Ensemble sweep (`n_conformers` × mode pairs) on representative targets; capture top‑k/persistence/runtime.
  2. PH gating calibration via logged vote fractions, norms, and PH stats; fit learned gating vs static thresholds.
  3. Coordinate-based PH features (alpha/VR complexes over pocket centroids) with ablation tests.
  4. Cross-target CV for ranker calibration (top‑k + ECE/Brier).
- Evidence: README.md (default ensemble note), docs/LITE_PHASE0.md (PH options), docs/METHODS_LITE.md (Phase‑1 objectives), citations listed above.

2025‑10‑12 — [Eval] Train (165) vs DeepAllo test (42) benchmark snapshot
- Change/Result: Captured aggregate top‑k/Jaccard metrics for vendor baseline, Lite vendor head, retrained mode head, and retrained mode+PH head on both cohorts; PH head lifts test top‑1 (0.476) but lags top‑3 (0.476 vs 0.500), signalling topology work needed.
- Evidence: test_results/phase0_eval_mode_trained.json, test_results/phase0_eval_ph_trained.json, test_results/phase0_eval_test_mode_trained.json, test_results/phase0_eval_test_ph_trained.json, research table (README response).

2025‑09‑21 — [Architecture] ProDy 2.6.1 migration
- Change/Result: Dropped local SciPy eigen shim; ANM now depends on upstream ProDy 2.6.1.
- Evidence: research_paper/progress.md:3; verify via `conda install prody=2.6.1 fpocket` and smoke tests.

2025‑09‑23 — [Finding] DeepAllo baseline parity on upgraded stack
- Change/Result: AutoGluon 1.4.0 + Torch 2.7.0 replicated vendor top‑k/J metrics within tolerance.
- Evidence: research_paper/progress.md:9; logs under `test_results/baseline/`.

2025‑09‑27 — [Finding] Torch 2.7.0 sanity pass closed
- Change/Result: No behavioral regressions; minor runtime jitter only.
- Evidence: research_paper/progress.md:93.

2025‑09‑27 — [Data Hygiene] DeepAllo dataset notes
- Change/Result: Documented dataset cleanup constraints and provenance.
- Evidence: research_paper/progress.md:98.

2025‑09‑30 — [Finding] Ranking bottleneck identified
- Change/Result: Heuristic blend failed to consistently lift top‑3; moved to data‑driven ranking.
- Evidence: research_paper/progress.md:103.

2025‑09‑30 — [Architecture] LightGBM LambdaRank introduced
- Change/Result: Implemented LambdaRank; initial Gate‑0 claims later re‑evaluated.
- Evidence: research_paper/progress.md:107, research_paper/progress.md:133.

2025‑09‑30 — [Fix] Label encoding corrected
- Change/Result: Addressed label bug affecting ranker targets.
- Evidence: research_paper/progress.md:126.

2025‑10‑01 — [Data] Phase‑0 cohort and train manifest updates
- Change/Result: Expanded and reseeded training targets; documented manifests.
- Evidence: research_paper/progress.md:145, research_paper/progress.md:150.

2025‑10‑07 — [Architecture] Blend ranker sunset; LightGBM status
- Change/Result: Retired blend heuristic; LGBM OOF top‑3 at 0.606 (Gate‑0 open).
- Evidence: research_paper/progress.md:154, research_paper/progress.md:159, research_paper/progress.md:178.

2025‑10‑07 — [Architecture] Pipeline gap vs vendor; two‑lane scaffold
- Change/Result: Added fpocket (multi‑conformer) + ProtBERT (single‑sequence) lane export, preserved fused vectors, enabled `ALLOFLOW_LITE_RANKER=automl` to reuse vendor AutoML head.
- Evidence: research_paper/progress.md:165, research_paper/progress.md:171, research_paper/progress.md:186.

2025‑10‑07 — [Plan] Target architecture alignment
- Change/Result: Codified “Protein → two lanes → AutoML head”; pending persistent‑homology reducer for fpocket lane.
- Evidence: research_paper/progress.md:191.

 Benchmark/Eval Pointers
- Phase‑0 ASD table and commands: research_paper/progress.md:29; scripts `scripts/run_phase0_benchmark.py`, `scripts/run_phase0_autoeval.py`.

2025‑09‑19 — [Eval] Phase‑0 ASD benchmark (core table)
- Change/Result: Recorded per-target best Jaccard and top‑k hit outcomes for representative ASD proteins; ensemble broadened hypothesis space but ranking underperformed vendor top‑k on several targets.
- Evidence: table below; aggregated batch metrics in bullets.

| Target | Ensemble (clusters, best J) | DeepAllo (pockets, best J) | Top‑1/Top‑3 Hits (ensemble / baseline) | Notes vs ASD truth |
| --- | --- | --- | --- | --- |
| 3BCR:A | 56 clusters, J=0.278 | 47 pockets, J=0.278 | 0 / 0 · 0 / 0 | Both methods partially overlap residues {282, 285, 610, 612, 613}; ensemble adds hypotheses but no recall lift. |
| 1KFL:A | 30 clusters, J=0.200 | 19 pockets, J=0.067 | 0 / 0 · 0 / 0 | Ensemble improves overlap yet still below hit threshold for chain A residues {150…221}. |
| 3PG9:A | 23 clusters, J=0.500 | 16 pockets, J=0.500 | 0 / 0 · 1 / 1 | DeepAllo ranks the hit at top‑1; ensemble finds same cluster but ranks it lower. |
| 1OF6:A | 26 clusters, J=0.143 | 21 pockets, J=0.150 | 0 / 0 · 0 / 0 | Both lag on chain A/B residues; need richer features or ranking tweaks. |

- Batch summary (vendors’ 9 proteins: 2FPL, 2R1R, 3BCR, 4PFK, 1Q5O, 3PEE, 4HO6, 1XMV, 2OZ6):
  - Ensemble mean best‑J = 0.564 (baseline 0.536)
  - Top‑1 = 0.56 (baseline 0.33), Top‑3 = 0.78 (baseline 0.67)
  - Biggest lifts: 2FPL (top‑1 promotion), 4HO6 (overlap + top‑3 rescue), 1XMV (top‑1 promotion)
  - Ranking gap: 2OZ6 gains higher‑overlap cluster (J=0.65) but lands outside top‑3 → revisit weighting
  - Artefacts: `test_results/{POC_alloflow,vendor_deepallo}/`, summary `test_results/phase0_eval.json`

2025‑10‑07 — [Architecture] Canonical lane naming + additive schema
- Change/Result: Standardised two‑lane vocabulary (geom = geometric/fpocket, plm = embedding/ProtBERT) and added canonical fields: per‑pocket `plm_vec`, `geom_vec`, `fused_vec`; metadata `lane_dimensions` and `lanes`; per‑cluster `plm_vec`, `geom_vec`, `fused_vec` and merged `lane_feature_dims`. Legacy fields (`plm_feature_mean`, `fpocket_vector`, `tabular_features`, `feature_dimensions`) remain for back‑compat. No functional behavior change.
- Evidence: alloflow_lite/deepallo_api.py:539; alloflow_lite/deepallo_api.py:566; alloflow_lite/aggregate.py:150; alloflow_lite/aggregate.py:169; docs/LITE_PHASE0.md:19.
- Impact: JSON producers now emit canonical keys alongside legacy; downstream consumers should prefer canonical keys going forward. Existing tooling continues to work unchanged.
- Gate‑0: status unchanged; ranking/evaluation unaffected.

2025‑10‑07 — [Pending] Parity tasks vs vendor DeepAllo
- PH reducer: implement persistent‑homology reducer to collapse multi‑conformer fpocket descriptors into a single geometric vector (will populate `lanes.geom.reducer=ph_v0`).
- AutoML parity: train/reuse the DeepAllo TabularPredictor head with multi‑conformer fused features and compare top‑1/top‑3 against vendor baseline.
- Diagnostics: extend evaluator to list conformer contributions and per‑lane score breakdowns in top‑k tables to pinpoint ranking failure modes.
- Calibration (optional): calibrate classifier scores or ranker outputs if needed for thresholding consistency across targets.

2025‑10‑07 — [Direction] Vendor pipeline inheritance; rankers removed
- Change/Result: Abandoned custom rankers (blend, LightGBM). The Lite pipeline now inherits DeepAllo end‑to‑end and upgrades only the geometric lane via multi‑conformer aggregation. Scoring defaults to the AutoML head; retraining planned for fused multi‑conformer features.
- Evidence: alloflow_lite/aggregate.py: rank_clusters now calls the AutoML scorer by default; docs pruned of LGBM and blend; scripts/tune_lgbm_ranker.py and scripts/tune_blend.py removed.

2025‑10‑07 — [Architecture] PLM lane separation; geometry‑only conformer path
- Change/Result: Separated the PLM lane (sequence‑only) from per‑conformer processing. Per‑conformer runs now compute geometry (fpocket) only; PLM vectors are computed once per chain and pooled over each cluster’s residue_union. Fused cluster vectors (plm_vec + geom_vec) feed the AutoML head for scoring.
- Evidence: alloflow_lite/deepallo_api.py (new compute_plm_for_residue_sets; PredictConfig flags compute_plm/compute_proba); alloflow_lite/poc.py (use geometry‑only per conformer, attach PLM post‑clustering); alloflow_lite/aggregate.py (AutoML default ranking).
- Impact: Removes redundant PLM computation across conformers, simplifies lane semantics, and aligns with the design “geom reduce → then combine with PLM”. Requires retraining the AutoML head on per‑cluster fused features (cannot reuse vendor per‑pocket head).

2025‑10‑07 — [Docs] Ranker removal and training plan update
- Change/Result: Removed LightGBM/Blend rankers and updated docs/playbook to reflect AutoML‑only scoring with a retrained head on cluster‑level fused features.
- Evidence: scripts/tune_lgbm_ranker.py and scripts/tune_blend.py deleted; README.md, docs/LITE_PHASE0.md (AutoML retraining section), docs/METHODS_LITE.md, docs/NOTES.md, CLAUDE.md, AGENTS.md updated.

2025‑10‑07 — [Plan] Train AutoML head on cluster fused features
- Action: Export fused cluster features and binary labels from Phase‑0 runs, train autogluon.tabular.TabularPredictor, save under models/autogluon/<run>, set ALLOFLOW_LITE_AUTOML_DIR for evaluation, and log top‑k metrics in this file.

2025‑10‑07 — [Design] Handling pocket location drift across conformers
- Change/Result: Documented strategy for location shifts: cluster by residue‑set Jaccard (sequence‑anchored), with optional centroid gating to avoid merging spatially distant pockets. Geometry lane uses fpocket’s 19‑D location/orientation‑invariant descriptors, averaged across members; PLM remains sequence‑only and is pooled once per cluster. Persistence/vote_count capture stability across conformers.
- Evidence: alloflow_lite/aggregate.py:187 (Jaccard), alloflow_lite/aggregate.py:260 (centroid gating option), alloflow_lite/deepallo_api.py:30 (19‑D fpocket features), alloflow_lite/poc.py (PLM added post‑clustering).
- Next: add centroid‑spread diagnostics and a robust/weighted geom reducer (median/trimmed or persistence‑weighted mean). Consider persistent‑homology reducer to better summarise shape variability.
2025‑10‑07 — [Change] Removed ph_v0 reducer
- Change/Result: Dropped the MST/H0 summary reducer (`ph_v0`) to avoid replacing or overshadowing fpocket chemistry/biology. Geom lane always preserves fpocket 19‑D and may be augmented with ripser‑based persistence images.
- Evidence: alloflow_lite/aggregate.py (ph_v0 function/branch removed); docs/LITE_PHASE0.md updated (default reducer now `mode`).
- Impact: Options are now `mean`, `mode`/`mode_w` (19‑D), and `ph_ripser_pi` (augmented). Retrain AutoML when enabling `ph_ripser_pi`.
2025‑10‑07 — [Architecture] Ripser-based PH reducer (ph_ripser_pi)
- Change/Result: Added optional ripser+persim persistent image reducer for the geometric lane (`ALLOFLOW_LITE_GEOM_REDUCER=ph_ripser_pi`). Produces a flattened persistence image concatenating H0/H1 (default 20×20×2 = 800‑D). Falls back to mean if optional deps are missing.
- Evidence: alloflow_lite/aggregate.py (_ph_ripser_pi; reducer plumbing), docs/LITE_PHASE0.md (toggle + notes).
- Impact: Larger `geom_dim` and `fused_dim`; requires AutoML retraining. Enables richer shape encoding across conformers beyond H0 MST statistics.

2025‑10‑07 — [Design] Preserve fpocket chemistry/biology in geom lane
- Change/Result: Removed support for replacement reducers that discard fpocket properties. Geometric lane now always includes the 19‑D fpocket mean and optionally augments with PH features (MST stats or persistence images). This guarantees fpocket chemistry/biology is preserved.
- Evidence: alloflow_lite/aggregate.py (force augment mode), docs/LITE_PHASE0.md (mode docs simplified to augment-only).

2025‑10‑07 — [Experiment] Geometric reducer variants (dim‑preserving)
- Change/Result: Introduced and set default to voting‑based reducers for fpocket aggregation at the cluster level: `mode` (per‑feature binned mode) and `mode_w` (probability‑weighted). `mean` remains available for comparison. These preserve the 19‑D fpocket schema and avoid diluting rare pockets that appear in only some conformers. Optional `ph_ripser_pi` appends PH features for shape variability.
- Evidence: alloflow_lite/aggregate.py (_mode_stack; reducer plumbing), docs/LITE_PHASE0.md (reducer list and defaults).
- Plan: Benchmark reducers across Phase‑0 proteins, record top‑k/J metrics, and select a default prior to AutoML retraining on fused vectors.

2025‑10‑07 — [Change] Deprecate mean pooling for geometry
- Change/Result: Default base pooling is now `mode`; when PH is enabled, we always use `mode` as the 19‑D base. `mean` is treated as an alias to `mode` for backward‑compatibility.
- Evidence: alloflow_lite/aggregate.py (base_label logic, default `_mode_stack`), docs/LITE_PHASE0.md (mean marked deprecated).

2025‑10‑07 — [Defaults] Robust settings for Phase‑0 runs
- Change/Result: Set default geometric reducer to `mode` (vote), added centroid RMS spread diagnostic, enabled env‑driven centroid gating (`ALLOFLOW_LITE_CENTER_DIST`, default suggested 6.0 Å), and added robust scaling/weights for ripser PH (`ALLOFLOW_LITE_PH_SCALE`, `ALLOFLOW_LITE_PH_WEIGHTS`, `ALLOFLOW_LITE_PH_PIXELS`, `ALLOFLOW_LITE_PH_SPREAD`).
- Evidence: alloflow_lite/poc.py (center env), alloflow_lite/aggregate.py (_ph_ripser_pi scaling/weights; center_spread), docs/LITE_PHASE0.md (options).

2025‑10‑07 — [Risk Mitigation] PH noise/dimensionality controls
- Change/Result: Addressed detector flicker and PH dominance risks by (a) defaulting to smaller PI size (16×16 for H0/H1 → 512‑D), (b) robust scaling per cluster feature (median/IQR; z‑score optional), (c) member selection guards for PH (`ALLOFLOW_LITE_PH_MIN_MEMBERS=3`, optional `ALLOFLOW_LITE_PH_TOPK` to use top‑K by probability). PH remains appended after the 19‑D fpocket vector.
- Evidence: alloflow_lite/aggregate.py (_ph_ripser_pi defaults and selection guards), docs/LITE_PHASE0.md (PH options), PoC defaults unchanged for non‑PH runs.
- Addendum: Introduced PH normalization and mixing weight so PH cannot drown out fpocket chemistry — `ALLOFLOW_LITE_PH_NORM` (l2/l1/none) and `ALLOFLOW_LITE_PH_ALPHA` (default 0.3) scale PH prior to concatenation; settings recorded in `lanes.geom.{ph_norm,ph_alpha}`.

2025‑10‑07 — [Rationale] What the PH image contributes
- Reasoning: Persistence images summarize how fpocket descriptor vectors vary across conformers. H0 lifetimes capture consistency vs heterogeneity (tight clusters → short lifetimes; flicker → longer, spread lifetimes). H1 captures structured variation (loop‑like manifolds in descriptor space) versus random scatter. This complements the 19‑D fpocket chemistry (magnitude/means) by adding a stability/shape signal across conformers.
- Implications: Helps distinguish consistently deep pockets (likely functional) from sporadic outliers of similar average size. Works alongside presence metrics (vote_count/persistence): the former answers “how often,” PH answers “how shape/chemistry varies when it appears.”
- Guards: We use robust scaling/weights, minimum member counts, optional top‑K selection, and l2/l1 normalization + mixing weight before concatenation so PH augments but never drowns out fpocket chemistry or PLM.
- Future: Sourcing PH from pocket geometry (alpha‑sphere coordinates/alpha complexes) can provide an even closer proxy for cavity connectivity/depth; current descriptor‑space PH is a practical first step.

2025‑10‑07 — [Design] Dim‑preserving pooling of fpocket across conformers
- Change/Result: Clarified that the geometric lane reduces from multiple 19‑D fpocket vectors (one per detected pocket in each conformer) to a single 19‑D cluster vector via dim‑preserving pooling (default: per‑feature voting/mode; options: mode_w, mean). We never stack 19×N or pad missing conformers. Optional persistent‑homology features are appended after these 19 dims (augment), preserving fpocket chemistry/biology.
- Rationale: Fixed‑width features are required for the AutoML head; stacking is brittle because pockets are absent in many conformers and N varies by run. Pooling over actual members avoids diluting signal with zeros and keeps semantics stable.

2025‑10‑07 — [Note] Pooling definition and intent
- Definition: For each fpocket descriptor, collect the values from all cluster members (across conformers) and apply an order‑invariant reducer g to obtain a single representative value per descriptor. Default g is voting/mode (midpoint of most‑populated histogram bin), with options for probability‑weighted mode or mean.
- Intent: Produce one stable 19‑D cluster vector that (a) preserves fpocket semantics and units, (b) is robust to pockets that appear only in some conformers, and (c) keeps feature width fixed for training. PH features, when enabled, are appended after this 19‑D vector to encode shape/stability across conformers.

2025‑10‑08 — [Experiment] Aggregation strategy comparison across 6 variants
- Change/Result: Evaluated 6 aggregation strategies (default, lgbm, mode, mode_trained, ph, ph_trained) against DeepAllo baseline on 10 ASD targets. Mode Trained achieved 90% top‑1/top‑3 accuracy (+30%/+20% vs baseline), LightGBM reached 80%/80% (+20%/+10%), while PH Trained degraded to 40%/60% despite matching Jaccard improvements.
- Evidence: test_results-2/phase0_eval_{deepallo,default,lgbm,mode,mode_trained,ph,ph_trained}.json; comprehensive comparison table in analysis.
- Summary metrics (vs baseline Top‑1=60%, Top‑3=70%, J=0.474):
  - Mode Trained: 90%/90%, J=0.497 (+0.023) — **best performer**
  - LightGBM: 80%/80%, J=0.494 (+0.020)
  - Mode/PH (untrained): 70%/80%, J=0.497 (+0.023)
  - Default: 70%/70%, J=0.494 (+0.020)
  - PH Trained: 40%/60%, J=0.497 (+0.023) — **ranking failure**

2025‑10‑08 — [Finding] PH Trained overfitting diagnosis
- Change/Result: PH-trained model exhibits classic overfitting — maintains best Jaccard (0.497) but degrades top‑k ranking on 3/10 targets (1UWH_A: 100%→0%, 2OZ6_A: 100%→0%, 1ZDS_A: top‑1 100%→0%). Root cause: AutoML head trained on PH features (persistent homology descriptors) learned patterns specific to the 55-target training set that fail to generalize. Training pushes correct pockets down the ranking despite finding them.
- Evidence: Per-target comparison shows identical best Jaccard but reordered rankings; 1UWH_A, 2OZ6_A complete failures post-training; test_results-2/phase0_eval_ph.json vs phase0_eval_ph_trained.json.
- Hypothesis: PH features are too noisy/complex for small training set (55 targets); lack discriminative signal for ranking compared to mode features (simple conformer voting counts with strong signal-to-noise).
- Recommendation: Abandon PH Trained for Phase‑0; investigate feature engineering (normalization/scaling) or different PH aggregation before revisiting AutoML training on PH features.

2025‑10‑08 — [Finding] Validation memorization in PH vs Mode training
- Change/Result: Training logs reveal smoking gun for PH failure. PH: AutoGluon selected NeuralNetTorch with perfect 1.0 validation ROC-AUC (memorization red flag) → 40% test top-1. Mode: selected LightGBM with 0.9931 validation ROC-AUC (realistic, multi-model consensus at ~0.993) → 90% test top-1.
- Evidence: PH training log shows NeuralNetTorch 1.0 validation score on 51-sample validation fold (254 total, 14 positives) with 1043D features (512D PH + fpocket + PLM). Mode training log shows 3 models (LightGBM, NeuralNetFastAI, NeuralNetTorch) converging to 0.9931, indicating genuine signal ceiling rather than memorization.
- Mechanism: NeuralNetTorch has sufficient capacity to memorize 51 validation samples given 1043D input and extreme class imbalance. Perfect validation score does not generalize to unseen test targets. Mode features are simpler and resist overfitting; LightGBM generalizes robustly.
- Lesson: On small datasets (254 samples, 14 positives), perfect 1.0 validation scores are warning signs of memorization, not success. Multi-model consensus at slightly lower scores (0.993) indicates healthier generalization. High-dimensional features (PH images) exacerbate overfitting risk with neural networks on tiny datasets.

2025‑10‑08 — [Milestone] Gate‑0 cleared by Mode Trained
- Change/Result: Mode Trained passes Phase‑0 Gate with substantial margin — 90% top‑1 and top‑3 accuracy, +30% relative improvement over DeepAllo baseline (60%→90% top‑1), consistent performance across both metrics, Jaccard improvement +0.023 (0.474→0.497).
    - Evidence: test_results-2/phase0_eval_mode_trained.json; summary shows aggregate_mean top1_hit=0.9, top3_hit=0.9, best_jaccard=0.497 vs baseline_mean top1_hit=0.6, top3_hit=0.7, best_jaccard=0.474.
    - Impact: Validates ensemble aggregation hypothesis — conformer voting (mode) with AutoML retraining successfully improves allosteric site ranking over single-structure baseline. Mode features (simple, interpretable, direct voting counts) prove superior to PH features for this task.
    - Next: Lock Mode Trained as Phase‑0 winner; document in methods; proceed to Phase‑1 architecture design with Mode Trained aggregation as foundation.

2025‑10‑13 — [Design] PLM pooling moved to member_mean (with weights)
- Change/Result: Cluster PLM now defaults to the mean of member pocket PLMs computed from a single ProtBERT pass (sequence‑only). Weighted averaging by fpocket `score` is supported via `ALLOFLOW_LITE_PLM_POOL_WEIGHTS=fpocket_score`. Union pooling remains as an ablation.
- Implementation: alloflow_lite/poc.py (pooling logic, env toggles), alloflow_lite/aggregate.py (retain `residue_indices` per member), alloflow_lite/deepallo_api.py (single ProtBERT pass; mean‑pool per residue set).
- Rationale:
  - Vendor parity: DeepAllo learns on per‑pocket fused vectors; averaging pocket PLMs across a cluster preserves that granularity and avoids biasing toward larger unions.
  - Robustness: Mean pooling dampens the influence of marginal/noisy pockets across conformers; optional fpocket‑score weighting emphasizes higher‑quality members.
  - Efficiency: Still one ProtBERT embedding per chain; conformers only change which pockets contribute to clusters.
- Conformer interpretation: Conformers expand/prune member pockets; cluster PLM is the (weighted) average over member pocket PLMs. Persistence/vote features separately capture conformer support signals.
- Next: A/B `member_mean` vs `union` (and `uniform` vs `fpocket_score` weights) on DeepAllo test cohort; report top‑k, best‑Jaccard, and vendor‑style confusion metrics.

2025‑10‑08 — [Tooling] Improved AutoML training controls for small datasets
- Change/Result: Enhanced scripts/train_automl_head.py with overfitting prevention and GPU support. Added arguments: --num-bag-folds (default 5-fold CV vs simple holdout), --exclude-nn (exclude neural nets on <500 samples), --num-gpus (GPU acceleration), --preset (quality level), --num-stack-levels (stacking depth control).
- Evidence: scripts/train_automl_head.py:68-72 (new arguments), scripts/train_automl_head.py:124-165 (CUDA detection, fit configuration); CLAUDE.md:141-170 (usage documentation).
- Rationale: Previous minimal configuration used simple 80/20 holdout with no controls, enabling NeuralNetTorch to memorize 51-sample validation fold (perfect 1.0 ROC-AUC → 40% test). New defaults use 5-fold CV bagging for robust validation estimates on 254-sample datasets. --exclude-nn option prevents neural net overfitting when positives <20. GPU support addresses "gpus=0" in all training logs despite CUDA availability.
- Impact: Training now defaults to robust cross-validation; users can opt into GPU or exclude overfit-prone models. Recommended: --num-bag-folds 5 --exclude-nn for Phase-0 scale; --num-gpus 1 --preset best when scaling to larger datasets.

- Change/Result: Locked the default success threshold to Jaccard ≥0.4 across Lite automation, AutoML labeling, and evaluation so we mirror DeepAllo’s published metric. Added vendor-style confusion metrics (precision/recall/F1/accuracy/specificity/ROC-AUC) for both Lite aggregates and the DeepAllo baseline so Phase‑0 reports speak the same language as the peer-reviewed paper.
- Evidence: alloflow_lite/eval.py:138 (default), alloflow_lite/poc.py:313 (clustering parameter), scripts/run_phase0_autoeval.py:63 (CLI default); new confusion metrics pipeline lives in alloflow_lite/automation/metrics.py with wiring in scripts/run_phase0_autoeval.py. Vendor `utils/evaluation.py` is loaded dynamically so we reuse their formulas.
- Rationale: ASD annotations mark a hit when ≥40 % of the annotated residues overlap a predicted pocket (per AlloBench protocol). Deviating would inflate/deflate our hit rates relative to the vendor baseline and the literature benchmarks that DeepAllo targets. Reporting the same confusion-matrix metrics lets us benchmark Lite vs DeepAllo without bespoke score translation.

2025‑10‑10 — [Experiment] Scaling from Phase‑0 test set to full DeepAllo training cohort
- Change/Result: Prior Mode Trained AutoML head used only the 55-target Phase‑0 test set (data/deepallo_test_ids.txt); now expanding training to the full 165-target DeepAllo training cohort (data/deepallo_train_ids.txt) to assess whether larger dataset improves generalization and reduces overfitting risk.
- Status: In progress; feature artifact generation and AutoML retraining underway.
- Evidence: docs/LITE_PHASE0.md:172-177 (scaling strategy documented); data/deepallo_train_ids.txt (165 targets).

2025‑10‑10 — [Status] Phase classification clarification
- Change/Result: Clarified that 165-target retraining is **Phase 0 completion work**, not Phase 1. Phase 0 definition: validate that ensemble aggregation (Mode + AutoML) beats single-structure baseline using DeepAllo infrastructure. Current work: strengthening baseline from 55-target to 165-target training to ensure Gate-0 clearance (90% top-1 achieved on 55 targets) generalizes robustly before locking Phase-0 winner and proceeding to Phase 1.
- What Phase 1 entails: Remote-homology splits (≤40% sequence identity), formal train/val/test manifests, new datasets beyond DeepAllo, versioned data pipeline, expanded feature engineering.
- Phase 0 scope: Same architecture (Mode aggregation + retrained AutoML head on cluster fused features), same DeepAllo infrastructure, same hypothesis (ensemble voting improves ranking). Only expanding training cohort size within DeepAllo's existing splits.
- Evidence: task.md:6-14 (Phase 0 definition); progress_core.md:178-182 (Gate-0 cleared by Mode Trained on 55 targets); this entry (165-target scaling is validation, not new phase).
- Next: Once 165-target AutoML retraining completes and shows stable performance, lock Mode Trained as official Phase‑0 baseline, document final metrics, then begin Phase 1 planning.

2025‑10‑10 — [Fix] Autotrain pipeline — strict failure semantics
- Change/Result: Adopted strict error policy to preserve scientific integrity — no heuristic fallbacks.
  - LightGBM ranker NameError fixed by importing cluster feature names alongside fpocket names.
  - PLM fusion errors now abort the run after logging; meta still records `plm_stats` when successful.
  - AutoML head feature dimension is validated and mismatches raise immediately (no implicit fallback scoring).
- Evidence: alloflow_lite/aggregate.py:22 (import), alloflow_lite/poc.py:168 (strict PLM), alloflow_lite/aggregate.py:875 (strict AutoML dim check), alloflow_lite/aggregate.py:918 (ranker no-fallback behavior).
