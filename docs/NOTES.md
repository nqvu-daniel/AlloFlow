# AlloFlow-Lite (NMA) — Notes Archive

Scope
- Non-core content moved out of the core progress log: ideation notes, literature summaries, and forward-looking task lists.
- Original historical entries remain in `research_paper/progress.md` (append-only). Future notes should land here.

Researcher’s Sketchbook (from progress.md:13)
- Architectural theme for Lite (NMA) week: treat ensemble generation as an experimental design lab—iterate quickly on ANM variants, log geometry/energy sanity checks, and feed a pocket “observatory” that tracks how clusters evolve across conformers.
- Creative probes queued up after the Phase‑0 gate: deterministic ensemble seeds vs. stochastic perturbations, inclusion of alternative normal-mode engines (GNM hybrids), and lightweight topology features to see if persistence scores can drive better ranking.
- Collaboration touchstone: capture every tweak in reproducible notebooks so downstream calibration/modeling work inherits clean provenance.

Ensemble Size Literature Review (from progress.md:55)
- Surveyed NMA-driven cryptic-site pipelines: most sweep the lowest 20–30 modes (both directions) and report diminishing returns beyond that window.[1]
- Broader NMA analyses indicate that sampling fewer than 10 well-chosen modes recovers ~90% of the displacement spanned by the lowest 50, supporting modest ensembles when modes are diverse.[2]
- Docking benchmarks using experimental crystal sets show that 3–5 curated conformers outperform larger, unfiltered ensembles, reinforcing the “quality over quantity” principle.[3]
- Large MD-derived ensembles confirm the first-few-conformer gains but warn that naive selection can drown signal, while adaptive samplers (e.g., SubPEx) dynamically focus on unsampled pockets instead of fixing N.[4][5]
- Recent AI priors (AlphaFold stochastic ensembles) already surface open-pocket conformers cheaply and can seed the ensemble before expensive sampling.[6]

Implications for Lite Phase 0
- Retain the current default of eight ANM conformers (original + seven displacements) as the baseline sweet spot within the literature’s “<12 robust modes” guidance.
- Instrument auto-eval outputs to record per-conformer contributions (hit counts, Jaccard lifts, rank changes) so low-impact conformers can be pruned before increasing N.
- Add a saturation plot (best-J vs. ensemble size) to the auto-eval workflow; run batches with `ALLOFLOW_LITE_N_CONFORMERS` set to 4, 8, 12 to confirm the plateau.
- When gains stall, swap in alternative modes or seed the ensemble with adaptive samplers (SubPEx) or AlphaFold stochastic variants rather than brute-forcing more ANM samples.
- Capture these heuristics in `docs/LITE_PHASE0.md` so Phase‑0 operators know when to grow, prune, or diversify the ensemble.

References (from progress.md:69)
1. Zheng, W. Predicting cryptic ligand binding sites based on normal modes guided conformational sampling. J. Comput. Chem. 42, 2589–2603 (2021). PMID: 33244830.
2. Kurkcuoglu, Z., Jernigan, R. L. & Doruker, P. Jumping between protein conformers using normal modes. Proteins 86, 481–491 (2018). PMID: 28470912.
3. Amaro, R. E. et al. Improving database enrichment through ensemble docking. J. Comput. Aided Mol. Des. 22, 621–627 (2008). PMID: 18253700.
4. Evangelista Falcon, W. et al. Ensemble docking in drug discovery: how many protein configurations from molecular dynamics simulations are needed to reproduce known ligand binding? J. Phys. Chem. B 123, 5189–5195 (2019). https://doi.org/10.1021/acs.jpcb.8b11491.
5. Hellemann, E., Durrant, J. D. & Beglov, D. Worth the Weight: Sub-Pocket EXplorer (SubPEx), a weighted ensemble method to enhance binding-pocket conformational sampling. J. Chem. Theory Comput. 19, 5677–5689 (2023). https://doi.org/10.1021/acs.jctc.3c00478.
6. Meller, A., Bhakat, S., Solieva, S. & Bowman, G. R. Accelerating cryptic pocket discovery using AlphaFold. J. Chem. Theory Comput. 19, 4355–4363 (2023). PMID: 36948209.

Next Steps (from progress.md:77)
1. Finish evaluating the Torch 2.7.0 dependency upgrade before resuming ranking work (rerun smoke tests + vendor baseline with `scripts/run_deepallo_baseline.sh --skip-preprocess` to confirm no regressions; Zenodo feature pickles from the original AutoGluon 1.1.x era load cleanly under the upgraded stack because the pipeline consumes plain pandas/numpy tables with stable schema, so preprocessing stays optional). On fresh cloud boxes, double-check the env actually applies `scikit-learn==1.5.2`—the neural head depends on `ColumnTransformer(force_int_remainder_cols=...)` introduced in 1.5, so re-run the version check + force reinstall before launching the baseline.
2. Use the exported feature tables to retrain the AutoML head on fused multi‑conformer features; validate top‑k vs vendor.
3. Extend evaluator diagnostics so top‑k reports list contributing conformers and score breakdowns, helping spot systematic gaps before enlarging the dataset.
4. Once AutoML parity/lift is demonstrated on Phase‑0 (top‑3 hit rate), lock it in code, log the change here, and then expand the benchmark set (≥5 additional ASD proteins) ahead of the Gate‑0 decision.
