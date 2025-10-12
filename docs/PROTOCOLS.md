# PROTOCOLS (Pre-register before implementing)

Status: Lite (NMA) Phase‑1 “Topo & Generalisation”; Full remains a hypothesis (unpinned).

Implementation note (2025-10): Phase‑0 PoC/Base work is locked in scripts. Phase‑1 experiments expand topology, diagnostics, calibration, and evaluation splits on top of the existing ANM + DeepAllo aggregation stack. Flow-mode remains future work.

Scope Note

- Hypothesis 3 concerns the Full/flow‑mode improving over Lite. As the flow‑mode is not yet implemented (hypothesis-level only), H3 remains preregistered but untested. Results will only be reported once the Full mode is concretely pinned and implemented.

## Hypotheses
1. Lite ensembles improve Top‑k pocket hit‑rate vs single-structure baselines.
2. Calibrated predictions (ECE, Brier) outperform baselines.
3. Full (learned ensembles) increase cryptic-pocket recall @ fixed FP over Lite on at least one target.

## Datasets
- Curated targets with known cryptic/allosteric sites (PDB/UniProt IDs).
- Protein-wise grouping; family-wise holdout; ≤40% identity across splits.

## Metrics
- AUPR, ROC-AUC, Top‑k@{1,3}, cryptic‑recall@FP.
- Calibration: ECE, Brier, reliability diagrams.
- Compute: wall-clock, GPU-hours.

## Figures
- F1: Lite vs single‑structure.
- F2: Calibration.
- F3: Pocket evolution across conformers.
- F4: Full vs Lite (benefit vs cost).

## Deviations
Document any change from the above with rationale and timestamps.
