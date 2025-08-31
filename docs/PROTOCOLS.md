# PROTOCOLS (Pre-register before implementing)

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
