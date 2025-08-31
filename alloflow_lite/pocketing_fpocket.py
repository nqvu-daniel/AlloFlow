"""
Purpose: Run fpocket on each conformer and aggregate pocket candidates across conformers.
Implement:
- CLI invocation or library binding to fpocket.
- Cross-conformer pocket matching (e.g., centroid + overlap thresholds; optional surface-based matching).
- Derive per-pocket statistics: volume mean/std, druggability mean/std, opening frequency (p_open).
Outputs: serialized pocket clusters and descriptors.
"""
