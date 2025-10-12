# AlloFlow-Lite (NMA) — Progress Log (Stub)

- Archived previous progress log to `research_paper/progress_archive_2025-10-07.md` (append-only history preserved).
- Core, append-only progress now lives in `research_paper/progress_core.md`.
- ASD benchmark table and top‑k Jaccard metrics: `research_paper/progress_core.md:61`.

2025‑10‑07 — Transition Note
- Change/Result: Switched to a core-only progress log to focus on architecture changes, scientific findings, and evaluation/logging outcomes.
- Pointers: `research_paper/progress_core.md` (core), `research_paper/progress_archive_2025-10-07.md` (archive).

2025‑10‑12 — ANM Sampling Policy: 30 Modes × ± → ~60 Conformers per Chain
- Question: What is the literature‑consistent, reproducible way to generate conformers that expose cryptic/allosteric pockets without MD?
- Evidence:
  - Wenjun Zheng, Proteins (2021), “Predicting cryptic ligand binding sites based on normal modes guided conformational sampling” (doi:10.1002/prot.26027): sampling along each of the lowest 30 modes is near‑optimal to restructure cryptic sites for detection.
  - Wenjun Zheng, J. Chem. Phys. (2023), “Predicting allosteric sites using fast conformational sampling as guided by coarse‑grained normal modes” (doi:10.1063/5.0141630): applies the same scheme to allosteric exemplars; 1–2 h per protein; integrates with pocket finders.
- Change/Result (code):
  - Chain‑scoped ANM: restrict ANM selection to the evaluated chain’s CA atoms to keep ensembles per‑chain.
  - Enumerative schedule: deterministically sample ± displacements across the first 30 non‑trivial modes (skip 6 rigid‑body), yielding ~60 conformers. If fewer are requested, use a prefix; if more, cycle.
  - Amplitude policy: scale each mode’s eigenvector to hit a target backbone RMSD (~1.0 Å) within [0.6, 1.5] Å acceptance. Keep sampling deterministic by seed and add light jitter (±10%) to avoid identical RMSDs.
  - Caching: include the chain ID in the conformer cache key to avoid cross‑chain reuse.
- Rationale: Matches Zheng 2021/2023 recommendations (lowest 30 modes suffice), maximizes coverage (one + and one − per mode), and preserves reproducibility. Per‑chain ensembles remove cross‑chain coupling in multi‑chain entries.
- Files touched: `alloflow_lite/anm.py` (defaults to 30×±, chain‑scoped selection; enumerative schedule), `alloflow_lite/poc.py` (pass chain_id; cache key includes chain).
- Notes:
 - “MCPS” diagnostics (mode collectivity/participation) remain optional; selection still follows the lowest‑frequency ordering per ANM, as per literature. We can add a diagnostics log later if needed without affecting the sampling schedule or results.
  - Defaults honor the Phase‑0 scope. No vendor code changes; DeepAllo interaction unchanged.

2025‑10‑12 — Phase‑1 “Topo & Generalisation” kick-off
- Change/Result: Locked the documentation and plan for the Phase‑1 SOTA push (topology on real pocket geometry, calibrated rankers, diagnostics) and recorded train/test benchmark baselines for vendor vs Lite heads.
- Evidence: `research_paper/progress_core.md` entries dated 2025‑10‑12; `test_results/phase0_eval_*test*.json`.

2025‑10‑12 — Research plan note
- Change/Result: Documented literature supporting compact ANM ensembles (Greener & Sternberg 2015; Yao et al. 2016; Zheng 2020/2023) and PH gating (Cohen-Steiner et al. 2007; Fasy et al. 2014; Bubenik 2015). Planned experiments include ensemble sweeps, PH gating calibration, coordinate-based PH ablations, and cross-target ranker validation.
- Evidence: `research_paper/progress_core.md` (2025‑10‑12 entries), README/docs updates, cited DOIs.
