# AlloFlow — Project Overview

AlloFlow is an exploration of allosteric-pocket discovery via two complementary modes:

- **AlloFlow-Lite (NMA)** — the current focus. Uses ANM-generated conformer ensembles plus the vendored DeepAllo predictor, with cross-conformer aggregation and ranking tweaks.
- **AlloFlow-Full (flow/diffusion)** — a research hypothesis around learned ensemble generation; no public checkpoint yet.

## Quick Links

- 📘 Lite Phase-0 playbook (setup, automation, tuning): [`docs/LITE_PHASE0.md`](docs/LITE_PHASE0.md)
- 📄 Lite methodology background: [`docs/METHODS_LITE.md`](docs/METHODS_LITE.md)
- 🧭 Research log & decisions: [`research_paper/progress.md`](research_paper/progress.md)
- 📑 Hypotheses & protocols: [`docs/PROTOCOLS.md`](docs/PROTOCOLS.md)
- 🧬 Vendor baseline (DeepAllo, GPLv3): [`vendor/deepallo-main/`](vendor/deepallo-main)

## Current Focus (October 2025)

- **Phase‑1 “Topo & Generalisation” push:** Move beyond Phase‑0 parity and turn Lite (NMA) into a publishable, state-of-the-art ensemble method. Priorities: richer topology on actual pocket geometry, calibrated rankers, and robust cross-target validation (train vs DeepAllo test set). We now mirror the vendor’s multitask (MTL) dataset exactly by reading `data/deepallo_train_ids_chains.txt` / `data/deepallo_test_ids_chains.txt` (PDB:CHAIN manifest) and running evaluations with `--no-auto-chain`.
- **Scientific hypotheses under test:** Do learned weights over multi-conformer fpocket + 3‑D persistent homology features lift top‑1/3 performance on unseen proteins? Can diagnostics (per-cluster conformer contributions, PH variance) explain failures and guide feature gating?
- **Documentation & reproducibility upgrades:** Fold PoC/Base learnings into a single “AlloFlow” stack, keep automation scripts authoritative, and log every experiment in `research_paper/progress_core.md`.

## Getting Started (Lite)

1. Follow the environment + dependency steps in the [Lite Phase-0 playbook](docs/LITE_PHASE0.md#1-environment-setup).
2. Run the one-shot automation (truth → benchmark → evaluation) as described in the [workflow section](docs/LITE_PHASE0.md#2-phase-0-automation-workflow).
3. Inspect `test_results/phase0_eval.json` and the Parquet feature tables; log findings in `research_paper/progress.md`.

## Phase-0 Automation at a Glance

```bash
PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py
```

- Outputs: `test_results/{ground_truth,vendor_deepallo,POC_alloflow,features}/`, summary metrics in `test_results/phase0_eval.json`.
- Default ANM ensemble: 8 conformers covering ± displacements of the lowest four non-trivial modes (original structure retained unless `--no-original` is set).
- Optional flags: `--targets-file data/deepallo_train_ids_chains.txt --no-auto-chain` reproduce the vendor MTL train cohort one chain per PDB; use `data/deepallo_test_ids_chains.txt` for held-out evaluation. The `--cpu`, `--local`, and `--targets` overrides remain for constrained runs.
- Dev hook: automation internals now live in `alloflow_lite/automation/{targets,truths,phase0,reports}.py`, so you can script custom sweeps without cloning the CLI.

### Vendor-Aligned Preprocessing (optional)

To reproduce DeepAllo’s 1–4 preprocessing (PasserRank lineage) without pickle files:

```bash
PYTHONPATH=$PWD python scripts/run_vendor_preprocess.py \
  --out-root data/vendor_prep --pdb-dir data/pdbs \
  --distance-thresh 10 --identity-thresh 0.25 --n-atoms 9
```

This emits JSON artifacts under `data/vendor_prep/` (`pdb_info.json`, `pdb_distance.json`, `pdb_diverse.json`, `featurized/<PDB>.json`). Add `--emit-pickle` to also write `.pkl` files alongside JSON for easier sharing.
It mirrors vendor rules (single modulator chain; resolution≤3Å unless `--skip-resolution`; nearest‑pocket positive and ≥9‑atom rule) while staying compatible with our environment.
  

## Contribution Notes

- Respect the vendored DeepAllo licensing (GPLv3) when redistributing artefacts.
- Keep Phase-0 tweaks reproducible: document changes in `research_paper/progress.md`, and prefer scripts over notebooks for automation.
- For larger architectural ideas (Lite upgrades, Full-mode hypotheses), start with an entry in `docs/PROTOCOLS.md` and link to supporting experiments.

---

Questions or TODOs? Check `task.md` or open an issue in the research log.
