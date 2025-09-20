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

## Current Focus (September 2025)

- Phase-0 validation for Lite (NMA): demonstrate that ANM ensembles + aggregation meet or beat the single-structure DeepAllo baseline on ASD targets.
- Ranking improvements: export per-pocket feature tables, tune heuristic blend weights (Optuna), and prepare for a learned ranker (LambdaRank).
- Benchmark hygiene: keep Phase-0 automation reproducible, log every experiment in the progress tracker, and expand the target set once Gate-0 criteria are satisfied.

## Getting Started (Lite)

1. Follow the environment + dependency steps in the [Lite Phase-0 playbook](docs/LITE_PHASE0.md#1-environment-setup).
2. Run the one-shot automation (truth → benchmark → evaluation) as described in the [workflow section](docs/LITE_PHASE0.md#2-phase-0-automation-workflow).
3. Inspect `test_results/phase0_eval.json` and the Parquet feature tables; log findings in `research_paper/progress.md`.

## Phase-0 Automation at a Glance

```bash
# assumes env is activated and requirements installed
PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu --local
```

- Outputs: `test_results/{ground_truth,vendor_deepallo,POC_alloflow,features}/`, summary metrics in `test_results/phase0_eval.json`.
- Blend weight tuning and reranking workflow: see [`docs/LITE_PHASE0.md#4-blend-weight-tuning-optuna-loop`](docs/LITE_PHASE0.md#4-blend-weight-tuning-optuna-loop).

## Contribution Notes

- Respect the vendored DeepAllo licensing (GPLv3) when redistributing artefacts.
- Keep Phase-0 tweaks reproducible: document changes in `research_paper/progress.md`, and prefer scripts over notebooks for automation.
- For larger architectural ideas (Lite upgrades, Full-mode hypotheses), start with an entry in `docs/PROTOCOLS.md` and link to supporting experiments.

---

Questions or TODOs? Check `task.md` or open an issue in the research log.

