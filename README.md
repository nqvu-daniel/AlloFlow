# AlloFlow

AlloFlow is a research proof of concept for studying how conformational changes affect predicted allosteric pockets in proteins. It uses DeepAllo as an upstream baseline.

- **AlloFlow-Lite (NMA)** adds conformer sampling, cross-conformer aggregation, ranking, and evaluation around the baseline.
- **AlloFlow-Full (flow/diffusion)** is a research hypothesis for learned ensemble generation. This repository does not include a public Full checkpoint.

The Phase 0 benchmark is intended to test whether the ensemble approach improves on single-structure predictions. See the [research log](research_paper/progress.md) for the recorded experiments and their scope.

## Where to start

- [Lite Phase 0 playbook](docs/LITE_PHASE0.md) documents the research environment, model assets, and benchmark.
- [Lite methodology](docs/METHODS_LITE.md) explains the approach.
- [Protocols](docs/PROTOCOLS.md) tracks hypotheses and experimental plans.
- [`alloflow_lite/`](alloflow_lite) contains the project code. [`vendor/deepallo-main/`](vendor/deepallo-main) contains the GPLv3 upstream baseline.

The benchmark setup depends on external models and native tools. The workflow is documented in the playbook and was not run end to end for this README.

## Branches

`main` is the default branch. The [`rollback-09dc3a6`](../../tree/rollback-09dc3a6) branch is a separate line of development from Oct 12–13, 2025 that adds chain-scoped ANM, vendor preprocessing and topology gating experiments (Phase 1 work). It diverged from `main` and has not been merged.

## Credits and licensing

AlloFlow builds on the work of others:

- **DeepAllo** (Moaaz Khokhar, Ozlem Keskin, Attila Gursoy; [paper](https://doi.org/10.1093/bioinformatics/btaf294)) is the upstream baseline. Its code is vendored unmodified under [`vendor/deepallo-main/`](vendor/deepallo-main) and is licensed under GPLv3. AlloFlow-Lite wraps it and does not claim it.
- Pocket detection uses **fpocket**, conformer generation uses **ProDy** (ANM), and the scoring head uses **AutoGluon** and a ProtBERT language model. These are external tools with their own licenses.
- The conformer-ensemble aggregation, evaluation scripts and research log in `alloflow_lite/`, `scripts/` and `research_paper/` are original work in this repository.

Results in the research log come from small evaluation sets and are exploratory, as described in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).
