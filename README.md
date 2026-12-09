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
