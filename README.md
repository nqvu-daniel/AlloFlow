# AlloFlow — Status and Naming

Status: developing Lite (NMA) mode; Full (flow/diffusion) is a research hypothesis not yet pinned to a public checkpoint.

- Modes
  - AlloFlow-Full = flow-matching learned ensembles (future; hypothesis-level)
  - AlloFlow-Lite (NMA mode) = ProDy ANM-based ensembles (current focus)

- Naming
  - We use “Lite (NMA)” consistently across the repo. Earlier drafts used “Enhanced (NMA)” — that term is deprecated to avoid confusion.

- Where to start
  - Methods (Lite): `docs/METHODS_LITE.md`
  - Methods (Full, hypothesis): `docs/METHODS_FULL.md`
  - Protocols & hypotheses: `docs/PROTOCOLS.md`
  - System paper (architecture): `research_paper/alloflow.md`
  - Lite validation paper: `research_paper/alloflow-lite.md`
  - Roadmap/tasks: `task.md`
  - Phase‑0 PoC runner: `python -m alloflow_lite.poc --help`
  - Setup script: `./scripts/install_dependencies.sh` bootstraps the virtualenv, pip packages, and fpocket.

- Vendor baseline
  - DeepAllo lives under `vendor/deepallo-main/` (GPLv3). We keep it isolated and, where needed, invoke it as a subprocess. Respect GPL when redistributing.

- Current goal
  - Validate that Lite (ANM) ensemble aggregation improves over single-structure baselines, with calibrated outputs and reproducible splits.

- Current implementation status (2025-09):
  - Phase-0 PoC loop (ANM sampling → DeepAllo wrapper → residue-set clustering → JSON artifacts) is implemented.
  - Evaluation helper reports top-k hits for aggregate vs single-structure baselines given curated residue sets.
  - Persistent homology/PRS features, new model training + calibration, dataset manifests/splits, and reported metrics from the papers remain **future work**.
  - The batch benchmark script (`scripts/run_phase0_benchmark.py`) is ready for CUDA-capable machines; install the full requirements (including Biopython/fpocket) before running so the vendored DeepAllo utilities load correctly.

## Environment

- Create/activate a Python 3.11 conda env first (required for vendor pins):
  - `conda create -n alloflow python=3.11`
  - `conda activate alloflow`
- Use DeepAllo’s pinned GPU stack (CUDA 11.8): `pip install -r requirements-lite-gpu.txt`
  - Inherits `vendor/deepallo-main/requirements.txt` (Torch 2.2.2+cu118, AutoGluon, Transformers) and adds ProDy + HF Hub utilities needed by Lite (NMA).
- Install fpocket binary via conda-forge (recommended):
  - `conda config --add channels conda-forge`
  - `conda install fpocket`
  - Verify: `fpocket -V` (DeepAllo expects `<PDB>_out/pockets/pocketN_atm.pdb` layout)
- Automated bootstrap: `./scripts/install_dependencies.sh` (creates `.venv`, installs Python deps, attempts fpocket install when `conda` is available).

Additional Python deps beyond the vendor stack: `requests`, `prody`, and `huggingface_hub` are pinned in `requirements-lite-gpu.txt`. Ensure `biopython` from the vendor requirements installs cleanly (needed for `utils.sequence_indices`).

Tip: If you’ve already installed the vendor requirements directly, you can just `pip install prody huggingface_hub` to enable the Lite extras. The Python `fpocket` package on PyPI is not the CLI binary; use the conda package above for the executable.

## PoC Quickstart (Phase‑0)

- Generate ANM conformers, run DeepAllo per conformer, and aggregate pockets by majority vote:
  - `python -m alloflow_lite.poc --pdb path/to/3BCR.pdb --chain A --out ./runs/3BCR_A --n 8`
  - Options: `--cpu` to force CPU; `--local` to require local HF files only; `--jaccard 0.4` to tune residue overlap; `--center 6.0` to require centroid proximity (Å); `--no-original` to exclude the base structure.
  - Outputs under `--out`:
    - `conformers/` PDBs, `results/*.json` per conformer, `aggregate.json` ranked clusters, `meta.json` run metadata.
  - Evaluate vs ground truth: `python -m alloflow_lite.eval --aggregate ./runs/3BCR_A/aggregate.json --baseline ./runs/3BCR_A/results/conformer_base.json --truth path/to/3BCR_truth.json`
- Automated batch run: `python scripts/run_phase0_benchmark.py`
  - Downloads ASD-derived PDBs (1KFL, 3PG9, 1OF6), runs vendor DeepAllo + PoC, and writes artifacts under `test_results/`.
  - Use `--cpu` to force CPU runs or `--targets PDB:CHAIN ...` to override the defaults. The vendor DeepAllo pipeline expects CUDA checkpoints; for best throughput run on an NVIDIA-equipped host and allow Hugging Face downloads (or pre-populate `.cache/`).
