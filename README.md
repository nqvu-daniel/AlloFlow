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

## New User Setup (Lite PoC)

1. Clone + hooks: `git clone <repo> && cd AlloFlow && pre-commit install`.
2. Create env: `conda create -n alloflow python=3.11` then `conda activate alloflow`; upgrade tooling via `python -m pip install --upgrade pip setuptools wheel`.
3. Install Python deps: `python -m pip install -r requirements-lite-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu118` (works on CPU-only too). If Biopython was not installed transitively, run `pip install biopython`.
4. Native tools: `conda config --add channels conda-forge` (once) then `conda install prody=2.4.1 fpocket`; confirm with `fpocket -V` and `python -c "import prody; print(prody.__version__)"`.
5. Optional cache: `huggingface-cli download cosbi-ku/deepallo-mtl ...` and `cosbi-ku/deepallo-automl ...` to avoid large downloads at runtime.
6. Smoke tests: `PYTHONPATH=. pytest tests/test_aggregate_smoke.py tests/test_eval_smoke.py` (export `PYTHONPATH=$PWD` if needed).
7. First run: `python scripts/run_phase0_benchmark.py --targets 3BCR:A --cpu --local`. Structures land in `test_results/pdbs/` (with mmCIF→PDB fallback + SEQRES injection), and results in `test_results/{vendor_deepallo,POC_alloflow}/`.

- Current implementation status (2025-09):
  - Phase-0 PoC loop (ANM sampling → DeepAllo wrapper → residue-set clustering → JSON artifacts) is implemented.
  - Evaluation helper reports top-k hits for aggregate vs single-structure baselines given curated residue sets.
  - `scripts/run_phase0_benchmark.py` now falls back to downloading mmCIF and converts to PDB on the fly; longer term we need first-class mmCIF ingestion across Lite (tracked as a TODO).
  - Persistent homology/PRS features, new model training + calibration, dataset manifests/splits, and reported metrics from the papers remain **future work**.
  - The batch benchmark script (`scripts/run_phase0_benchmark.py`) is ready for CUDA-capable machines; install the full requirements (including Biopython/fpocket) before running so the vendored DeepAllo utilities load correctly.

## Environment

- Fresh conda env (Python 3.11):
  ```
  conda create -n alloflow python=3.11
  conda activate alloflow
  ```
- Update packaging tools (avoids slow resolver fallbacks): `python -m pip install --upgrade pip setuptools wheel`
- Install the vendor stack + Lite overlay (CUDA 11.8 wheels): `python -m pip install -r requirements-lite-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu118`
  - The overlay drops the pip-only `fpocket` entry and realigns versions for AutoGluon 1.1.1: `scikit-learn==1.4.0` (<1.4.1; matches vendor pickle), `torchmetrics==1.2.1` (<1.3.0), `xgboost==2.0.3` (<2.1), `transformers==4.40.2` (<4.41), and `accelerate==0.21.0` (<0.22).
- Pull native deps from conda-forge:
  ```
  conda install prody=2.4.1 fpocket
  fpocket -V
  ```
  - ProDy ≤2.4.1 wheels on PyPI require `numpy<1.24`; the conda build works with DeepAllo’s `numpy==1.26.4`.
- Optional bootstrap alternative: `./scripts/install_dependencies.sh` (creates `.venv`, installs pip deps, then reminds you to `conda install prody=2.4.1` and `fpocket` if they are missing).

The only Lite-specific Python packages left on pip are `huggingface_hub` and `requests`; the rest comes from the vendor stack. Ensure `biopython` from the vendor requirements installs cleanly (used by `utils.sequence_indices`).

## PoC Quickstart (Phase‑0)

- Generate ANM conformers, run DeepAllo per conformer, and aggregate pockets by majority vote:
  - `python -m alloflow_lite.poc --pdb path/to/3BCR.pdb --chain A --out ./runs/3BCR_A --n 8`
  - Options: `--cpu` to force CPU; `--local` to require local HF files only; `--jaccard 0.4` to tune residue overlap; `--center 6.0` to require centroid proximity (Å); `--no-original` to exclude the base structure.
  - Outputs under `--out`:
    - `conformers/` PDBs, `results/*.json` per conformer, `aggregate.json` ranked clusters, `meta.json` run metadata.
  - Evaluate vs ground truth: `python -m alloflow_lite.eval --aggregate ./runs/3BCR_A/aggregate.json --baseline ./runs/3BCR_A/results/conformer_base.json --truth path/to/3BCR_truth.json`
- Automated batch run: `python scripts/run_phase0_benchmark.py`
  - Downloads ASD-derived PDBs (1KFL, 3PG9, 1OF6), runs vendor DeepAllo + PoC, and writes artifacts under `test_results/`.
  - Use `--cpu` to force CPU runs or `--targets PDB:CHAIN ...` to override the defaults. Pass `--local` if you have already cached the Hugging Face weights and want to skip network access. The vendor DeepAllo pipeline expects CUDA checkpoints; for best throughput run on an NVIDIA-equipped host and allow Hugging Face downloads (or pre-populate `.cache/`).

