# Repository Guidelines

## Research Focus & Scope
- Goal: working scientific proof‑of‑concept, not production software.
- Priorities: scientific fidelity to DeepAllo, reproducibility, and clear experiment metadata.

## Active Workstreams — 2025‑10‑12
- Local dev context: user runs on a personal macOS machine; avoid heavyweight installs or long-running system tweaks without explicit go-ahead.
- Phase‑1 “Topo & Generalisation” push: unify the AlloFlow stack (no more separate PoC vs Lite), improve topology (3‑D PH, multi-scale descriptors), calibrate rankers, and produce diagnostics that explain per-target wins/losses.
- Benchmark remit: maintain DeepAllo compatibility while expanding evaluation to the full 165-target train manifest and the 42-target test set; plan for remote-homology/holdout splits.
- Diagnostics & research: log hypotheses in `research_paper/progress_core.md`, surface per-cluster conformer/PH metrics, and design ablations to tie improvements to specific features before moving to new proteins.
- Gatekeepers: treat `research_paper/progress_core.md` as the source of truth for experiments; upgrades must demonstrate lift on the DeepAllo test set before we call them ready for external datasets.
- MTL dataset alignment: use the vendor manifests `data/deepallo_train_ids_chains.txt` / `data/deepallo_test_ids_chains.txt` (PDB:CHAIN) with `--no-auto-chain` in every `scripts/run_phase0_autoeval.py` invocation (autotrain does this for you). No multi-chain expansion unless explicitly requested.
- Progress log rule: treat `research_paper/progress.md` as append-only—add new dated sections for updates instead of editing historical entries.

## Project Structure & Modules
- `alloflow_lite/`: Lite (NMA) code. Key modules: `deepallo_api.py` (DeepAllo JSON wrapper), `anm.py` (ProDy ANM sampling), `aggregate.py` (cross-conformer clustering), `eval.py` (Phase-0 metrics helper). Higher-level Lite features (topology, calibration, datasets) are still TODO.
- `vendor/deepallo-main/`: Upstream DeepAllo (GPLv3). Do not modify; import or wrap only.
- `docs/`, `research_paper/`, `task.md`: Methods, papers, and roadmap. Use the naming “AlloFlow-Lite (NMA)”; Full/flow is a hypothesis.
- `requirements-lite-gpu.txt`: Inherits DeepAllo’s pins and adds Lite extras.

## Build, Run, and Dev
- Clone + hooks: `git clone <repo> && cd AlloFlow && pre-commit install`.
- Env bootstrap: `conda create -n alloflow python=3.11` → `conda activate alloflow`; upgrade tooling via `python -m pip install --upgrade pip setuptools wheel`.
- Python deps: `python -m pip install -r requirements-lite-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu128` (CPU works; CUDA speeds up DeepAllo). Install `biopython` manually if it did not land transitively. We now rely on AutoGluon 1.4.0 + PyTorch Lightning 2.5.2 (compatible with Torch 2.7.0); keep the scikit-learn 1.5.2 and xgboost 2.0.3 pins unchanged unless you plan to revalidate the vendor training pipeline.
- Vendor baseline check on new stack: `python scripts/fetch_deepallo_assets.py` then `scripts/run_deepallo_baseline.sh` (add `--skip-preprocess` after the first full run). Logs land in `test_results/baseline/<timestamp>/`.
- Native deps: via conda-forge: `conda config --add channels conda-forge` (once) then `conda install prody=2.6.1 fpocket`; verify with `fpocket -V` and `python -c "import prody; print(prody.__version__)"`.
- Optional cache: `huggingface-cli download cosbi-ku/deepallo-mtl ...` and `danielqvu/deepallo-automl ...` to avoid repeated downloads; our scripts cache under `models/{deepallo,autogluon}` (fallback still supports `cosbi-ku/deepallo-automl`).
- Smoke tests: `PYTHONPATH=$PWD pytest tests/test_aggregate_smoke.py tests/test_eval_smoke.py`.
- First benchmark (single target): `PYTHONPATH=$PWD python scripts/run_phase0_benchmark.py --targets 3BCR:A --cpu --local`; outputs in `test_results/{vendor_deepallo,POC_alloflow,ground_truth}/` and `test_results/pdbs/`.
- Phase‑0 auto-eval loop (full 42-target DeepAllo test set from `data/deepallo_test_ids.txt`): `PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu --local --topk 1,3 --out test_results/phase0_eval.json`. Use `--targets PDB:CHAIN ...` to override with specific targets.
- Dev helpers: `pre-commit run -a` before commits.
- When sharing commands, do **not** add `--cpu` or `--local` by default; only include those flags when the user explicitly asks for CPU-only or cached runs.

## Coding Style & Naming
- Python 3.11; format with Black (88 cols) and isort; lint with flake8 (E203/W503 ignored).
- Prefer type hints and small, single‑purpose functions. Snake_case for Python; do not change vendor code.
- Always use “Lite (NMA)” terminology; avoid “Enhanced”. Keep truth‑in‑advertising: Full/flow is hypothetical until pinned.

## Testing Guidelines
- No formal test suite yet. Add focused smoke tests under `tests/` (pytest) for new modules.
- Validate on a few PDBs (e.g., 3BCR:A). Log mapping coverage (see `invariants.py`). Avoid network in tests when possible.

## Commit & PR Guidelines
- Conventional commits preferred: `feat:`, `fix:`, `docs:`, `refactor:`, `chore:`.
- PRs: describe scope, link to `task.md` item(s), include logs/screenshots (JSON outputs, timings), and note any perf/regression impact.
- Keep changes minimal and scoped; do not vendor‑copy GPL code out of `vendor/`.

## Security & Configuration
- Licensing: DeepAllo is GPLv3. Interact via wrappers/subprocess; don’t redistribute modified vendor code.
- Don’t commit large artifacts, model weights, or secrets. Caches live under `.cache/` at runtime.
