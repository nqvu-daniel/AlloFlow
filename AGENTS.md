# Repository Guidelines

## Research Focus & Scope
- Goal: working scientific proof‑of‑concept, not production software.
- Priorities: scientific fidelity to DeepAllo, reproducibility, and clear experiment metadata.

## Project Structure & Modules
- `alloflow_lite/`: Lite (NMA) code. Key modules: `deepallo_api.py` (DeepAllo JSON wrapper), `anm.py` (ProDy ANM sampling), `aggregate.py` (cross-conformer clustering), `eval.py` (Phase-0 metrics helper). Higher-level Lite features (topology, calibration, datasets) are still TODO.
- `vendor/deepallo-main/`: Upstream DeepAllo (GPLv3). Do not modify; import or wrap only.
- `docs/`, `research_paper/`, `task.md`: Methods, papers, and roadmap. Use the naming “AlloFlow-Lite (NMA)”; Full/flow is a hypothesis.
- `requirements-lite-gpu.txt`: Inherits DeepAllo’s pins and adds Lite extras.

## Build, Run, and Dev
- Create env (GPU stack): `pip install -r requirements-lite-gpu.txt`
- Install fpocket (conda-forge):
  - `conda config --add channels conda-forge`
  - `conda install fpocket`  (verify: `fpocket -V`)
- Run DeepAllo wrapper (full pocket scores):
  - `python -m alloflow_lite.deepallo_api --pdb path/to/3BCR.pdb --chain A --out pockets.json`
- Generate ANM conformers (example):
  - `python -c "from alloflow_lite.anm import generate_conformers; generate_conformers('3BCR.pdb','./out')"`
- Dev helpers: `pre-commit install` then `pre-commit run -a` before commits.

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
