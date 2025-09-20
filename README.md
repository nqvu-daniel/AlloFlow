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

- Current implementation status (in progress, 2025-09):
  - Phase-0 PoC loop (ANM sampling → DeepAllo wrapper → residue-set clustering → JSON artifacts) is live and being tuned.
  - Evaluation helper reports top-k hits for aggregate vs single-structure baselines given curated residue sets.
  - `scripts/run_phase0_benchmark.py` now falls back to downloading mmCIF and converts to PDB on the fly; longer term we need first-class mmCIF ingestion across Lite (tracked as a TODO).
  - Persistent homology/PRS features, new model training + calibration, dataset manifests/splits, and reported metrics from the papers remain **future work**.
  - The batch benchmark script (`scripts/run_phase0_benchmark.py`) is ready for CUDA-capable machines; install the full requirements (including Biopython/fpocket) before running so the vendored DeepAllo utilities load correctly.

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

- Batch evaluation: `PYTHONPATH=$PWD python scripts/run_phase0_eval.py --topk 1,3 --out test_results/phase0_eval.json`



  - Alternatively run `python -m scripts.run_phase0_eval ...` so the local package resolves.
  - Scans `test_results/POC_alloflow/<PDB_CHAIN>/aggregate.json`, pairs with vendor outputs in `test_results/vendor_deepallo/`, loads truth sets from `test_results/ground_truth/`, and emits per-target plus mean metrics. Missing artifacts are reported in the `missing` block of the JSON payload.

- OR: `PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py`
  - Generates ASD truths (if absent), re-runs the Phase‑0 benchmark across the vendor protein list, and evaluates aggregate vs baseline (defaults to top‑1/top‑3 at J≥0.4).
  - Emits per-pocket feature tables at `test_results/features/<PDB_CHAIN>.parquet` combining ensemble clusters, baseline pockets, fpocket descriptors, and truth-hit labels. Install `pyarrow` if Pandas requests a Parquet engine.
- Set `ALLOFLOW_LITE_RANKER=blend` (optional `ALLOFLOW_LITE_BLEND_WEIGHTS=persistence=0.5,prob_mean=0.3,prob_max=0.2`) before running the PoC to exercise the heuristic ranking blend; unset the variable to return to the persistence-first ordering.

### Quick Blend-Tuning Loop

When the full benchmark takes a while, reuse existing outputs instead of rebuilding conformers each trial:

1. Run the full pipeline once (see above) so `test_results/{POC_alloflow,vendor_deepallo,ground_truth}` are populated.
2. For automated sweeps, install Optuna (`pip install optuna`) and call `PYTHONPATH=$PWD python scripts/tune_blend.py --trials 50 --metric top3`. The tuner reuses cached artefacts, searches weight combinations, and writes the best summary to `test_results/phase0_blend_optuna.json`.
3. For manual tinkering or custom scoring, skip heavy work with `PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --skip-truth --skip-benchmark --skip-eval`, then in a notebook or small script recompute `_blend_score` per cluster and pass the reordered list to `alloflow_lite.eval.evaluate`. Example stub:

   ```python
   import json, os
   from pathlib import Path
   from alloflow_lite.aggregate import _blend_score, _parse_blend_weights
   from alloflow_lite.eval import evaluate

   repo = Path.cwd()
   weights = _parse_blend_weights("persistence=0.5,prob_mean=0.3,fpocket_score=0.2")
   agg = repo / "test_results/POC_alloflow/3BCR_A/aggregate.json"
   tmp = json.loads(agg.read_text())
   for c in tmp["clusters"]:
       c["rank_score"] = _blend_score(c, weights)
   tmp["clusters"].sort(key=lambda c: c["rank_score"], reverse=True)
   tmp_path = repo / "tmp_3BCR_A.json"
   tmp_path.write_text(json.dumps(tmp, indent=2))
   report = evaluate(tmp_path,
                     baseline_path=repo/"test_results/vendor_deepallo/3BCR_A_deepallo.json",
                     truth_path=repo/"test_results/ground_truth/3BCR_A_truth.json",
                     topk=(1,3))
   print(report["aggregate"]["top3_hit"], report["aggregate"]["best_jaccard"])
   ```
4. Wrap the snippet (or the new tuner) in a bigger experiment if needed; rerun the heavy pipeline only after you’ve settled on weights.

Every Optuna run writes a summary JSON under `test_results/phase0_blend_optuna.json` containing the best weight vector, mean metrics, and per-target scores—use that file to seed `ALLOFLOW_LITE_BLEND_WEIGHTS` before re-running the official auto-eval pass.
