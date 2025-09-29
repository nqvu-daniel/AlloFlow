# AlloFlow-Lite Phase-0 Playbook (ANM Track)

This note captures the day-to-day workflow for the Lite (normal mode analysis) line of work. It expands on the high-level README so you have one place for environment setup, automation commands, and the blend-weight tuning loop while documenting how the **PoC graduates into Lite** instead of remaining a barebones sandbox. Remember that the PoC is synonymous with **Phase‑0 skeleton work**—we keep it lightweight on purpose so we can bring the core loop up quickly before layering Lite-specific features.

## Tier Overview (why this doc exists)

| Tier | Ensemble engine | Feature stack | Status | Purpose |
| --- | --- | --- | --- | --- |
| **AlloFlow‑POC** | ANM (fixed seeds) | Vendor DeepAllo exports + heuristic blend | ✅ running | Fast sandbox for Phase‑0 experiments, manual tuning, no guarantees |
| **AlloFlow‑Base** | ANM (deterministic orchestration) | Same as PoC but with locked hyperparameters + eval logs | 🔄 stabilizing | Reference build that proved the top‑k lift vs. DeepAllo using today’s stack |
| **AlloFlow‑Lite (NMA)** | ANM + planned PRS tweaks | Base stack **plus** persistent-homology & diagnostics, calibrated LambdaRank | 🚧 this doc | Publishable Lite pipeline with reproducible scripts, diagnostics, documentation |
| **AlloFlow‑Full** | Flow/diffusion generator (P2DFlow/AlphaFlow, TBD) | Lite features + richer topology + advanced classifiers | 📝 roadmap | Future high-fidelity mode once flow ensembles are implemented |

The commands below keep the PoC/Base tooling alive **while capturing the extra instrumentation we need for Lite** (diagnostics, topology hooks, calibration). When you wire in persistent-homology summaries or swap in the LambdaRank model, document the change here so Lite doesn’t silently regress to PoC behavior.

## 1. Environment Setup

1. Clone & prepare hooks:
   ```bash
   git clone <repo>
   cd AlloFlow
   pre-commit install
   ```
2. Create/activate the working env (conda recommended):
   ```bash
   conda create -n alloflow python=3.11
   conda activate alloflow
   python -m pip install --upgrade pip setuptools wheel
   ```
3. Install Python requirements (includes Optuna + PyArrow). Keep the extra index on the same line so pip picks up the CUDA 12.8 wheels:
   ```bash
   python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
       -r requirements-lite-gpu.txt
   ```
   *If Biopython does not arrive transitively, run `pip install biopython`.*
   *Do not loosen the other vendor pins (AutoGluon 1.4.0, scikit-learn 1.5.2, PyTorch Lightning 2.5.2, xgboost 2.0.3) unless you plan to revalidate the full DeepAllo training stack.*
4. Native dependencies (conda-forge):
   ```bash
   conda config --add channels conda-forge  # once per machine
   conda install prody=2.6.1 fpocket
   fpocket -V
   python -c "import prody; print(prody.__version__)"
   ```
5. Optional cache (skip repeated HF downloads):
   ```bash
   huggingface-cli download cosbi-ku/deepallo-mtl --repo-type model --local-dir models/deepallo
   huggingface-cli download danielqvu/deepallo-automl --repo-type model --local-dir models/autogluon
   # Fallback: huggingface-cli download cosbi-ku/deepallo-automl --repo-type model --local-dir models/autogluon
   ```
6. Vendor assets + baseline sanity check (Torch 2.7.0 validation):
   ```bash
   python scripts/fetch_deepallo_assets.py
   chmod +x scripts/run_deepallo_baseline.sh
   scripts/run_deepallo_baseline.sh --skip-preprocess
   ```
   The asset fetch seeds the Zenodo feature pickles and ProtBERT checkpoints, so `--skip-preprocess` is safe even on the very first baseline run. Inspect `test_results/baseline/<timestamp>/baseline.log` and confirm AutoGluon 1.4.0, Torch 2.7.0, Lightning 2.5.2, and scikit-learn 1.5.2 load without warnings. Most days you can skip this baseline run entirely and lean on the pre-trained vendor model cached in step 5—rerun the sequence only after changing dependency pins or when a regression is suspected.
7. Smoke tests (Lite PoC):
   ```bash
   PYTHONPATH=. pytest tests/test_aggregate_smoke.py tests/test_eval_smoke.py
   ```

## 2. Phase-0 Automation Workflow

The helper script wires truth extraction → benchmark → evaluation.

```bash
PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu --local
```

- `--local` enforces offline HF downloads once caches are primed. Drop it if you still need to fetch weights.
- With no extra flags, the script runs the nine-vendor Phase‑0 proteins (2FPL, 2R1R, 3BCR, 4PFK, 1Q5O, 3PEE, 4HO6, 1XMV, 2OZ6). Supply `--targets PDB:CHAIN ...` or feed batched lists when you want broader ASD coverage.
- Outputs land under `test_results/`:
  - `ground_truth/` — ASD residue JSONs
  - `vendor_deepallo/` — DeepAllo baselines
  - `POC_alloflow/<PDB_CHAIN>/` — PoC aggregate + conformer results
  - `features/<PDB_CHAIN>.parquet` — per-pocket feature tables (ensemble + vendor + fpocket + truth flags)
  - `phase0_eval.json` — per-target metrics + means (top-k hit rate, best Jaccard, persistence stats)

**Single target:** supply `--targets PDB:CHAIN ...` to limit the run. Pair `--skip-truth`, `--skip-benchmark`, or `--skip-eval` when reusing existing artefacts.

## 3. Manual PoC Runner & Evaluation (for ad-hoc debugging)

Generate conformers and aggregates directly:

```bash
python -m alloflow_lite.poc --pdb path/to/3BCR.pdb --chain A --out ./runs/3BCR_A --n 8
python -m alloflow_lite.eval --aggregate ./runs/3BCR_A/aggregate.json \
    --baseline ./runs/3BCR_A/results/conformer_base.json \
    --truth test_results/ground_truth/3BCR_A_truth.json --topk 1,3
```

Handy flags:
- `--cpu` forces CPU execution for DeepAllo.
- `--local` requires cached HF artefacts and refuses network fetches.
- `--center` adds centroid distance gating in Å.
- `--no-original` removes the base structure from the conformer ensemble.

## 4. Blend Weight Tuning (Optuna Loop)

Use the cached artefacts to search blend weights without re-running fpocket/DeepAllo:

1. Ensure artefacts are fresh (run Section 2 once).
2. Launch Optuna:
   ```bash
   PYTHONPATH=$PWD python scripts/tune_blend.py --trials 50 --metric top3
   ```
   - Adjust `--metric` (`top1`, `top3`, or `best_jaccard`) and `--targets` as needed.
   - Use `--study-name` / `--storage sqlite:///optuna.db` to resume or inspect studies.
3. Inspect `test_results/phase0_blend_optuna.json`:
   - `best_weights` — normalised blend coefficients for persistence, mean/max probability, vote share, fpocket score.
   - `summary` — mean metrics across targets.
   - `per_target` — individual scores; scan for regressions.
4. Validate the winning weights:
   ```bash
   export ALLOFLOW_LITE_RANKER=blend
   export ALLOFLOW_LITE_BLEND_WEIGHTS="persistence=0.55,prob_mean=0.25,fpocket_score=0.2"
   PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu --local --skip-truth --skip-benchmark
   unset ALLOFLOW_LITE_RANKER ALLOFLOW_LITE_BLEND_WEIGHTS
   ```

## 5. LightGBM LambdaRank Tuning

Once the Phase-0 auto-eval pipeline has exported features into
`test_results/features/`, switch to the data-driven ranker workflow. The new
Optuna driver at `scripts/tune_lgbm_ranker.py` trains a LightGBM LambdaRank
model using leave-one-target-out cross-validation and persists the best model
to `models/rankers/lgbm_phase0.txt` (or a path of your choice).

Quickstart command sequence:

1. Refresh artefacts (and regenerate parquet features):

   ```bash
   PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu --local --topk 1,3
   ```

   > This default run covers the nine vendor Phase‑0 proteins. Start here for quick iteration; add `--targets ...` if you need a broader ASD slice before tuning.

2. Ensure LightGBM is available (skip if already installed):

   ```bash
   python -m pip install lightgbm==4.6.0
   ```

3. Run the tuner and capture metadata:

   ```bash
   PYTHONPATH=$PWD python scripts/tune_lgbm_ranker.py \
     --trials 60 \
     --metric top3 \
     --topk 1,3 \
     --out-model models/rankers/lgbm_phase0.txt \
     --out-metadata test_results/lgbm_tuning.json
   ```

4. Validate the trained ranker end-to-end:

   ```bash
   export ALLOFLOW_LITE_RANKER=lightgbm
   export ALLOFLOW_LITE_LGBM_PATH=models/rankers/lgbm_phase0.txt  # optional override
   PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu --local --skip-truth
   unset ALLOFLOW_LITE_RANKER ALLOFLOW_LITE_LGBM_PATH
   ```

Full loop (copy/paste friendly):

```bash
# 1. Refresh artefacts (if needed)
PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu --local --topk 1,3

# 2. Ensure LightGBM is installed
python -m pip install lightgbm==4.6.0

# 3. Tune LambdaRank on the nine vendor Phase-0 targets
PYTHONPATH=$PWD python scripts/tune_lgbm_ranker.py \
  --trials 60 \
  --metric top3 \
  --topk 1,3 \
  --out-model models/rankers/lgbm_phase0.txt \
  --out-metadata test_results/lgbm_tuning.json

# 4. Validate the tuned model
export ALLOFLOW_LITE_RANKER=lightgbm
export ALLOFLOW_LITE_LGBM_PATH=models/rankers/lgbm_phase0.txt
PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu --local --skip-truth
unset ALLOFLOW_LITE_RANKER ALLOFLOW_LITE_LGBM_PATH
```

After the run, record the top-k lift, best trial parameters, and command lines as a new dated bullet in `research_paper/progress.md`, then stash `test_results/lgbm_tuning.json` (or its highlights) with your Gate‑0 notes.

Key notes:

- **Training scope**: By default, the tuner uses whatever features are available in `test_results/features/`. Start with the **9 Phase-0 targets** (already generated) to validate the ranker works, then scale to the full 165-protein training set later.
- The tuner optimises top-k hit rate at the default Jaccard ≥0.4 threshold. Use
  `--jaccard` to explore alternate cutoffs or `--metric top1_jaccard` if you
  prefer maximising the mean best overlap of the top-ranked cluster.
- Trials are reproducible: set `--seed` (defaults to 2025) and adjust
  `--trials`/`--timeout` to balance exploration vs runtime. Resuming requires
  `--study-name`+`--storage`, mirroring the blend tuner flow.
- After a model is saved, enable it in the aggregation step with
  `ALLOFLOW_LITE_RANKER=lightgbm`. Override the default location with
  `ALLOFLOW_LITE_LGBM_PATH=/path/to/model.txt` when experimenting.
- Re-run `scripts/run_phase0_autoeval.py` (or `run_phase0_benchmark.py` for a
  single target) with the env var exported to validate top-k lifts before
  claiming Gate-0 progress.
- The metadata JSON captures per-target CV metrics and trial history; drop it
  into `research_paper/progress.md` when claiming a Gate-0 improvement.

### Scaling Strategy: 9 Targets → 165 Proteins

**Recommendation for Phase-0 (Gate-0 validation):**

Start with the **9 targets you already have** to validate the LightGBM ranker works:

```bash
PYTHONPATH=$PWD python scripts/tune_lgbm_ranker.py \
    --trials 75 --metric top3 --topk 1,3 \
    --out-model models/rankers/lgbm_phase0.txt
```

This will:
- Train on 8, test on 1 (9-fold leave-one-target-out CV)
- Lock hyperparameters that generalize across your current benchmark
- Close Gate-0 if top-3 beats baseline

**Later: Scale to 165 Proteins**

Once the Phase-0 ranker proves the concept, **then** run the full pipeline on all 165 train targets:

```bash
# Generate features for full training set (takes hours)
python scripts/run_phase0_autoeval.py \
    --targets $(cat data/deepallo_train_ids.txt | tr '\n' ' ') \
    --cpu --local

# Retrain ranker on expanded dataset
PYTHONPATH=$PWD python scripts/tune_lgbm_ranker.py \
    --trials 100 --metric top3 --topk 1,3 \
    --out-model models/rankers/lgbm_train165.txt \
    --out-metadata test_results/lgbm_tuning_train165.json
```

That will populate features for the full training set, and you can retrain with more data.

---

Deployment checklist:

1. Refresh artefacts: `PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu --local`.
2. Train & log: execute the tuning command above, review
   `test_results/lgbm_tuning.json`, and archive both the JSON and
   `models/rankers/lgbm_phase0.txt` under version control folders (no large
   artefacts in git).
3. Verify lift: re-run the validation command from the quickstart (Step 4) and
   inspect `test_results/phase0_eval.json` for the updated hit rates.
4. Record outcome: paste the key numbers + command lines into
   `research_paper/progress.md` (Gate-0 guardrail) and attach the metadata JSON
   to the weekly note or issue thread.

## 6. Manual Rerank Stub (for custom experiments)

Sometimes you just want to re-score clusters inline:

```python
import json
from pathlib import Path
from alloflow_lite.aggregate import _blend_score, _parse_blend_weights
from alloflow_lite.eval import evaluate

repo = Path.cwd()
weights = _parse_blend_weights("persistence=0.5,prob_mean=0.3,fpocket_score=0.2")

agg_path = repo / "test_results/POC_alloflow/3BCR_A/aggregate.json"
data = json.loads(agg_path.read_text())
for cluster in data["clusters"]:
    cluster["rank_score"] = _blend_score(cluster, weights)
data["clusters"].sort(key=lambda c: c["rank_score"], reverse=True)

tmp_path = repo / "tmp_3BCR_A.json"
tmp_path.write_text(json.dumps(data, indent=2))

report = evaluate(
    tmp_path,
    baseline_path=repo / "test_results/vendor_deepallo/3BCR_A_deepallo.json",
    truth_path=repo / "test_results/ground_truth/3BCR_A_truth.json",
    topk=(1, 3),
)
print(report["aggregate"]["top3_hit"], report["aggregate"]["best_jaccard"])
```

Use this as a building block for grid/random search or plotting.

## 7. Troubleshooting Tips

- **mmCIF downloads**: the benchmark script auto-converts to PDB using ProDy and injects SEQRES records. Install Biopython if the converter complains.
- **fpocket missing**: install via conda; verify with `fpocket -V`.
- **ProDy API changes**: ProDy 2.6.1 is the tested version. If you see `calcModes` import errors, double-check the conda environment is active and reinstall with `conda install prody=2.6.1`.
- **Hugging Face throttling**: set `HF_HUB_TIMEOUT` / `HF_HUB_READ_TIMEOUT` environment variables (seconds) or pre-download models via `huggingface-cli`.
- **Auto-eval speed**: leverage `--skip-benchmark` / `--skip-truth` during iteration, and rely on the Optuna tuner to avoid repeated heavy runs.

## 8. Roadmap to “Lite” status

The items below sit on top of the PoC/Base stack and are what keep Lite from collapsing back into a barebones script drop:

- **Persistent-homology descriptors**: add Vietoris–Rips persistence summaries for each cluster (store under `features/ph/`) and surface them in the parquet exports. Ship a toggle (`ALLOFLOW_LITE_FEATURES=ph`) so we can ablate easily.
- **Calibrated LambdaRank model**: keep `scripts/tune_lgbm_ranker.py` wired into the loop, store the best checkpoint at `models/rankers/lgbm_phase0.txt`, and flag `ALLOFLOW_LITE_RANKER=lightgbm` (with optional `ALLOFLOW_LITE_LGBM_PATH`) in experiment notes. Coupled temperature scaling belongs here.
- **Diagnostics bundle**: persist per-pocket conformer membership, ANM mode contributions, and score breakdown tables referenced by diagnostics workstream.
- **Documentation cross-links**: whenever the above land, update `research_paper/progress.md` and `docs/METHODS_LITE.md` so reviewers understand Lite ≠ PoC.

Use the checklist to gate commits: if a change removes or bypasses one of these Lite extras, call it out explicitly instead of letting the doc drift back to PoC scope.

### Staging custom AutoGluon checkpoints (cloud → Lite run)

When you train a new DeepAllo AutoGluon bundle on the cloud (for example via `scripts/run_deepallo_baseline.sh`), move it into the location the Lite pipeline scans so `--local` runs never try to redownload the vendor snapshot:

```bash
ssh <cloud-host>
cd /workspace/AlloFlow
rm -rf models/autogluon/danielqvu/deepallo-automl/*
mkdir -p models/autogluon/danielqvu/deepallo-automl
cp -r vendor/deepallo-main/AutogluonModels/ag-20250921_091540 \
      models/autogluon/danielqvu/deepallo-automl/

PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --cpu --topk 1,3
```

Replace `ag-20250921_091540` with the folder your training run produced. After this copy the Lite evaluation will load your 1.4.0 predictor without hitting Hugging Face.

## 9. Related References

- High-level context and roadmaps: `README.md`, `research_paper/progress.md`
- Lite methodology deep dive: `docs/METHODS_LITE.md`
- Vendor DeepAllo source tree: `vendor/deepallo-main/`
