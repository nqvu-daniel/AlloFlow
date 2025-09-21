# AlloFlow-Lite Phase-0 Playbook (ANM PoC)

This note captures the day-to-day workflow for the Lite (normal mode analysis) proof of concept. It expands on the high-level README so you have one place for environment setup, automation commands, and the blend-weight tuning loop.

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
   conda install prody=2.4.1 fpocket
   fpocket -V
   python -c "import prody; print(prody.__version__)"
   ```
5. Optional cache (skip repeated HF downloads):
   ```bash
   huggingface-cli download cosbi-ku/deepallo-mtl --repo-type model --local-dir models/deepallo
   huggingface-cli download cosbi-ku/deepallo-automl --repo-type model --local-dir models/autogluon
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

## 5. Manual Rerank Stub (for custom experiments)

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

## 6. Troubleshooting Tips

- **mmCIF downloads**: the benchmark script auto-converts to PDB using ProDy and injects SEQRES records. Install Biopython if the converter complains.
- **fpocket missing**: install via conda; verify with `fpocket -V`.
- **ProDy API changes**: Lite uses compatibility shims for ≥2.4.1, but if you see `calcModes` import errors, ensure the conda package is active inside the env.
- **Hugging Face throttling**: set `HF_HUB_TIMEOUT` / `HF_HUB_READ_TIMEOUT` environment variables (seconds) or pre-download models via `huggingface-cli`.
- **Auto-eval speed**: leverage `--skip-benchmark` / `--skip-truth` during iteration, and rely on the Optuna tuner to avoid repeated heavy runs.

## 7. Related References

- High-level context and roadmaps: `README.md`, `research_paper/progress.md`
- Lite methodology deep dive: `docs/METHODS_LITE.md`
- Vendor DeepAllo source tree: `vendor/deepallo-main/`
