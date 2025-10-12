# AlloFlow-Lite Phase-0 Playbook (ANM Track)

> **Phase-1 note (October 2025):** Phase-0 remains the foundation and automation workflow for the new “Topo & Generalisation” push. Use this playbook to reproduce baseline artefacts; Phase-1 experiments build on these scripts with enhanced topology, diagnostics, and calibration.

This note captures the day-to-day workflow for the Lite (normal mode analysis) line of work. It expands on the high-level README so you have one place for environment setup, automation commands, and the blend-weight tuning loop while documenting how the **PoC graduates into Lite** instead of remaining a barebones sandbox. Remember that the PoC is synonymous with **Phase‑0 skeleton work**—we keep it lightweight on purpose so we can bring the core loop up quickly before layering Lite-specific features.

## Tier Overview (why this doc exists)

| Tier | Ensemble engine | Feature stack | Status | Purpose |
| --- | --- | --- | --- | --- |
| **AlloFlow‑POC** | ANM (fixed seeds) | Vendor DeepAllo exports + heuristic blend | ✅ running | Fast sandbox for Phase‑0 experiments, manual tuning, no guarantees |
| **AlloFlow‑Base** | ANM (deterministic orchestration) | Same as PoC but with locked hyperparameters + eval logs | 🔄 stabilizing | Reference build that proved the top‑k lift vs. DeepAllo using today’s stack |
| **AlloFlow‑Lite (NMA)** | ANM + planned PRS tweaks | Base stack **plus** persistent-homology & diagnostics; DeepAllo AutoML head (retrained) | 🚧 this doc | Publishable Lite pipeline with reproducible scripts, diagnostics, documentation |
| **AlloFlow‑Full** | Flow/diffusion generator (P2DFlow/AlphaFlow, TBD) | Lite features + richer topology + advanced classifiers | 📝 roadmap | Future high-fidelity mode once flow ensembles are implemented |

The commands below keep the PoC/Base tooling alive **while capturing the extra instrumentation we need for Lite** (diagnostics, topology hooks, calibration). When you wire in persistent-homology summaries or swap in the LambdaRank model, document the change here so Lite doesn’t silently regress to PoC behavior.

## Lane Vocabulary (canonical)

- Names: Geometric Lane (geom) and Embedding Lane (plm).
- Vectors (canonical keys): `geom_vec` (fpocket mean 19‑D, optionally augmented with PH summary), `plm_vec` (ProtBERT mean), `fused_vec` (concatenation).
- Dimensions (canonical keys): `geom_dim`, `plm_dim`, `fused_dim` (reported under `meta.lane_dimensions`).
- Metadata: `meta.lanes.geom = {source: fpocket, reducer: mean|ph_v0}`, `meta.lanes.plm = {model: ProtBERT, pooling: mean}`.
- Back-compat: legacy keys remain available (`fpocket_vector`, `plm_feature_mean`, `tabular_features`, `feature_dimensions`). Prefer canonical keys in new code and analyses.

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
PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py
```

Use `--targets-file data/deepallo_train_ids_chains.txt --no-auto-chain` to reproduce the vendor multitask (MTL) train split exactly (each PDB paired with the ASD-derived chain). Swap in `data/deepallo_test_ids_chains.txt` for the held-out test set when evaluating.


Optional geometry reducer toggle:

```bash
export ALLOFLOW_LITE_GEOM_REDUCER=mode     # default in PoC runner
# or
export ALLOFLOW_LITE_GEOM_REDUCER=mean
# or (requires optional deps: ripser, persim)
export ALLOFLOW_LITE_GEOM_REDUCER=ph_ripser_pi
```

Reducers:
- mode (vote) [default]: per‑feature binned mode (midpoint of most populated bin), dim‑preserving (19‑D). Variants: `mode` (unweighted), `mode_w` (probability‑weighted)
- mean (deprecated): treated as `mode`
- ph_ripser_pi: persistent image over H0/H1 with ripser+persim (flat image; dimension = pixels_x*pixels_y*(maxdim+1), default 16×16×2 = 512). PH is appended after the 19‑D fpocket vector; base pooling remains `mode`.

PH options (ripser):
- Scaling: `ALLOFLOW_LITE_PH_SCALE=robust|zscore|none` (default: robust median/IQR per feature within the cluster)
- Weights: `ALLOFLOW_LITE_PH_WEIGHTS="volume=2,sasa_total=1.5"` (maps to fpocket feature names)
- Image: `ALLOFLOW_LITE_PH_PIXELS=16x16` (default), `ALLOFLOW_LITE_PH_SPREAD=0.08`
- Guards: `ALLOFLOW_LITE_PH_MIN_MEMBERS=3` (min members required to compute PH), `ALLOFLOW_LITE_PH_TOPK=0` (use top‑K members by probability; 0 = all)
- Mixing/normalization: `ALLOFLOW_LITE_PH_NORM=l2|l1|none` (default l2), `ALLOFLOW_LITE_PH_ALPHA=0.3` (scale PH before concatenation)
- Gating: `ALLOFLOW_LITE_PH_PERSIST_MIN=0.25` (skip PH when the cluster’s vote fraction is below the threshold) and `ALLOFLOW_LITE_PH_MIN_NORM=0.05` (drop near-zero PH signals). Lane metadata records `ph_enabled`, `ph_norm_value`, and summary statistics (`ph_stats`) for diagnostics.

Centroid gating:
- `ALLOFLOW_LITE_CENTER_DIST=6.0` to default‑gate merges by centroid distance (Å) unless `--center` is passed.

Mode:
- Always augment: `geom_vec = concat(fpocket_19, [optional PH])` (preserves fpocket properties). We don’t support replacement modes that discard fpocket chemistry/biology.

Note: Using `ph_ripser_pi` changes `geom_dim` and thus `fused_dim`; retrain the AutoML head accordingly.

- `--local` enforces offline HF downloads once caches are primed. Drop it when fetching weights for the first time.
- With no extra flags, the script runs the full DeepAllo test set (42 targets from `data/deepallo_test_ids.txt`). Supply `--targets PDB:CHAIN ...` or `--targets-file …` to override with specific targets or manifests.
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

- Default ensemble: 8 conformers sampled from the lowest four non-trivial ANM modes with ± displacements (the original structure is linked in as `conformer_base.pdb` when `--no-original` is omitted). Increase `--n` to explore additional modes; the cache keeps previously generated conformers.

Handy flags:
- `--cpu` forces CPU execution for DeepAllo.
- `--local` requires cached HF artefacts and refuses network fetches.
- `--center` adds centroid distance gating in Å.
- `--no-original` removes the base structure from the conformer ensemble.
- `--jobs N` parallelises per‑conformer fpocket runs. If omitted or set to 0,
  we auto‑pick based on CPU count and ensemble size (roughly half the CPUs,
  capped, and never exceeding the number of conformers). You can also set
  `ALLOFLOW_LITE_JOBS=N`. Start with 2–4 on laptops to avoid oversubscription.

## 4. AutoML Head Retraining (DeepAllo-aligned)

We inherit DeepAllo’s feature pipeline and classifier. The only upgrade is the
geometric lane: we aggregate fpocket descriptors across multiple conformers and
expose fused vectors (`fused_vec`) at the cluster level. Train a new AutoGluon
Tabular predictor on these fused vectors and use it for scoring.

Quickstart outline:

1. Generate artefacts and feature tables:
   ```bash
   PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --topk 1,3
   ```
   This writes per-target Parquet files under `test_results/features/` with the
   canonical lane vectors and labels.
2. Train an AutoML head (example sketch):
   - Load fused feature matrices and labels from Parquet
   - Fit `autogluon.tabular.TabularPredictor` for binary classification
   - Save the predictor directory under `models/autogluon/<your_run>`
3. Use the trained head in scoring:
   ```bash
   export ALLOFLOW_LITE_AUTOML_DIR=models/autogluon/<your_run>
   PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py --skip-truth
   unset ALLOFLOW_LITE_AUTOML_DIR
   ```

Deployment checklist:

1. Refresh artefacts: `PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py`.
2. Train & log: fit the AutoML head, store it under `models/autogluon/`, and record
   metrics/paths in `research_paper/progress.md`.
3. Verify lift: rerun the auto-eval with `ALLOFLOW_LITE_AUTOML_DIR` and inspect
   `test_results/phase0_eval.json`.
4. Record outcome: paste key numbers + command lines into
   `research_paper/progress.md` (Gate-0 guardrail).

### Scaling Strategy: Test Set (42) → Full Training Cohort (165+)

Start with the full DeepAllo test set (42 targets from `data/deepallo_test_ids.txt`) to train the AutoML head, then
scale to the full training cohort (165 targets from `data/deepallo_train_ids.txt`). Use the same artefact
generation command and point training at the expanded Parquet set.

---

Deployment checklist:

1. Refresh artefacts: `PYTHONPATH=$PWD python scripts/run_phase0_autoeval.py`.
2. Train & log: fit AutoML, archive the predictor directory path and metrics in
   `research_paper/progress.md` (do not commit large artefacts).
3. Verify lift: rerun validation and inspect `test_results/phase0_eval.json`.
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
