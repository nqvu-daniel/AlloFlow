# AlloFlow Refresh Plan (Skeleton)

Purpose: Restart the project cleanly with a minimal, working pipeline built around DeepAllo. This is a temporary skeleton to establish the core flow: ensemble generation → DeepAllo inference (per conformer) → aggregate predictions. We will replace NMA and majority voting with better methods later.

Status: Skeleton only — deliberately simple; favors speed-to-first-results over sophistication. DeepAllo remains the core engine.

## Goals

- Provide a single, minimal end-to-end pipeline: generate conformers (ProDy ANM/NMA) → run DeepAllo per conformer → aggregate with majority voting.
- Treat DeepAllo as the core; we orchestrate around it without modifying its internal code.
- Keep components modular so we can later swap in flow-matched ensembles and improved fusion/calibration.

## Scope (Skeleton Only)

- Ensemble: ProDy ANM/NMA on the input PDB; CPU; N conformers (small N by default). Fallback: small coordinate perturbations if ProDy unavailable.
- DeepAllo: Use the original repo as-is for inference; no internal changes.
- Aggregation: Majority voting over residue-set keys; report votes and mean probability. Optional max probability for tie-breaks.
- Reproducibility: Minimal config, deterministic seeds where applicable, straightforward CLI.

## Repository Organization

- `vendor/deepallo-main/` — Full DeepAllo repository (submodule or vendored directory). Treated as upstream inference engine (AGPL implications).
- `orchestrator/` — Thin wrapper package that implements our skeleton logic:
  - `ensemble/nma.py` — ProDy-based conformer generation (plus perturbation fallback)
  - `runner/deepallo.py` — Invokes `vendor/deepallo-main/inference.py`, captures stdout, parses predictions
  - `aggregate/majority.py` — Majority voting and mean-prob aggregation
  - `io/pdb.py` — PDB helpers and per-run staging
  - `cli.py` — `alloflow` entrypoint (`ensemble-predict` command)
  - `config.py` — Minimal configuration (dataclass or Pydantic)
- `results/` — JSON outputs per run

License note: DeepAllo is AGPL. Inheriting the full repo implies AGPL applies to the combined distribution. Keep our layer thin and consider submodule usage to keep boundaries explicit.

## End-to-End Flow

1. Load PDB and chain.
2. Generate N conformers via ProDy ANM (fallback to perturbations if ProDy missing).
3. For each conformer:
   - Stage PDB into an isolated DeepAllo work dir to avoid pocket/output collisions.
   - Run `inference.py` and capture stdout.
   - Parse printed tuples `(probability, [residue_ids])` (top-k per conformer).
4. Aggregate across conformers:
   - Key pockets by canonical residue-set signature (sorted residue indices joined with commas).
   - `votes` = number of conformers where the set appears in top-k.
   - `mean_probability` across appearances; also track `max_probability` as a tie-breaker.
   - Rank by `votes` desc, then `mean_probability` desc.
5. Output JSON: aggregated results, per-conformer raw outputs, parameters, timestamp.

## Configuration

- CLI options: `--pdb-id`, `--chain`, `--n-conformers` (default 10), `--top-k` (default 3), `--max-workers` (default 2), `--vendor-dir`, `--work-dir`, `--keep-tmp`.
- Environment: honor `HUGGINGFACE_HUB_CACHE`, ensure `fpocket` path is available for DeepAllo; allow `CONDA_PREFIX` usage.

## CLI Design

- Command: `alloflow ensemble-predict <PDB_ID> -c A -n 10 --top-k 3 --out results/<PDB_ID>.json`
- Flags:
  - `--vendor` path to `vendor/deepallo-main`
  - `--prody-off` to force perturbation fallback
  - `--parallel/--no-parallel` to enable/disable concurrent DeepAllo runs

## Implementation Plan

### Phase 0: Baseline DeepAllo
- Add DeepAllo as submodule or vendor into `vendor/deepallo-main/`.
- Verify `inference.py` runs for a known PDB (e.g., 3BCR) and models cache locally.

### Phase 1: Orchestrator Scaffolding
- Create `orchestrator/` with CLI, config, logging, and error handling.
- Define interfaces for ensemble generation, DeepAllo runner, aggregator.

### Phase 2: Ensemble Generation (Skeleton)
- Implement ProDy ANM generator: load structure, build ANM, sample along top modes, write N conformers to PDB.
- Provide deterministic perturbation fallback when ProDy is not installed.

### Phase 3: DeepAllo Runner
- For each conformer, copy PDB into an isolated work dir under `vendor/deepallo-main/tmp/<pdb>/<conf_id>`.
- Invoke `inference.py` via subprocess; stream output; parse top-k lines.
- Return structured predictions: `[{probability: float, residues: [str,...]}]`.

### Phase 4: Aggregation
- Implement majority voting over residue-set keys and compute stats (votes, mean, max).
- Rank and emit aggregated list and raw conformer predictions to JSON.

### Phase 5: CLI and Smoke Tests
- Add `ensemble-predict` entrypoint; run on a small PDB.
- Unit tests for parser and aggregator; dry-run mode for the runner.

### Phase 6: Docs
- Quickstart guide: environment setup, demo run, interpreting output.
- Call out skeleton status and future replacement plan.

## Performance & Practicalities

- Concurrency: 2–4 DeepAllo processes (configurable via `--max-workers`); watch RAM and GPU if present.
- Pocket generation cost: DeepAllo will run `fpocket` per conformer; accept for skeleton; note caching opportunity for later.
- Model downloads: pre-warm HuggingFace cache for reliability and speed.
- Cleanup: remove temp work dirs unless `--keep-tmp` is set.

## Testing Strategy

- Unit tests:
  - Aggregator: vote/mean ordering, tie-breaks.
  - Parser: robust to whitespace/format, failure modes return helpful errors.
  - Residue-set canonicalization.
- Integration (offline): mock DeepAllo output to validate aggregation and CLI.
- Integration (online, optional): single-conformer run on a small PDB.
- Determinism: fix seeds for perturbation fallback; document non-deterministic components (ANM variability).

## Risks and Mitigations

- Licensing (AGPL): keep DeepAllo as submodule; maintain a thin orchestration layer; document license boundaries.
- Runtime: per-conformer runs are slow; default to small `n_conformers`, allow concurrency with care.
- Parsing fragility: guard with robust regex; on failure, save raw output for debugging.
- Environment: ensure `fpocket` is available in the DeepAllo environment; provide checks and guidance.

## Milestones

- M1: DeepAllo submodule integrated; single-run wrapper working.
- M2: ProDy-based conformer generation producing valid PDBs (with fallback).
- M3: Per-conformer loop + parser + JSON outputs.
- M4: Majority vote aggregation + CLI functional.
- M5: Smoke tests and quickstart docs.

## Future Replacements (Planned)

- Replace ProDy ANM with flow-matched ensembles (e.g., P2DFlow/AlphaFlow) and/or MD-informed models.
- Replace majority vote with learned fusion and calibration (e.g., stacking, temperature scaling, rank aggregation); add uncertainty quantification.
- Improve pocket correspondence across conformers (beyond residue-set equality) with structural alignment/matching.
- Build evaluation suite on ASD/ASBench/CASBench with Top‑k, AUPR, calibration (ECE/Brier), and cryptic recall metrics.

---

This plan is intentionally minimal to establish a working baseline centered on DeepAllo. It provides clear seam points for upgrading both ensemble generation and aggregation as the next phase.

