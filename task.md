**Plan Overview**
 - Status: Lite (NMA) mode now; Full/flow remains hypothesis
- Mode of work: Research-driven, MCP-backed literature tracking, incremental delivery
- Definition of done: Each phase has acceptance criteria and artifacts (code+docs)

**Phase 0 — Minimal Proof of Concept (Now)**
- [x] Create simple ProDy ANM ensemble generator (5-10 conformers, fixed seed)
- [x] Run DeepAllo on each conformer via subprocess (reuse existing vendor code)
- [x] Implement basic majority voting: pocket matching by residue set overlap
- [ ] Test on 2-3 known proteins (3BCR + others) with ground truth allosteric sites
- [ ] Compare ensemble aggregation vs single-structure baseline (simple success metrics)
- [ ] Document results: does ensemble aggregation improve top-k hit rate?
- Acceptance: Working end-to-end pipeline; clear improvement signal; decision to proceed
- Artifacts: `poc.py`, test results JSON, brief findings report

**Phase 0.5 — Project Setup**
- [ ] Establish status language across docs: "Lite in development; Full hypothetical"
- [ ] Add root status badge and ROADMAP anchor
- [ ] Pin a minimal glossary (Lite, Full, pocket, ensemble, conformer)
- [ ] Record constraints: no Full claims until model is pinned
- Acceptance: Status appears in README/docs; consistent wording; glossary present

**Phase 1 — Data & Splits**
- [ ] Select datasets and task framing (residue- or site-level positive labels)
- [ ] Enforce remote-homology splits (≤40% identity) and seed policy
- [ ] Create data manifest with versions, IDs, PDB dates, chains
- [ ] Add small gold-set for runtime validation
- Acceptance: Reproducible split script; manifest checked in; seed+ID policy documented

**Phase 2 — Lite Ensemble (ANM)**
- [ ] Implement ANM sampling (remove rigid/zero modes, amplitude scaling)
- [ ] Geometry sanity checks; optional sidechain relax
- [ ] Deterministic seed and caching strategy
- [ ] Configurable ensemble size per target
- Acceptance: Samples generated deterministically; geometry passes checks; cached

**Phase 3 — Pocketing & Clustering**
- [ ] Integrate fpocket; define pocket object schema
- [ ] Define clustering/matching criteria (center distance, lining-residue overlap)
- [ ] Handle split/merge across conformers; choose canonical representative
- [ ] Persist pocket clusters with provenance (source conformers)
- Acceptance: Stable clustering across runs; matching rules documented and tested

**Phase 4 — Feature Extraction**
- [ ] PLM embeddings (ProtBERT-BFD/ESM2) per residue; pooled to pocket
- [ ] fpocket descriptors; optional MDpocket-style occupancy score
- [ ] Optional topology features (persistent homology) for pocket geometry
- [ ] Feature store with schema and versioning
- Acceptance: Recomputed features match cached hashes; schema frozen

**Phase 5 — Model & Calibration**
- [ ] Baseline model (XGBoost/LightGBM) with typed features
- [ ] Class imbalance handling; hyperparameter sweep grid
- [ ] Post-hoc calibration (temperature scaling/Platt); save calibrator
- [ ] Model card (training data, metrics, caveats)
- Acceptance: Calibrated outputs with ECE/Brier reported; model card checked in

**Phase 6 — Evaluation Suite**
- [ ] Metrics: ROC-AUC, AUPR, Top-k, cryptic-recall@fixed-FP, ECE, Brier
- [ ] Stratified analysis (homology bins, pocket volume bins)
- [ ] Runtime and memory logging
- [ ] Bootstrap CIs; statistical tests preregistered in protocol
- Acceptance: Reproducible report artifact; CI-ready evaluation command

**Phase 7 — Pipeline & CLI**
- [ ] Config-driven pipeline with cached stages
- [ ] CLI: `prepare`, `sample`, `pocket`, `features`, `train`, `eval`, `run`
- [ ] Structured logs; resumable runs; artifact directory layout
- [ ] Minimal docs: quickstart + config reference
- Acceptance: One-command end-to-end run; artifacts reproducible by config+seed

**Phase 8 — Baseline Run & Report**
- [ ] Execute full pipeline on held-out set
- [ ] Publish metrics, ablations (w/ and w/o ANM, individual features)
- [ ] Record wall-clock and compute budget
- [ ] Update LIMITATIONS with observed failure modes
- Acceptance: Baseline beats static-pocket baseline; report archived

**Phase 9 — Flow-Mode Research (MCP)**
- [ ] MCP search: candidate flow/diffusion models (Boltzmann Generators, flow matching, SE(3)-diffusion)
- [ ] Criteria rubric (protein coverage, pocket dynamics, inference speed, license)
- [ ] Pin 1–2 public, citable checkpoints; reproducibility assessment
- [ ] Draft upgrade interface and milestone acceptance tests
- Acceptance: Ranked shortlist + decision doc; pinned models with citations

**Phase 10 — Documentation & Roadmap**
- [ ] Update METHODS_LITE, PROTOCOLS, LIMITATIONS, INTEGRITY_CHARTER
- [ ] METHODS_FULL marked hypothesis-only; no claims until pinned
- [ ] ROADMAP with staged Full integration and gates
- [ ] Add CHANGELOG and version bump
- Acceptance: Docs reflect truth-in-advertising; roadmap has next gates

**Function I/O (Lite Mode Core)**
- `ensemble.sample(structure: Structure, n: int, seed: int) -> list[Conformer]`
  - Inputs: `Structure{id, sequence, coords[n_atoms,3], residues, chains, meta}`
  - Outputs: list of `Conformer{coords[n_atoms,3], source:str, weight:float}`
- `pocketing.detect_pockets(structure: Structure) -> list[Pocket]`
  - Outputs: `Pocket{id, center[3], residues[list], score:float, meta}`
- `pocketing.cluster_pockets(pockets_by_conformer: dict[ConformerID,list[Pocket]], method:str, params:dict) -> list[PocketCluster]`
  - Outputs: `PocketCluster{id, members:list[PocketRef], center[3], score}`
- `features.plm_embeddings(sequence:str, model_id:str, device:str="auto") -> np.ndarray[L,D]`
  - Outputs: per-residue embeddings; `FeatureVector` created downstream
- `features.pool_to_pocket(embeddings: np.ndarray[L,D], pocket: Pocket, scheme:str) -> np.ndarray[D]`
  - Pools residue-level to pocket-level features
- `features.fpocket_stats(pocket: Pocket) -> dict[str,float]`
  - Returns fpocket numerical descriptors
- `features.topology_features(pocket_mesh: Mesh) -> dict[str,float]`
  - Optional persistent homology stats
- `model.train(X: np.ndarray[N,F], y: np.ndarray[N], params: dict) -> TrainedModel`
  - Returns model object with `predict_proba`
- `model.predict(model: TrainedModel, X: np.ndarray[N,F]) -> np.ndarray[N]`
  - Returns probabilities
- `calibration.fit(probs: np.ndarray[N], y: np.ndarray[N], method:str) -> Calibrator`
  - Returns callable: `Calibrator(probs) -> probs_calibrated`
- `evaluation.compute_metrics(y_true: np.ndarray[N], y_scores: np.ndarray[N], thresholds: dict) -> dict[str,float]`
  - Returns ROC-AUC, AUPR, Top‑k, ECE, Brier, etc.
- `pipeline.run(config_path: str) -> RunReport`
  - Executes configured stages; returns `RunReport{artifacts:list[path], summary:dict, logs:path}`

**Data Classes**
- `Structure`: `id:str, sequence:str, coords:float[:,3], residues:list, chains:list, meta:dict`
- `Conformer`: `structure_id:str, coords:float[:,3], source:str, weight:float, meta:dict`
- `Pocket`: `id:str, structure_id:str, center:float[3], residues:list[int], score:float, meta:dict`
- `PocketCluster`: `id:str, members:list[PocketRef], center:float[3], score:float, meta:dict`
- `FeatureVector`: `id:str, pocket_id:str, x:float[F], feature_schema:str, version:str`

**Config (YAML) Sketch**
- `data`: paths, split_seed, identity_threshold
- `ensemble`: type: `anm`, modes, amplitude, n_samples, seed
- `pocketing`: tool: `fpocket`, cluster: method+params
- `features`: `{plm: {model_id, device}, fpocket: {enabled}, topology: {enabled}}`
- `model`: algo, params, calibration: method
- `eval`: metrics, topk, bootstrap: n, seed
- `run`: cache_dir, artifacts_dir, num_workers, device

**MCP-Backed Research Tasks**
- Literature scan (Crossref/PubMed) for:
  - Flow matching for macromolecules; Boltzmann Generators for proteins; SE(3)-equivariant diffusion targeting pockets
- Tooling:
  - MCP connectors for Crossref/PubMed; vendor doc fetchers for ProDy/fpocket; structured JSON notes with DOI, tags, quick-take
- Outputs:
  - Ranked shortlist with eval grid (speed, memory, conditioning, license, checkpoint availability), citations pinned in `docs/REFERENCES.md`

**Acceptance Gates**
- Gate 0 (POC validation): Ensemble aggregation shows improvement over single-structure baseline; go/no-go decision documented
- Gate A (Lite functional): End-to-end run with cached stages, deterministic outputs, metrics logged
- Gate B (Lite baseline): Calibrated metrics + ablations + report
- Gate C (Flow candidate): Shortlist + pinned model + interface contract
- Gate D (Docs): Status and roadmap updated; integrity/limitations consistent

**Phase 0 Implementation Details (Proof of Concept)**

```python
# Minimal POC structure
poc/
├── ensemble_generator.py  # ProDy ANM wrapper
├── deepallo_runner.py     # Subprocess + output parsing
├── aggregator.py          # Majority voting logic
├── poc.py                 # Main orchestrator
└── test_proteins.json     # 3BCR + 2-3 others with known sites

# Core functions (simplified):
def generate_conformers(pdb_path: str, n_conformers: int = 10) -> List[str]:
    """ProDy ANM -> N conformer PDBs"""
    
def run_deepallo_on_conformer(conformer_pdb: str) -> List[Tuple[float, Set[int]]]:
    """Subprocess call -> parsed (probability, residue_set) tuples"""
    
def aggregate_by_majority_vote(conformer_results: List[List[Tuple]]) -> List[Dict]:
    """Simple majority vote + mean probability aggregation"""
    
def evaluate_vs_baseline(ensemble_preds, single_preds, ground_truth) -> Dict:
    """Basic top-k hit rate comparison"""
```

**Immediate Next Actions (1–2 days)**
- [ ] Implement Phase 0 POC: ProDy ANM + DeepAllo subprocess + majority voting
- [ ] Test on 3BCR with known allosteric site validation
- [ ] Measure: does ensemble improve top-3 hit rate vs single structure?
- [ ] Decision point: proceed to full architecture or pivot based on results
- [ ] Document findings and create Phase 1 go/no-go recommendation

**Post-POC Actions (if successful)**
- [ ] Lock status wording and root badge  
- [ ] Freeze dataset list and split script scaffold
- [ ] Scaffold `lite/` modules and data classes
- [ ] Draft config schema and CLI skeleton
