# Research Integrity Charter

Status: Lite (NMA) in development; Full is a hypothesis (unpinned)

Current state: No Lite-specific benchmarks or calibrated models exist yet; the
principles below govern upcoming work once those pieces are implemented.

- **No fallbacks.** If planned analyses fail, report the failure. Do not swap metrics or datasets post hoc.
- **Transparent splits.** Group by protein; remote-homology (family-wise) holdout for final numbers.
- **Calibration mandatory.** Report ECE/Brier + reliability diagrams for any classifier.
- **Reproducibility.** Pin environments, seeds, and third-party versions. Release configs and, where allowed, checkpoints.
- **Licenses respected.** See `third_party/VENDORING_POLICY.md` for GPL vs MIT handling.
- **Negative results.** Publish with equal prominence.
