"""Automation helpers for Phase-0 pipelines."""

from .targets import (
    DEFAULT_TARGETS,
    Target,
    adjust_targets_to_asd_chains,
    collect_truth_chains,
    expand_targets_to_all_asd_chains,
    fallback_candidates,
    modulator_chain,
    parse_targets,
)
from .truths import ensure_truth_files
from .reports import aggregate_reports, export_feature_tables
from .metrics import compute_confusion_metrics
from .phase0 import run_benchmark

__all__ = [
    "DEFAULT_TARGETS",
    "Target",
    "adjust_targets_to_asd_chains",
    "aggregate_reports",
    "compute_confusion_metrics",
    "ensure_truth_files",
    "expand_targets_to_all_asd_chains",
    "export_feature_tables",
    "fallback_candidates",
    "collect_truth_chains",
    "modulator_chain",
    "parse_targets",
    "run_benchmark",
]
