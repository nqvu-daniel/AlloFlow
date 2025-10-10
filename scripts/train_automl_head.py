"""Train an AutoGluon TabularPredictor for AlloFlow-Lite clusters.

Builds a dataset from aggregate.json files (per target) by extracting
`fused_vec` for each cluster and labeling via ASD truth (Jaccard >= threshold).

Usage:
  PYTHONPATH=$PWD python scripts/train_automl_head.py \
    --poc-root test_results/POC_alloflow \
    --truth-root test_results/ground_truth \
    --out-dir models/autogluon/alloflow_phase0_pi16 \
    --jaccard 0.4 --metric roc_auc --time-limit 600

Notes:
  - Requires autogluon.tabular, pandas, numpy.
  - Fused vectors must be present in aggregate.json (PLM || geom).
  - Saves a TabularPredictor directory usable via ALLOFLOW_LITE_AUTOML_DIR.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Sequence, Set, Tuple


def _to_residue_set(residue_indices: Iterable[str]) -> Set[str]:
    return {str(r).strip() for r in residue_indices if str(r).strip()}


def _best_jaccard(pred: Set[str], truths: Sequence[Set[str]]) -> float:
    if not pred or not truths:
        return 0.0
    best = 0.0
    for truth in truths:
        if not truth:
            continue
        inter = len(pred & truth)
        if inter == 0:
            continue
        union = len(pred | truth)
        if union == 0:
            continue
        score = inter / union
        if score > best:
            best = score
    return best


def _load_truth_sets(truth_path: Path) -> List[Set[str]]:
    data = json.loads(truth_path.read_text())
    if isinstance(data, dict) and "sites" in data:
        return [_to_residue_set(site.get("residue_indices", [])) for site in data["sites"]]
    if isinstance(data, list):
        return [_to_residue_set(site) for site in data]
    raise ValueError("Truth file must contain either {'sites': [...]} or a list of residue sets.")


def main() -> int:
    p = argparse.ArgumentParser(description="Train AutoML head on AlloFlow clusters")
    p.add_argument("--poc-root", default="test_results/POC_alloflow", help="Root folder of aggregate outputs")
    p.add_argument("--truth-root", default="test_results/ground_truth", help="Root folder of truth JSONs")
    p.add_argument("--targets", nargs="*", help="Optional list of PDB_CHAIN names (e.g., 3BCR_A)")
    p.add_argument("--out-dir", required=True, help="Directory to save the trained TabularPredictor")
    p.add_argument("--jaccard", type=float, default=0.4, help="Hit threshold for labels (default 0.4)")
    p.add_argument("--metric", default="roc_auc", help="AutoGluon eval_metric (e.g., roc_auc, accuracy)")
    p.add_argument("--time-limit", type=int, default=600, help="Time limit seconds for AutoGluon fit")
    p.add_argument(
        "--num-bag-folds",
        type=int,
        default=5,
        help="Bagging folds for AutoGluon (>=1 enables k-fold bagging; set 0/1 to disable)",
    )
    p.add_argument(
        "--num-stack-levels",
        type=int,
        default=0,
        help="Stack ensemble depth (0 for none; increase cautiously on small datasets)",
    )
    p.add_argument(
        "--exclude-nn",
        action="store_true",
        help="Exclude neural network models (recommended when positives < 20)",
    )
    p.add_argument(
        "--num-gpus",
        type=int,
        default=0,
        help="Number of GPUs to expose to AutoGluon models (LightGBM/XGBoost/CatBoost)",
    )
    p.add_argument(
        "--preset",
        default=None,
        help="Optional AutoGluon presets string (e.g., 'best_quality', 'medium_quality_faster_train')",
    )
    args = p.parse_args()

    poc_root = Path(args.poc_root).resolve()
    truth_root = Path(args.truth_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.num_bag_folds < 0:
        raise SystemExit("--num-bag-folds must be >= 0")
    if args.num_stack_levels < 0:
        raise SystemExit("--num-stack-levels must be >= 0")
    if args.num_gpus < 0:
        raise SystemExit("--num-gpus must be >= 0")

    try:
        import numpy as np  # type: ignore
        import pandas as pd  # type: ignore
        from autogluon.tabular import TabularPredictor  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            "AutoGluon + pandas + numpy required. Install per requirements-lite-gpu.txt"
        ) from exc

    # Discover targets
    if args.targets:
        targets = [t.strip() for t in args.targets if t.strip()]
    else:
        targets = sorted([p.name for p in poc_root.iterdir() if p.is_dir()])

    rows: List[dict] = []
    for name in targets:
        agg_path = poc_root / name / "aggregate.json"
        truth_path = truth_root / f"{name}_truth.json"
        if not agg_path.exists() or not truth_path.exists():
            continue
        truths = _load_truth_sets(truth_path)
        data = json.loads(agg_path.read_text())
        clusters = data.get("clusters", [])
        for cl in clusters:
            fused = cl.get("fused_vec")
            residues = _to_residue_set(cl.get("residue_union", []))
            if not fused:
                continue
            y = 1 if _best_jaccard(residues, truths) >= args.jaccard else 0
            row = {str(i + 1): float(v) for i, v in enumerate(fused)}
            row["label"] = y
            row["target"] = name
            rows.append(row)

    if not rows:
        raise SystemExit("No training rows found. Ensure aggregate.json and truth exist for targets.")

    df = pd.DataFrame(rows)
    feature_cols = [c for c in df.columns if c.isdigit()]
    label_col = "label"

    print(f"[train] Rows: {len(df)}, Features: {len(feature_cols)}, Label positives: {int(df[label_col].sum())}")

    train_df = df[[*feature_cols, label_col]]

    fit_kwargs = {
        "train_data": train_df,
        "time_limit": args.time_limit,
    }

    if args.preset:
        fit_kwargs["presets"] = args.preset

    if args.num_bag_folds and args.num_bag_folds > 1:
        fit_kwargs["num_bag_folds"] = args.num_bag_folds

    if args.num_stack_levels and args.num_stack_levels > 0:
        fit_kwargs["num_stack_levels"] = args.num_stack_levels

    ag_args_fit = {}
    if args.num_gpus and args.num_gpus > 0:
        ag_args_fit["num_gpus"] = args.num_gpus

    if ag_args_fit:
        fit_kwargs["ag_args_fit"] = ag_args_fit

    excluded_model_types: List[str] = []
    if args.exclude_nn:
        excluded_model_types.extend(["NN_Torch", "NNFastAI"])

    if excluded_model_types:
        fit_kwargs["excluded_model_types"] = excluded_model_types

    config_summary = {
        "num_rows": len(train_df),
        "num_features": len(feature_cols),
        "num_positive": int(train_df[label_col].sum()),
        "time_limit": args.time_limit,
        "num_bag_folds": fit_kwargs.get("num_bag_folds", 0),
        "num_stack_levels": fit_kwargs.get("num_stack_levels", 0),
        "num_gpus": ag_args_fit.get("num_gpus", 0) if ag_args_fit else 0,
        "preset": fit_kwargs.get("presets"),
        "excluded_models": excluded_model_types,
    }
    print(f"[train] Config: {config_summary}")

    predictor = TabularPredictor(label=label_col, eval_metric=args.metric, path=str(out_dir))
    predictor.fit(**fit_kwargs)
    print(f"[train] Saved predictor to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
