"""Hyperparameter tuning for the LightGBM LambdaRank scorer.

This script expects Phase-0 feature exports produced by
``scripts/run_phase0_autoeval.py`` under ``test_results/features``. It performs
leave-one-target-out cross-validation over the aggregated pockets and optimises
LightGBM ranking hyperparameters with Optuna, targeting improved top-k hit
rates at a configurable Jaccard threshold.

Example usage:

    PYTHONPATH=$PWD python scripts/tune_lgbm_ranker.py \
        --trials 75 --metric top3 --topk 1,3 --out-model models/rankers/lgbm_phase0.txt

"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from alloflow_lite.features import CLUSTER_FEATURE_NAMES


@dataclass
class Dataset:
    frame: pd.DataFrame
    feature_columns: Sequence[str]

    @property
    def groups(self) -> pd.Series:
        return self.frame["target"]

    @property
    def features(self) -> pd.DataFrame:
        return self.frame.loc[:, self.feature_columns]

    @property
    def labels(self) -> pd.Series:
        return self.frame["best_jaccard"]


def _parse_targets(user_targets: Optional[Sequence[str]]) -> Optional[set[str]]:
    if not user_targets:
        return None
    normalised = {spec.replace(":", "_") for spec in user_targets}
    return normalised


def _load_dataset(features_dir: Path, selected: Optional[set[str]]) -> Dataset:
    files = sorted(features_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(
            f"No feature parquet files found under {features_dir}. Run scripts/run_phase0_autoeval.py first."
        )

    frames = [pd.read_parquet(path) for path in files]
    data = pd.concat(frames, ignore_index=True)
    data = data[data["source"].str.lower() == "aggregate"].copy()
    if selected is not None:
        data = data[data["target"].isin(selected)]
    if data.empty:
        raise SystemExit("No aggregate rows available for the requested targets.")

    data["target"] = data["target"].astype(str)
    data["best_jaccard"] = data["best_jaccard"].fillna(0.0).astype(float)

    for column in CLUSTER_FEATURE_NAMES:
        if column not in data.columns:
            data[column] = 0.0
    data.loc[:, CLUSTER_FEATURE_NAMES] = data.loc[:, CLUSTER_FEATURE_NAMES].fillna(0.0).astype(float)

    data.sort_values(["target", "rank"], inplace=True)
    data.reset_index(drop=True, inplace=True)
    return Dataset(frame=data, feature_columns=CLUSTER_FEATURE_NAMES)


def _group_counts(values: Iterable[str]) -> List[int]:
    counts: List[int] = []
    last_key: Optional[str] = None
    running = 0
    for key in values:
        if last_key is None:
            last_key = key
            running = 1
            continue
        if key == last_key:
            running += 1
            continue
        counts.append(running)
        last_key = key
        running = 1
    if running:
        counts.append(running)
    return counts


@dataclass
class TrialResult:
    summary: Dict[str, float]
    per_target: List[Dict[str, object]]
    num_rounds: int


class LGBMRankerTuner:
    def __init__(
        self,
        dataset: Dataset,
        *,
        topk: Sequence[int],
        jaccard_threshold: float,
        metric_key: str,
        seed: int,
    ) -> None:
        self.dataset = dataset
        self.topk = tuple(sorted(set(topk)))
        self.metric_key = metric_key
        self.jaccard_threshold = jaccard_threshold
        self.rng_seed = seed
        self.logo = LeaveOneGroupOut()
        self._label_column = "_lgbm_label_index"
        self.label_gain = self._prepare_label_encoding()

    def _prepare_label_encoding(self, *, max_unique: int = 512, initial_decimals: int = 3) -> List[float]:
        """Map continuous Jaccard scores to discrete relevance labels.

        LightGBM's LambdaRank needs integer labels. We quantise the
        ``best_jaccard`` scores, preserve their ordering via ``label_gain``, and
        reuse the mapping throughout tuning and final training.
        """

        values = self.dataset.frame["best_jaccard"].to_numpy(dtype=np.float32)
        if values.size == 0:
            raise SystemExit("Dataset contains no rows after preprocessing.")

        decimals = initial_decimals
        rounded = np.round(values, decimals=decimals)
        unique = np.unique(rounded)
        while unique.size > max_unique and decimals > 0:
            decimals -= 1
            rounded = np.round(values, decimals=decimals)
            unique = np.unique(rounded)

        mapping = {value: idx for idx, value in enumerate(unique)}
        encoded = np.array([mapping[val] for val in rounded], dtype=np.int32)
        self.dataset.frame[self._label_column] = encoded
        return [float(v) for v in unique.tolist()]

    def _candidate_params(self, trial: optuna.Trial) -> Tuple[Dict[str, object], int, int]:
        params: Dict[str, object] = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": list(self.topk),
            "verbosity": -1,
            "boosting": "gbdt",
            "force_row_wise": True,
            "seed": self.rng_seed,
            "feature_pre_filter": False,
            "label_gain": self.label_gain,
        }

        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
        params["num_leaves"] = trial.suggest_int("num_leaves", 16, 96)
        params["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf", 5, 60)
        params["feature_fraction"] = trial.suggest_float("feature_fraction", 0.5, 1.0)
        params["bagging_fraction"] = trial.suggest_float("bagging_fraction", 0.5, 1.0)
        params["bagging_freq"] = trial.suggest_int("bagging_freq", 1, 7)
        params["lambda_l1"] = trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True)
        params["lambda_l2"] = trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True)
        params["min_gain_to_split"] = trial.suggest_float("min_gain_to_split", 0.0, 0.6)
        params["max_bin"] = trial.suggest_int("max_bin", 64, 255)
        params["max_depth"] = trial.suggest_int("max_depth", 4, 12)

        num_rounds = trial.suggest_int("num_boost_round", 200, 1600)
        early_stopping = trial.suggest_int("early_stopping_rounds", 30, 150)
        return params, num_rounds, early_stopping

    def _evaluate_predictions(
        self,
        frame: pd.DataFrame,
        scores: np.ndarray,
    ) -> List[Dict[str, object]]:
        frame = frame.copy()
        frame["rank_score"] = scores
        per_target: List[Dict[str, object]] = []
        for target, group in frame.groupby("target"):
            ordered = group.sort_values("rank_score", ascending=False)
            record: Dict[str, object] = {
                "target": target,
                "top_hits": {},
                "top1_jaccard": float(ordered.iloc[0]["best_jaccard"]) if not ordered.empty else 0.0,
            }
            for k in self.topk:
                top_slice = ordered.head(k)
                hit = float((top_slice["best_jaccard"] >= self.jaccard_threshold).any())
                record["top_hits"][f"top{k}_hit"] = hit
            per_target.append(record)
        return per_target

    def _summarise(self, per_target: Sequence[Dict[str, object]]) -> Dict[str, float]:
        summary: Dict[str, float] = {}
        if not per_target:
            return {f"top{k}_hit": 0.0 for k in self.topk}
        n = float(len(per_target))
        for k in self.topk:
            key = f"top{k}_hit"
            summary[key] = sum(rec["top_hits"].get(key, 0.0) for rec in per_target) / n
        summary["top1_jaccard"] = sum(rec.get("top1_jaccard", 0.0) for rec in per_target) / n
        return summary

    def _cross_validate(
        self,
        params: Dict[str, object],
        num_rounds: int,
        early_stopping: int,
    ) -> TrialResult:
        import lightgbm as lgb  # type: ignore

        per_target_results: List[Dict[str, object]] = []
        feature_names = list(self.dataset.feature_columns)
        X = self.dataset.features.to_numpy(dtype=np.float32)
        y = self.dataset.labels.to_numpy(dtype=np.float32)
        groups = self.dataset.groups.to_numpy()

        for fold_idx, (train_idx, valid_idx) in enumerate(
            self.logo.split(X, y, groups),
            start=1,
        ):
            train_df = self.dataset.frame.iloc[train_idx].copy()
            valid_df = self.dataset.frame.iloc[valid_idx].copy()

            train_df.sort_values("target", inplace=True)
            valid_df.sort_values("target", inplace=True)

            train_dataset = lgb.Dataset(
                train_df[feature_names].to_numpy(dtype=np.float32),
                label=train_df[self._label_column].to_numpy(dtype=np.int32),
                group=_group_counts(train_df["target"].to_numpy()),
                feature_name=feature_names,
                free_raw_data=False,
            )
            valid_dataset = lgb.Dataset(
                valid_df[feature_names].to_numpy(dtype=np.float32),
                label=valid_df[self._label_column].to_numpy(dtype=np.int32),
                group=_group_counts(valid_df["target"].to_numpy()),
                feature_name=feature_names,
                free_raw_data=False,
            )

            booster = lgb.train(
                params,
                train_dataset,
                num_boost_round=num_rounds,
                valid_sets=[valid_dataset],
                valid_names=["valid"],
                callbacks=[
                    lgb.early_stopping(early_stopping, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )

            iteration = booster.best_iteration or num_rounds
            scores = booster.predict(
                valid_df[feature_names].to_numpy(dtype=np.float32),
                num_iteration=iteration,
            )
            fold_results = self._evaluate_predictions(valid_df, scores)
            for rec in fold_results:
                rec["fold"] = fold_idx
                rec["best_iteration"] = iteration
            per_target_results.extend(fold_results)

        summary = self._summarise(per_target_results)
        return TrialResult(summary=summary, per_target=per_target_results, num_rounds=num_rounds)

    def __call__(self, trial: optuna.Trial) -> float:
        params, rounds, early_stopping = self._candidate_params(trial)
        result = self._cross_validate(params, rounds, early_stopping)
        trial.set_user_attr("summary", result.summary)
        trial.set_user_attr("per_target", result.per_target)
        trial.set_user_attr("num_boost_round", result.num_rounds)
        return result.summary.get(self.metric_key, 0.0)

    def train_full_model(self, params: Dict[str, object], num_rounds: int, out_path: Path) -> Dict[str, float]:
        import lightgbm as lgb  # type: ignore

        feature_names = list(self.dataset.feature_columns)
        frame = self.dataset.frame.copy()
        frame.sort_values("target", inplace=True)

        train_dataset = lgb.Dataset(
            frame[feature_names].to_numpy(dtype=np.float32),
            label=frame[self._label_column].to_numpy(dtype=np.int32),
            group=_group_counts(frame["target"].to_numpy()),
            feature_name=feature_names,
            free_raw_data=False,
        )

        booster = lgb.train(
            params,
            train_dataset,
            num_boost_round=num_rounds,
            valid_sets=None,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(out_path))
        return {"best_iteration": num_rounds}


def _metric_key(metric: str) -> str:
    if metric.startswith("top"):
        return f"top{metric[3:]}_hit"
    if metric == "top1_jaccard":
        return metric
    raise ValueError(f"Unsupported metric '{metric}'")


def _parse_topk(raw: str) -> List[int]:
    values = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        values.append(int(token))
    if not values:
        raise ValueError("--topk must contain at least one value")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune LightGBM LambdaRank hyperparameters")
    parser.add_argument("--features-dir", default="test_results/features", help="Directory containing per-target parquet features")
    parser.add_argument("--targets", nargs="*", help="Optional subset of targets (PDB:CHAIN)")
    parser.add_argument(
        "--targets-file",
        help="Path to a manifest of PDB:CHAIN entries (one per line) to extend --targets",
    )
    parser.add_argument("--trials", type=int, default=40, help="Number of Optuna trials (default: 40)")
    parser.add_argument("--timeout", type=int, help="Optional time budget in seconds")
    parser.add_argument("--metric", default="top3", choices=["top1", "top3", "top1_jaccard"], help="Metric to optimise (default: top3)")
    parser.add_argument("--topk", default="1,3", help="Comma-separated list of k values for evaluation (default: 1,3)")
    parser.add_argument("--jaccard", type=float, default=0.4, help="Hit threshold for best_jaccard (default: 0.4)")
    parser.add_argument("--study-name", help="Optional Optuna study name (use with --storage)")
    parser.add_argument("--storage", help="Optuna storage URL for persistent studies")
    parser.add_argument("--out-model", default="models/rankers/lgbm_phase0.txt", help="Path to save the trained model")
    parser.add_argument("--out-metadata", help="Optional JSON path for tuning summary")
    parser.add_argument("--no-train-final", action="store_true", help="Skip final training (tuning only)")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    args = parser.parse_args()

    topk = _parse_topk(args.topk)
    metric_key = _metric_key(args.metric)
    if args.metric.startswith("top"):
        desired = int(args.metric[3:])
        if desired not in topk:
            topk.append(desired)

    manifest_targets: List[str] = []
    if args.targets_file:
        manifest_path = Path(args.targets_file)
        if not manifest_path.exists():
            raise SystemExit(f"Targets file '{manifest_path}' does not exist")
        manifest_targets = [
            line.strip()
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    combined_targets = list(args.targets or []) + manifest_targets

    selected = _parse_targets(combined_targets)
    dataset = _load_dataset(Path(args.features_dir), selected)

    tuner = LGBMRankerTuner(
        dataset,
        topk=topk,
        jaccard_threshold=args.jaccard,
        metric_key=metric_key,
        seed=args.seed,
    )

    study = optuna.create_study(
        direction="maximize",
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=bool(args.storage and args.study_name),
    )

    study.optimize(tuner, n_trials=args.trials, timeout=args.timeout)

    if not study.trials:
        raise SystemExit("Optuna did not run any trials; check input arguments.")

    best = study.best_trial
    best_summary: Dict[str, float] = best.user_attrs.get("summary", {})
    best_rounds = best.user_attrs.get("num_boost_round", best.params.get("num_boost_round", 200))

    final_params = {
        key: value
        for key, value in best.params.items()
        if key not in {"num_boost_round", "early_stopping_rounds"}
    }
    final_params.update(
        {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": list(sorted(set(topk))),
            "verbosity": -1,
            "boosting": "gbdt",
            "force_row_wise": True,
            "seed": args.seed,
            "feature_pre_filter": False,
            "label_gain": tuner.label_gain,
        }
    )

    model_path = Path(args.out_model)
    metadata_path = Path(args.out_metadata) if args.out_metadata else None

    train_meta: Dict[str, float] = {}
    if not args.no_train_final:
        train_meta = tuner.train_full_model(final_params, best_rounds, model_path)

    timestamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    summary_payload = {
        "timestamp": timestamp,
        "metric": args.metric,
        "topk": sorted(set(topk)),
        "jaccard_threshold": args.jaccard,
        "best_value": best.value,
        "best_params": best.params,
        "final_params": final_params,
        "best_summary": best_summary,
        "trials": [
            {
                "number": trial.number,
                "value": trial.value,
                "params": trial.params,
                "summary": trial.user_attrs.get("summary"),
            }
            for trial in study.trials
        ],
        "model_path": str(model_path.resolve()) if not args.no_train_final else None,
        "train_meta": train_meta,
    }

    text = json.dumps(summary_payload, indent=2)
    if metadata_path:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(text)
    else:
        print(text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
