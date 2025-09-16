import json
from pathlib import Path

from alloflow_lite.eval import evaluate


def test_evaluate_reports_hits(tmp_path: Path) -> None:
    agg_path = tmp_path / "aggregate.json"
    baseline_path = tmp_path / "baseline.json"
    truth_path = tmp_path / "truth.json"

    agg_obj = {
        "clusters": [
            {
                "residue_union": ["10", "11"],
                "persistence": 1.0,
            },
            {
                "residue_union": ["50"],
                "persistence": 0.5,
            },
        ]
    }
    baseline_obj = {
        "pockets": [
            {"residue_indices": ["50"]},
            {"residue_indices": ["10", "11"]},
        ]
    }
    truth_obj = {"sites": [{"residue_indices": ["10", "11"]}]}

    agg_path.write_text(json.dumps(agg_obj))
    baseline_path.write_text(json.dumps(baseline_obj))
    truth_path.write_text(json.dumps(truth_obj))

    report = evaluate(agg_path, baseline_path=baseline_path, truth_path=truth_path, topk=(1, 3), jaccard_threshold=0.4)

    assert report["aggregate"]["top1_hit"] == 1.0
    assert report["baseline"]["top1_hit"] == 0.0
    assert report["aggregate"]["best_jaccard"] >= 1.0
