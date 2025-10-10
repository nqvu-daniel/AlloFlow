import os
os.environ.setdefault("ALLOFLOW_LITE_RANKER", "probability")

from alloflow_lite.aggregate import Pocket, cluster_pockets, rank_clusters


def test_cluster_and_rank_basic():
    pockets_by_conf = {
        "confA": [
            Pocket("confA", 1, 0.9, ["10", "11", "12"]),
            Pocket("confA", 2, 0.2, ["50", "51"])  # separate pocket
        ],
        "confB": [
            Pocket("confB", 1, 0.8, ["11", "12", "13"]),  # overlaps confA pocket 1
            Pocket("confB", 3, 0.1, ["70"])  # singleton
        ],
        "confC": [
            Pocket("confC", 2, 0.7, ["10", "11", "12", "13"]),  # overlaps same cluster
        ],
    }

    clusters = cluster_pockets(pockets_by_conf, jaccard_threshold=0.4)
    assert len(clusters) >= 2  # at least cluster for 10-13 and cluster for 50-51

    # find the big cluster (present in 3 conformers)
    big = max(clusters, key=lambda c: c["vote_count"])
    assert big["vote_count"] == 3
    assert big["persistence"] == 1.0

    ranked = rank_clusters(clusters)
    assert ranked[0]["vote_count"] >= ranked[-1]["vote_count"]


def test_centroid_threshold_blocks_merge():
    pockets_by_conf = {
        "confA": [
            Pocket("confA", 1, 0.9, ["10", "11"], centroid=(0.0, 0.0, 0.0))
        ],
        "confB": [
            Pocket("confB", 1, 0.8, ["10", "11"], centroid=(20.0, 0.0, 0.0))
        ],
    }

    clusters = cluster_pockets(pockets_by_conf, jaccard_threshold=0.4, center_distance_threshold=5.0)
    assert len(clusters) == 2
