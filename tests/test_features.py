from alloflow_lite.aggregate import Pocket, cluster_pockets
from alloflow_lite.features import CLUSTER_FEATURE_NAMES, cluster_feature_dict, cluster_feature_vector


def test_cluster_feature_dict_includes_all_keys():
    pockets_by_conf = {
        "confA": [
            Pocket(
                "confA",
                1,
                0.75,
                ["10", "11"],
                centroid=(0.0, 0.0, 0.0),
                size_atoms=120,
                fpocket_features={"score": 1.2, "volume": 35.0},
            )
        ],
        "confB": [
            Pocket(
                "confB",
                2,
                0.55,
                ["10", "11"],
                centroid=(0.5, 0.4, 0.3),
                size_atoms=90,
                fpocket_features={"score": 0.8, "volume": 32.0},
            )
        ],
    }
    clusters = cluster_pockets(pockets_by_conf)
    assert clusters, "Expected at least one cluster"
    features = cluster_feature_dict(clusters[0])
    for name in CLUSTER_FEATURE_NAMES:
        assert name in features
    vector = cluster_feature_vector(clusters[0], CLUSTER_FEATURE_NAMES)
    assert len(vector) == len(CLUSTER_FEATURE_NAMES)
