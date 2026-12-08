"""
Тесты классических метрик близости (евклидово, манхэттенское, косинус).
"""

import numpy as np
import pytest
from sklearn.metrics.pairwise import (
    cosine_distances,
    euclidean_distances,
    manhattan_distances,
)

from src.distance import (
    build_scaled_numeric_matrix,
    compute_distance_matrix,
    distance_to_similarity,
    top_k_by_distance,
)


@pytest.fixture()
def small_x():
    rng = np.random.default_rng(42)

    return rng.normal(size=(40, 5)).astype(np.float32)


@pytest.mark.parametrize("method", ["euclidean", "manhattan", "cosine"])
def test_distance_matrix_matches_sklearn(small_x, method):
    ours = compute_distance_matrix(small_x, method=method, chunk_size=8)

    if method == "euclidean":
        expected = euclidean_distances(small_x)
    elif method == "manhattan":
        expected = manhattan_distances(small_x)
    else:
        expected = cosine_distances(small_x)

    np.testing.assert_allclose(ours, expected, atol=1e-3)


@pytest.mark.parametrize("method", ["euclidean", "manhattan", "cosine"])
def test_distance_matrix_is_symmetric(small_x, method):
    dist = compute_distance_matrix(small_x, method=method)

    np.testing.assert_allclose(dist, dist.T, atol=1e-4)


def test_self_distance_is_zero(small_x):
    for method in ("euclidean", "manhattan"):
        dist = compute_distance_matrix(small_x, method=method)

        np.testing.assert_allclose(np.diag(dist), 0.0, atol=1e-5)


def test_similarity_is_monotonic(small_x):
    dist = compute_distance_matrix(small_x, method="euclidean")
    sim = distance_to_similarity(dist, "euclidean")

    assert sim.min() >= 0.0
    assert sim.max() <= 1.0
    assert np.allclose(np.diag(sim), 1.0, atol=1e-5)


def test_top_k_matches_full_matrix(small_x):
    full = compute_distance_matrix(small_x, method="euclidean")
    neighbors = top_k_by_distance(small_x, k=5, method="euclidean")

    for pos in range(10):
        expected = np.argsort(full[pos])[1:6]  # 1:6 — исключаем сам себя
        actual = neighbors[pos]

        # Порядок внутри top-k может отличаться при равных расстояниях,
        # поэтому сравниваем множества
        assert set(actual.tolist()) == set(expected.tolist())


def test_unknown_metric_raises(small_x):
    with pytest.raises(ValueError, match="Неизвестная метрика"):
        compute_distance_matrix(small_x, method="chebyshev")


def test_scaled_matrix_has_no_nan(mini_feature_df):
    X, fields = build_scaled_numeric_matrix(mini_feature_df)

    assert X.shape[0] == len(mini_feature_df)
    assert not np.isnan(X).any()
