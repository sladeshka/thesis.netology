"""Тесты канонического сплита."""

import pytest

from src.splits import (
    DEFAULT_RATIOS,
    SPLIT_NAMES,
    QuerySplit,
    build_query_split,
    restrict_ground_truth,
    split_pair_stats,
    validate_split,
)


@pytest.fixture()
def synthetic_universe():
    gt = {}
    for i in range(200):
        n = [1, 2, 5, 12][i % 4]
        gt[f"q{i:03d}"] = {f"c{(i + j) % 200:03d}" for j in range(1, n + 1)}
    return gt


def test_split_is_deterministic(synthetic_universe):
    a = build_query_split(sorted(synthetic_universe), synthetic_universe, seed=42)
    b = build_query_split(sorted(synthetic_universe), synthetic_universe, seed=42)
    assert a.fingerprint == b.fingerprint


def test_different_seed_different_split(synthetic_universe):
    a = build_query_split(sorted(synthetic_universe), synthetic_universe, seed=42)
    b = build_query_split(sorted(synthetic_universe), synthetic_universe, seed=7)
    assert a.fingerprint != b.fingerprint


def test_splits_are_disjoint(synthetic_universe):
    split = build_query_split(sorted(synthetic_universe), synthetic_universe, seed=42)

    for i, name_a in enumerate(SPLIT_NAMES):
        set_a = set(split.get(name_a))
        for name_b in SPLIT_NAMES[i + 1:]:
            assert not (set_a & set(split.get(name_b))), \
                f"Утечка между {name_a} и {name_b}"


def test_split_covers_universe(synthetic_universe):
    split = build_query_split(sorted(synthetic_universe), synthetic_universe, seed=42)
    union = set().union(*(set(split.get(n)) for n in SPLIT_NAMES))
    assert union == set(sorted(synthetic_universe))


def test_validate_split_raises_on_overlap():
    bad = QuerySplit(
        query_ids={
            "calibration": ["a", "b"],
            "selection": ["b", "c"],   # 'b' дважды
            "holdout": ["c"],
        },
        seed=42,
        ratios=DEFAULT_RATIOS,
        universe_size=3,
        version="test",
        fingerprint="x",
    )
    with pytest.raises(ValueError, match="Утечка"):
        validate_split(bad)


def test_split_sizes_reasonable(synthetic_universe):
    split = build_query_split(sorted(synthetic_universe), synthetic_universe, seed=42)
    total = sum(len(split.get(n)) for n in SPLIT_NAMES)
    assert total == 200
    assert len(split.holdout) == pytest.approx(40, abs=6)


def test_split_pair_stats_sums_up(synthetic_universe):
    split = build_query_split(sorted(synthetic_universe), synthetic_universe, seed=42)
    stats = split_pair_stats(synthetic_universe, split)

    total = sum(s["true_pairs"] for s in stats.values())
    assert total == sum(len(v) for v in synthetic_universe.values())


def test_restrict_ground_truth_no_leakage(synthetic_universe):
    split = build_query_split(sorted(synthetic_universe), synthetic_universe, seed=42)
    holdout = restrict_ground_truth(synthetic_universe, split.holdout)

    assert set(holdout.keys()) <= set(split.holdout)
    assert not (set(holdout.keys()) & set(split.calibration))
