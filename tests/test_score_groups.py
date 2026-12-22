"""Historical-rate groups: boundaries, repeated scores and honest 'unsupported' answers."""
import numpy as np
import pytest

from src.score_groups import build_score_groups, find_score_group


def test_ten_equal_groups_with_observed_rates():
    scores, y = np.arange(1000) / 1000, (np.arange(1000) >= 900).astype(int)
    groups = build_score_groups(y, scores)
    assert [g["bookings"] for g in groups] == [100] * 10
    assert groups[-1]["observed_rate"] == 1 and groups[0]["observed_rate"] == 0
    assert sum(g["cancellations"] for g in groups) == 100


def test_repeated_scores_are_never_split_between_groups():
    scores = np.repeat([.1, .2, .3], [500, 300, 200])
    groups = build_score_groups(np.zeros(1000, int), scores)
    assert len(groups) == 3
    assert [g["bookings"] for g in groups] == [500, 300, 200]


def test_lookup_returns_the_group_containing_the_score():
    groups = build_score_groups(np.zeros(1000, int), np.arange(1000) / 1000)
    assert find_score_group(groups, .55)["group"] == 6
    assert find_score_group(groups, .5995)["group"] in (6, 7)      # falls in the gap between two groups


def test_scores_outside_the_seen_range_are_unsupported():
    groups = build_score_groups(np.zeros(1000, int), .2 + np.arange(1000) / 2000)
    assert find_score_group(groups, .05) is None
    assert find_score_group(groups, .95) is None


def test_small_groups_are_marked_uncertain():
    groups = build_score_groups(np.zeros(40, int), np.arange(40) / 40)
    assert all(not g["enough_data"] for g in groups)
    assert find_score_group(groups, 0.0) == pytest.approx(groups[0])
