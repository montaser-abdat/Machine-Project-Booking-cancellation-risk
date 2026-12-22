"""Metrics are checked against numbers that can be worked out by hand."""
import numpy as np
import pytest

from src.metrics import (all_metrics, best_threshold, confusion_counts, decision_cost,
                         threshold_table)

Y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
PRED = np.array([1, 1, 0, 1, 0, 0, 0, 0])   # TP=2 FN=1 FP=1 TN=4


def test_confusion_counts_by_hand():
    assert confusion_counts(Y, PRED) == {"tp": 2, "tn": 4, "fp": 1, "fn": 1}


def test_false_positive_costs_twice_a_false_negative():
    assert decision_cost(fp=1, fn=0) == 2
    assert decision_cost(fp=0, fn=1) == 1
    assert decision_cost(fp=3, fn=4) == 10


def test_all_metrics_by_hand():
    m = all_metrics(Y, PRED, scores=np.array([.9, .8, .3, .7, .2, .1, .1, .1]))
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["roc_auc"] == pytest.approx(14 / 15)   # 14 of 15 pairs are ordered correctly
    assert m["total_cost"] == 3
    assert m["cost_per_booking"] == pytest.approx(3 / 8)
    assert m["cost_per_1000"] == pytest.approx(375)


def test_constant_scores_have_no_ranking_metric():
    m = all_metrics(Y, np.zeros(8, int), scores=None)
    assert m["roc_auc"] is None and m["average_precision"] is None
    assert m["precision"] == 0.0 and m["total_cost"] == 3


def test_best_threshold_minimises_cost_exhaustively():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200) * .5 + y * .3, 2)      # rounded: many tied scores
    chosen = best_threshold(y, s)
    brute = min(decision_cost(**{k: confusion_counts(y, (s >= t).astype(int))[k] for k in ("fp", "fn")})
                for t in np.append(np.unique(s), np.inf))
    assert chosen["total_cost"] == brute
    counts = confusion_counts(y, (s >= chosen["threshold"]).astype(int))
    assert decision_cost(counts["fp"], counts["fn"]) == brute


def test_never_flagging_wins_when_scores_are_misleading():
    y = np.array([0, 0, 0, 1])
    s = np.array([.9, .8, .7, .1])
    assert best_threshold(y, s) == {"threshold": float("inf"), "total_cost": 1}


def test_threshold_table_matches_confusion_counts():
    s = np.array([.9, .8, .3, .7, .2, .1, .1, .1])
    row = threshold_table(Y, s).query("threshold == 0.7").iloc[0]
    assert (row.tp, row.fp, row.fn, row.tn) == (2, 1, 1, 4)


def test_threshold_sits_between_scores_so_rounding_noise_cannot_flip_a_decision():
    y, s = np.array([1, 1, 0, 0]), np.array([.9, .7, .3, .1])
    chosen = best_threshold(y, s)["threshold"]
    assert chosen == pytest.approx(.5)
    assert ((s - 1e-9 >= chosen) == (s >= chosen)).all()
