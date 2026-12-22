"""The from-scratch KNN is checked by hand, against the course slide, and against scikit-learn."""
import inspect

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from src.models import knn_scratch
from src.models.knn_scratch import KNNScratch

# Worked example from the course deck "k-Nearest Neighbor", slides 14-18: classify x = 5.
SLIDE_X = np.array([[.5], [3.], [4.5], [4.6], [4.9], [5.2], [5.3], [5.5], [7.], [9.5]])
SLIDE_Y = np.array([0, 0, 1, 1, 1, 0, 0, 1, 0, 0])


@pytest.mark.parametrize("k, expected", [(1, 1), (3, 0), (5, 1)])
def test_majority_vote_matches_course_slide(k, expected):
    assert KNNScratch(k=k).fit(SLIDE_X, SLIDE_Y).predict([[5.0]])[0] == expected


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_distance_weighted_vote_matches_course_slide(k):
    assert KNNScratch(k=k, weights="distance").fit(SLIDE_X, SLIDE_Y).predict([[5.0]])[0] == 1


def test_hand_traced_two_dimensional_example():
    X = np.array([[1, 1], [2, 2], [4, 4], [5, 5], [9, 9]], float)
    y = np.array([0, 0, 1, 1, 1])
    model = KNNScratch(k=3).fit(X, y)
    dist, idx = model.kneighbors([[3, 2]])
    # distances: sqrt(5), 1, sqrt(5), sqrt(13), sqrt(85) -> neighbours 1, 0, 2 -> votes 0,0,1
    assert idx[0].tolist() == [1, 0, 2]
    assert dist[0] == pytest.approx([1, np.sqrt(5), np.sqrt(5)])
    assert model.predict([[3, 2]])[0] == 0
    assert model.predict_proba([[3, 2]])[0, 1] == pytest.approx(1 / 3)


def test_vote_tie_goes_to_not_cancelled():
    model = KNNScratch(k=2).fit([[0.], [2.]], [1, 0])
    assert model.predict([[1.0]])[0] == 0


def test_distance_tie_goes_to_earlier_training_row():
    model = KNNScratch(k=1).fit([[0.], [2.]], [1, 0])
    assert model.kneighbors([[1.0]])[1][0, 0] == 0


def test_matches_sklearn_on_random_data():
    rng = np.random.default_rng(42)
    X, Q = rng.normal(size=(600, 6)), rng.normal(size=(250, 6))
    y = (X[:, 0] + rng.normal(size=600) > 0).astype(int)
    for k in (1, 4, 5, 15):
        ours = KNNScratch(k=k, chunk_size=37).fit(X, y)
        ref = KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(X, y)
        assert np.array_equal(ours.predict(Q), ref.predict(Q))
        assert ours.predict_proba(Q) == pytest.approx(ref.predict_proba(Q))


def test_weighted_scores_match_sklearn():
    rng = np.random.default_rng(1)
    X, Q, y = rng.normal(size=(300, 4)), rng.normal(size=(80, 4)), rng.integers(0, 2, 300)
    ref = KNeighborsClassifier(7, weights=lambda d: 1 / d ** 2, algorithm="brute").fit(X, y)
    assert KNNScratch(k=7, weights="distance").fit(X, y).predict_proba(Q) == pytest.approx(ref.predict_proba(Q))


def test_exact_match_dominates_distance_weighting():
    model = KNNScratch(k=3, weights="distance").fit([[0.], [.1], [.2]], [1, 0, 0])
    assert model.predict([[0.0]])[0] == 1


def test_invalid_k_is_rejected():
    with pytest.raises(ValueError):
        KNNScratch(k=4).fit([[0.], [1.]], [0, 1])


def test_implementation_does_not_call_sklearn_neighbors():
    assert "sklearn.neighbors" not in inspect.getsource(knn_scratch)
