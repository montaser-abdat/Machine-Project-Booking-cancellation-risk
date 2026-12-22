"""K-Nearest Neighbours written with NumPy only.

predict() follows the three steps from the course slides:
  1. compute the Euclidean distance from the query to every stored training row,
  2. keep the K smallest distances,
  3. let those K neighbours vote.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin   # get/set_params only, no KNN logic


class KNNScratch(ClassifierMixin, BaseEstimator):
    """weights='uniform' is a majority vote; weights='distance' votes with 1 / distance**2.

    Ties are deterministic: equal distances prefer the earlier training row, and an equal vote
    goes to class 0 (not cancelled), the same rule scikit-learn applies.
    """

    def __init__(self, k: int = 5, weights: str = "uniform", chunk_size: int = 256):
        self.k = k
        self.weights = weights
        self.chunk_size = chunk_size

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=int)
        if not 1 <= self.k <= len(X):
            raise ValueError(f"k must be between 1 and {len(X)}, got {self.k}")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.X_, self.y_ = X, y                         # KNN "training" is only storing the data
        self.squared_norms_ = (X ** 2).sum(axis=1)
        self.classes_ = np.array([0, 1])
        return self

    def _squared_distances(self, Q):
        # ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2, computed for a whole chunk with one matrix product
        d2 = (Q ** 2).sum(axis=1)[:, None] - 2 * Q @ self.X_.T + self.squared_norms_[None, :]
        return np.maximum(d2, 0, out=d2)

    def kneighbors(self, X, k: int | None = None):
        """Distances and training-row positions of the k nearest rows, nearest first."""
        k = k or self.k
        Q = np.asarray(X, dtype=np.float64)
        distances, indices = np.empty((len(Q), k)), np.empty((len(Q), k), dtype=np.int64)
        # Work in chunks so memory stays at chunk_size x n_train instead of n_query x n_train.
        for start in range(0, len(Q), self.chunk_size):
            d2 = self._squared_distances(Q[start:start + self.chunk_size])
            kth = np.partition(d2, k - 1, axis=1)[:, k - 1]
            for i, row in enumerate(d2):
                candidates = np.flatnonzero(row <= kth[i] + 1e-9)     # includes ties at the border
                rounded = np.round(row[candidates], 9)                 # hides floating-point noise
                nearest = candidates[np.argsort(rounded, kind="stable")[:k]]
                indices[start + i] = nearest
                distances[start + i] = np.sqrt(np.round(row[nearest], 9))
        return distances, indices

    def scores_from_neighbors(self, distances, indices):
        """Share of the vote for class 1, given neighbours that were already found."""
        labels = self.y_[indices]
        if self.weights == "uniform":
            return labels.mean(axis=1)
        exact = distances == 0
        with np.errstate(divide="ignore"):
            votes = 1 / distances ** 2
        has_exact = exact.any(axis=1)
        votes[has_exact] = exact[has_exact]             # an identical training row decides alone
        return (votes * labels).sum(axis=1) / votes.sum(axis=1)

    def predict_proba(self, X):
        p1 = self.scores_from_neighbors(*self.kneighbors(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
