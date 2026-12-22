"""Verify the NumPy KNN against scikit-learn on identical inputs, scaling, K and distance."""
import time

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from experiments.common import best_params, load_xy, save_table
from src import config
from src.model_specs import KNN
from src.models.knn_scratch import KNNScratch
from src.preprocessing import build_preprocessor
from src.tracking import log_run

SAMPLE = 3000


def main():
    X, y, Xv, _ = load_xy()
    query = np.sort(np.random.default_rng(config.SEED).choice(len(Xv), SAMPLE, replace=False))
    prep = build_preprocessor(scale=True).fit(X)
    A, Q = prep.transform(X), prep.transform(Xv.iloc[query])
    rows = []
    for k in sorted({5, 6, best_params()[KNN]["k"]}):
        start = time.perf_counter()
        ours = KNNScratch(k=k).fit(A, y)
        distances, _ = ours.kneighbors(Q, k + 1)
        ours_seconds = time.perf_counter() - start
        mine = ours.predict(Q)
        start = time.perf_counter()
        reference = KNeighborsClassifier(n_neighbors=k, algorithm="brute", metric="euclidean").fit(A, y)
        theirs = reference.predict(Q)
        their_seconds = time.perf_counter() - start
        ref_distances = reference.kneighbors(Q)[0]
        # If neighbours K and K+1 are equally far, "the K nearest" is not unique and libraries may differ.
        border_tie = np.isclose(distances[:, k - 1], distances[:, k], atol=1e-6)
        different = mine != theirs
        rows.append({"k": k, "training_rows": len(A), "queries": SAMPLE, "agreement": float((~different).mean()),
                     "disagreements": int(different.sum()),
                     "disagreements_with_border_tie": int((different & border_tie).sum()),
                     "queries_with_border_tie": int(border_tie.sum()),
                     "agreement_without_border_tie": float((~different[~border_tie]).mean()),
                     "max_distance_difference": float(np.abs(distances[:, :k] - ref_distances).max()),
                     "numpy_seconds": ours_seconds, "sklearn_seconds": their_seconds})
        log_run("KNN-verification", KNN, evaluated_on="validation sample", hyperparameters={"k": k},
                metrics=rows[-1], runtime=ours_seconds, preprocessing="impute + one-hot + scale",
                interpretation="Disagreements are possible only where several rows share the K-th distance.")
    print(save_table(rows, "knn_verification").T.to_string())


if __name__ == "__main__":
    main()
