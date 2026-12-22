"""Practice tool for the defense: change ONE thing, predict the effect, run, explain.

    python -m experiments.practice --model tree --depth 3
    python -m experiments.practice --model knn --k 1
    python -m experiments.practice --model knn --k 15 --no-scaling
    python -m experiments.practice --model logistic --C 0.0001
    python -m experiments.practice --model tree --depth 6 --drop lead_time
    python -m experiments.practice --model logistic --threshold 0.5

It learns from the training period and tests on validation bookings. It writes no files, does not change the
saved model and never reads 2017 data.
"""
import argparse
import time

import numpy as np

from experiments.common import load_xy
from src import config, preprocessing
from src.metrics import all_metrics, best_threshold
from src.model_specs import DT, KNN, LR, RF, SVM, NEEDS_SCALING, make_model
from src.preprocessing import build_pipeline, risk_scores
from src.tuning import SVM_TUNING_ROWS, sample_rows

MODELS = {"tree": DT, "knn": KNN, "logistic": LR, "forest": RF, "svm": SVM}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--k", type=int, default=51, help="KNN: number of neighbours")
    parser.add_argument("--depth", type=int, help="tree / forest: max_depth")
    parser.add_argument("--C", type=float, default=1.0, help="logistic / svm: C")
    parser.add_argument("--drop", nargs="*", default=[], choices=config.FEATURES, help="features to remove")
    parser.add_argument("--no-scaling", action="store_true")
    parser.add_argument("--threshold", type=float, help="fixed threshold instead of the cheapest one")
    parser.add_argument("--rows", type=int, default=3000, help="validation bookings used by KNN and SVM (speed)")
    options = parser.parse_args(argv)

    name = MODELS[options.model]
    params = {KNN: {"k": options.k}, DT: {"max_depth": options.depth}, RF: {"max_depth": options.depth},
              LR: {"C": options.C}, SVM: {"C": options.C}}[name]
    X, y, Xv, yv = load_xy()
    if name == SVM:
        rows = sample_rows(np.arange(len(X)), SVM_TUNING_ROWS)
        X, y = X.iloc[rows], y[rows]
    if name in (KNN, SVM):
        rows = sample_rows(np.arange(len(Xv)), options.rows)
        Xv, yv = Xv.iloc[rows], yv[rows]
    kept = [f for f in config.FEATURES if f not in options.drop]
    for group in ("NUMERIC_FEATURES", "BINARY_FEATURES", "CATEGORICAL_FEATURES"):     # only for this run
        setattr(preprocessing, group, [f for f in getattr(config, group) if f in kept])

    start = time.perf_counter()
    pipe = build_pipeline(make_model(name, **params), NEEDS_SCALING[name] and not options.no_scaling).fit(X[kept], y)
    check = sample_rows(np.arange(len(X)), 3000)
    train_scores, scores = risk_scores(pipe, X[kept].iloc[check]), risk_scores(pipe, Xv[kept])
    threshold = options.threshold if options.threshold is not None else best_threshold(yv, scores)["threshold"]
    m = all_metrics(yv, scores >= threshold, scores)
    train_auc = all_metrics(y[check], train_scores >= threshold, train_scores)["roc_auc"]
    print(f"{name} {params}, scaling: {'on' if NEEDS_SCALING[name] and not options.no_scaling else 'off'}, "
          f"{len(kept)} features, {len(yv):,} validation bookings, {time.perf_counter() - start:.0f} s")
    print(f"ROC-AUC   training {train_auc:.3f}   validation {m['roc_auc']:.3f}")
    print(f"Threshold {threshold:.3f}   precision {m['precision']:.3f}   recall {m['recall']:.3f}   F1 {m['f1']:.3f}")
    print(f"TP {m['tp']:,}  FP {m['fp']:,}  FN {m['fn']:,}  TN {m['tn']:,}")
    print(f"Cost = FN + 2 x FP = {m['total_cost']:,}   ({m['cost_per_1000']:.1f} per 1,000; never flagging costs {1000 * yv.mean():.1f})")


if __name__ == "__main__":
    main()
