"""The five required classifiers, their default settings and their search spaces."""
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED
from src.models.knn_scratch import KNNScratch

LR, DT, RF, KNN, SVM = "Logistic Regression", "Decision Tree", "Random Forest", "KNN (NumPy)", "SVM (RBF)"
SIMPLICITY_ORDER = [LR, DT, RF, KNN, SVM]           # decision D7: used only to break ties
NEEDS_SCALING = {LR: True, DT: False, RF: False, KNN: True, SVM: True}
REFERENCE_THRESHOLD = {LR: 0.5, DT: 0.5, RF: 0.5, KNN: 0.5, SVM: 0.0}   # the SVM margin is not a 0-1 score

DEFAULTS = {LR: {}, DT: {}, RF: {}, KNN: {"k": 5}, SVM: {}}

GRIDS = {
    LR: {"C": [0.001, 0.01, 0.1, 1, 10], "l1_ratio": [0, 1], "class_weight": [None, "balanced"]},
    DT: {"max_depth": [2, 4, 6, 8, 10, 14, None], "min_samples_leaf": [20, 50, 200], "min_samples_split": [2, 500]},
    RF: {"max_depth": [6, 10, 14, None], "min_samples_leaf": [5, 20, 50], "max_features": ["sqrt", 0.3],
         "n_estimators": [100, 300]},
    KNN: {"k": [1, 5, 15, 31, 51, 101, 201], "weights": ["uniform", "distance"]},
    SVM: {"C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1], "kernel": ["rbf"]},
}


def make_model(name: str, **params):
    if name == LR:
        return LogisticRegression(solver="liblinear", max_iter=1000, random_state=SEED, **params)
    if name == DT:
        return DecisionTreeClassifier(random_state=SEED, **params)
    if name == RF:
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    if name == KNN:
        return KNNScratch(**params)
    if name == SVM:
        return SVC(cache_size=1000, random_state=SEED, **params)
    raise KeyError(name)


def dummy_policies() -> dict:
    """Baselines that ignore the booking completely."""
    return {
        "Dummy: never flag": DummyClassifier(strategy="most_frequent"),
        "Dummy: always flag": DummyClassifier(strategy="constant", constant=1),
        "Dummy: random at training rate": DummyClassifier(strategy="stratified", random_state=SEED),
    }
