"""The five required classifiers, their default settings and their search spaces."""
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED
from src.models.knn_scratch import KNNScratch

LR, DT, RF, KNN, SVM = "Logistic Regression", "Decision Tree", "Random Forest", "KNN (NumPy)", "SVM (RBF)"
MODEL_ORDER = [LR, DT, RF, KNN, SVM]
NEEDS_SCALING = {LR: True, DT: False, RF: False, KNN: True, SVM: True}
REFERENCE_THRESHOLD = {LR: 0.5, DT: 0.5, RF: 0.5, KNN: 0.5, SVM: 0.0}   # the SVM margin is not a 0-1 score

DEFAULTS = {LR: {}, DT: {}, RF: {}, KNN: {"k": 5}, SVM: {}}

GRIDS = {
    LR: {"C": [0.0001, 0.001, 0.01, 0.1, 1, 10], "l1_ratio": [0, 1]},
    DT: {"max_depth": [3, 4, 6, 8, 10, 14, None], "min_samples_leaf": [5, 20, 50, 200, 500]},
    RF: {"max_depth": [8, 14, 20, None], "min_samples_leaf": [1, 3, 10, 30], "max_features": ["sqrt", 0.2], "n_estimators": [200]},
    KNN: {"k": [5, 15, 31, 51, 101, 201, 401, 801], "weights": ["uniform", "distance"]},
    SVM: {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.003, 0.01, 0.03, 0.1], "kernel": ["rbf"]},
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
