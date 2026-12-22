# Implementation plan

| Stage | Work | Main files | Exit check |
|---|---|---|---|
| 0 | Read the brief and all slides, inspect environment, folders and GitHub | `docs/` | Requirements mapped |
| 1 | Dataset verification, leakage audit, cleaning rules, EDA | `src/data_loading.py`, `src/audit.py`, `src/eda.py`, notebook | Fingerprint matches, no 2017 row loaded |
| 2 | Temporal split, pipelines, metrics, baselines | `src/splitting.py`, `src/preprocessing.py`, `src/metrics.py` | Tests pass |
| 3 | Five classifiers and NumPy KNN | `src/model_specs.py`, `src/models/knn_scratch.py` | KNN agrees with scikit-learn |
| 4 | Tuning, five experiments, selection, error analysis | `src/tuning.py`, `src/select_model.py`, `experiments/` | Results saved for every experiment |
| 5 | Freeze, student confirmation, one final evaluation | `src/freeze.py`, `src/final_evaluation.py` | Lock file exists, no retuning |
| 6 | Streamlit application | `app.py`, `app_pages/`, `src/prediction.py` | Automated and visual tests |
| 7 | Report, README, defense guide, audit | `reports/`, `docs/` | Numbers match result files |

## Techniques taught in the course and where they are used
| Course deck | Used here |
|---|---|
| 01-02 Introduction, fundamentals | Supervised binary classification, feature types |
| 03 Data understanding and preprocessing | Cleaning, imputation, one-hot encoding, StandardScaler, IQR, feature selection |
| PCA | PCA inside the pipeline (Experiment 2) |
| 04 Modelling and evaluation | Logistic Regression, SVM, regularisation, holdout and cross-validation, grid search |
| 05 Classification and decision tree | Gini tree, confusion matrix, precision/recall, ROC/AUC, dummy classifier |
| 05.1 KNN | NumPy KNN. The slide example is an automated test |
| 06 Ensemble learning | Random Forest |

Not used because the course or the problem does not need them: boosting, neural networks, resampling.
