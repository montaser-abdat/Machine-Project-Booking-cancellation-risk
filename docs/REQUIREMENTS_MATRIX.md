# Requirements traceability matrix

Source: *Semester Project Brief, Data Mining & Machine Learning, An-Najah National University* (2 pages). Verification status: `docs/FINAL_AUDIT.md`.

| ID | Professor requirement | Implementation | Experiment or evidence | Report section |
|---|---|---|---|---|
| 1.1 | Decision-support system for a real binary problem | `app.py`, `app_pages/` | Application | 1, 8 |
| 1.2 | Define the decision, cost of errors and intended user | `src/config.py`, `src/metrics.py` | Cost = FN + 2 x FP | 1 |
| 1.3 | High accuracy alone is not acceptable | `src/select_model.py` | Selection by cost | 1, 6 |
| 2.1 | Documented real dataset, at least 2,000 records and 10 inputs | `DATA_DICTIONARY.md` | 78,590 development bookings, 15 inputs | 2 |
| 2.2 | Missing values, outliers, imbalance, leakage | `src/audit.py`, `src/eda.py`, `experiments/audit_independent.py` | `leakage_audit.csv`, `eda_*.csv`, `reports/audit/` | 2, 3 |
| 2.3 | Fixed holdout or justified time split | `src/splitting.py`, `data/split_manifest.json` | Date and hash checks | 4 |
| 2.4 | Fit preprocessing and selection on training folds only | `src/preprocessing.py`, `src/tuning.py` | `tests/test_preprocessing.py`, `tests/test_audit_regressions.py` | 4 |
| 2.5 | Test set untouched until the final evaluation | `src/final_evaluation.py` | `EVALUATION_LOCK.json` | 7 |
| 2.6 | At least five classifiers against a simple baseline | `src/model_specs.py`, `src/select_model.py` | `validation_comparison.csv` | 6 |
| 2.7 | KNN or Gini tree from scratch in NumPy, verified | `src/models/knn_scratch.py` | `knn_verification.csv`, `tests/test_knn_scratch.py` | 4 |
| 2.8 | Streamlit interface for unseen inputs, predictions, confidence | `app_pages/booking_assessment.py`, `src/prediction.py` | `tests/test_app.py` | 8 |
| 2.9 | Do not present uncalibrated scores as probabilities | `src/score_groups.py` | Historical-rate wording | 5, 8 |
| 3.1 | Raw versus scaled features | `experiments/exp1_scaling.py` | `exp1_scaling.csv` | 5 |
| 3.2 | All features versus subset or PCA | `experiments/exp2_features.py` | `exp2_features.csv` | 5 |
| 3.3 | Tuning with cross-validation, under- and overfitting | `src/tuning.py`, `experiments/exp3_tuning.py` | `exp3_curves.csv` | 5 |
| 3.4 | Precision, recall, F1, ROC-AUC, confusion matrices, threshold by cost | `experiments/exp4_threshold.py` | `exp4_thresholds.csv` | 5, 6 |
| 3.5 | Robustness to missing values, noise and distribution change | `experiments/exp5_robustness.py` | `exp5_*.csv` | 5 |
| 4.1 | Dataset link, dictionary, pipeline, code, dependencies, seeds | `README.md`, `requirements.txt` | `docs/REPRODUCIBILITY.md` | 2, 4 |
| 4.2 | Technical report, 6-10 pages | `scripts/build_report.py` | `reports/BookingGuard_Report.pdf` | all |
| 4.3 | Working application | `app.py` | Screenshots, tests | 8 |
| 4.4 | Experiment log including unsuccessful trials | `src/tracking.py` | `reports/experiment_log.csv` | - |
| 4.5 | Git history | Repository | `git log` | - |
| 4.6 | Individual contribution statement | `docs/INDIVIDUAL_CONTRIBUTION.md` | Student must confirm | Disclosure |
| 6.1 | Predict, modify, run and explain a change | `experiments/practice.py` | `docs/DEFENSE_GUIDE_AR.md` | - |
| 6.2 | Manual trace on a small sample | `tests/test_knn_scratch.py` | Guide, section 7 | - |
| 6.3 | Disclose AI-assisted work | `docs/AI_ASSISTANCE_LOG.md` | - | Disclosure |

## Ambiguities and how they were handled
| Point | Decision |
|---|---|
| "Fixed stratified holdout (or a justified time/group split)" | Time split, justified in D3 |
| Which value counts as "confidence" | Observed cancellation rate among validation bookings with similar scores |
| Training and test sets with repeated rows | Kept, with sensitivity checks (D4) |
| Course notebooks | The slides link to notebooks, but no notebook file was supplied. Only the slides were read |
| Previous project version | Not supplied. Only the risks described in the instructions were considered |
