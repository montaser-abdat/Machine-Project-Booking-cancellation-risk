# Corrective actions

| Finding | Correction | Files | Rerun | Status |
|---|---|---|---|---|
| F1 | `prospective_split()` is the primary validation cohort. Other cohorts are reported separately | `src/splitting.py`, `src/select_model.py` | Selection, thresholds, score groups, all experiments | Done, tested |
| F2 | `customer_type` moved to the excluded columns and removed from the app | `src/config.py`, `app_pages/booking_assessment.py` | Everything | Done, tested |
| F3 | Folds score only bookings created after each cutoff. Settings ranked by average precision | `src/splitting.py`, `src/tuning.py` | Full search, 115 configurations | Done, tested |
| Search ranges | Wider ranges for every model | `src/model_specs.py` | Full search | Done |
| Selection | Ties within 1 % decided by cross-validated ranking | `src/select_model.py` | Selection | Done, tested, disclosed in D13 |
| F9 | Threshold transfer and resampling reported | `experiments/exp4_threshold.py`, `experiments/audit_diagnostics.py` | Experiment 4 | Done |
| Error analysis | Studied on the riskiest tenth, because almost nothing is flagged | `experiments/interpretation.py` | Interpretation | Done |
| Final test design | Primary cohort: created after 31 December 2016 (D14) | `src/final_evaluation.py` | Not run | Waiting for approval |
| App start | The folder `pages/` made Streamlit open pages without `app.py` on a first direct link. Renamed to `app_pages/` | `app.py`, `app_pages/` | App tests, browser check | Done, tested |
| App | Warning beyond 177 days of lead time. "Uncertain" when no validation group matches | `src/prediction.py`, `src/freeze.py` | App tests | Done, tested |

The original results are preserved in `reports/audit/original_results/`, and all earlier rows remain in `reports/experiment_log.csv`.

## Considered and not done
- **Block weighting** improves ranking slightly (0.697 to 0.705) but is not supported by our NumPy KNN, so the comparison would no longer be equal.
- **Agent code**: no consistent gain.
- **Different primary costs**: would make the model look useful. Only reported as sensitivity.
- **Another dataset**: excluded by the student.
