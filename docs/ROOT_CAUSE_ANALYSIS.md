# Root cause analysis

| # | Suspected problem | Verdict | Evidence | Code | Severity | Effect | Action | Verified by |
|---|---|---|---|---|---|---|---|---|
| F1 | Unrealistic evaluation cohort (temporal overlap) | **CONFIRMED** | 2,221 of 2,495 correct flags were cancelled before the model existed | `splitting.development_split`, `select_model.main` | Critical | Created the 21.5 % saving | Primary cohort = created after the cutoff | `test_primary_validation_has_no_booking_that_existed_before_the_model` |
| F2 | Leaking feature `customer_type` | **CONFIRMED** (strong indirect evidence) | 93 % / 81 % / 6 % Transient-Party by cancellation time | `config.FEATURES` | High | Lowered cost for blocks, partly through future knowledge | Removed | `test_customer_type_is_not_a_model_input` |
| F3 | Cross-validation with the same cohort problem | **CONFIRMED** | Folds scored older bookings | `splitting.time_folds` | High | Settings were tuned for already cancelled blocks | Prospective folds | `test_every_cv_fold_scores_only_bookings_created_after_its_cutoff` |
| F4 | Conservative cost policy | **CONFIRMED** | Needs 67 %, riskiest tenth reaches 45 % | `metrics.best_threshold` | Main cause today | Never flagging is almost optimal | Kept as assumed, sensitivity reported | `cost_ratio_sensitivity.csv` |
| F5 | Limited safe information | **CONFIRMED** | Best ROC-AUC 0.704. Five models and all settings end at similar cost | - | Main cause today | Limits any model | None possible with this data | `feature_ablation.csv` |
| F6 | Repeated booking patterns | **PARTIALLY CONFIRMED** | They multiplied F1. Little effect on later bookings | - | Medium | Inflated the row counts | Kept, reported once per block | `duplicate_policies.csv` |
| F7 | Distribution shift | **CONFIRMED** | 29 % of lead times and segments moved | - | Medium | Later bookings are shorter and more often online | Reported | `distribution_shift.csv` |
| F8 | Overfitting | **PARTIALLY CONFIRMED** | Deep trees and small K overfit. The selected forest has training 0.86 against validation 0.70 | `model_specs.GRIDS` | Medium | Not the cause of the zero saving | Tuned settings | `exp3_curves.csv` |
| F9 | Unstable threshold | **CONFIRMED** | 0.57 to 0.66 over resampled days, decided by few bookings | `metrics.best_threshold` | Medium | The 0.2 % saving is not reliable | Reported | `threshold_transfer.csv` |
| F10 | Incorrect preprocessing | **RULED OUT** | Independent recomputation and tests | `preprocessing.py` | - | None | None | `test_audit_regressions.py` |
| F11 | Wrong metrics, labels, orientation or costs | **RULED OUT** | 0.0 difference to scikit-learn | `metrics.py` | - | None | None | `original_metric_recheck.csv` |
| F12 | Wrong threshold search | **RULED OUT** | Exhaustive search finds the same minimum | `metrics.py` | - | None | None | `original_threshold_recheck.csv` |
| F13 | NumPy KNN incorrect | **RULED OUT** | All differences are distance ties | `knn_scratch.py` | - | None | None | `knn_verification.csv` |
| F14 | Useful features removed without reason | **RULED OUT** | The agent code gives no consistent gain. The others are not available at the request | `config.EXCLUDED_COLUMNS` | - | None | Reason documented | `agent_folds.csv` |
| F15 | Memorised patterns | **RULED OUT** | ROC-AUC 0.691 on 13,185 new patterns, 0.704 overall | - | - | None | None | `validation_cohorts.csv` |

## The ten questions
1. **Is the dataset suitable?** Yes. It is real, documented, large and has more than ten inputs. Its recording time (day before arrival) must be disclosed.
2. **Is the weak performance caused by the implementation?** No for the current result. The implementation's error made the original result look *better* than it was.
3. **Is it caused by limited safe information?** Yes, together with the cost policy. The columns that would help most are written or updated after the request.
4. **Do repeated patterns inflate validation?** They did, through blocks that were already cancelled. In the corrected cohort the effect is small.
5. **Is the temporal evaluation valid?** The original was not. The corrected one is prospective for validation, but it contains only lead times up to 177 days.
6. **Were useful features removed unnecessarily?** No evidence for it. The agent code was tested and not adopted.
7. **Is the SVM genuinely the best?** No. On bookings it could have influenced, it ranked worst of the five original models (ROC-AUC 0.597).
8. **Is the threshold valid and stable?** It is the correct minimum, but not stable. It rests on 8 flagged bookings.
9. **Does the corrected model meaningfully beat the dummy?** On cost, **no** (0.2 %). On ranking, yes: ROC-AUC 0.704 against 0.5, and the observed cancellation rate rises from 7 % to 45 % across score groups.
10. **What remains?** Two hotels, old data, values from the day before arrival, assumed costs, no validated behaviour beyond 177 days of lead time, repeated use of validation, and the historical exposure of 2017.
