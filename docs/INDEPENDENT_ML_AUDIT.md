# Independent ML audit

Date: 2026-12-22. Requested by the student before the final evaluation. **No 2017 row was evaluated, and no final-test file exists.**

"Independent" means a second code path: `experiments/audit_independent.py` imports nothing from `src/` and recomputes everything from the raw CSV with pandas and
scikit-learn. The same AI assistant wrote both, so it is not a review by a different person.

## 1. Were the reported numbers reproduced?
| Reported | Recomputed | Verdict |
|---|---|---|
| SVM cost 8,541 against 10,884 for never flagging (21.5 % saving) | 8,541 and 10,884 | Arithmetic correct, **meaning wrong** (section 2) |
| 2,571 flagged rows | 2,571 | Correct |
| 199 distinct reservations | 199 when identical raw rows are merged, 175 when identical *feature patterns* are merged | Correct, two definitions |
| 264.6 against 264.8 on later-created bookings | 264.6 and 264.8 | Correct |
| Threshold 1.917 | Confirmed as the global minimum among 19,533 candidate thresholds, including never and always | Correct optimisation on the wrong cohort |

Every metric of every tuned model matches scikit-learn with a largest difference of 0.0 (`original_metric_recheck.csv`). Class 1 is cancellation, scores are higher for cancelled bookings, and ROC-AUC and
average precision use continuous scores. The SVM margin was never treated as a probability.

## 2. Why the saving disappears
`original_cohorts.csv` splits the original validation set by what a hotel could still influence on 30 June 2016, the first day the model could exist:

| Validation bookings | Rows | Cancelled | Correct flags | Unnecessary flags | Saving |
|---|---|---|---|---|---|
| Already cancelled before the model existed | 5,019 | 100 % | 2,221 | 0 | 44.3 % |
| Still open at the cutoff | 9,993 | 20.3 % | 271 | 76 | 5.9 % |
| Created after the cutoff | 14,470 | 26.5 % | 3 | 0 | 0.1 % |
| All (original headline) | 29,482 | 36.9 % | 2,495 | 76 | 21.5 % |

89 % of the correct flags were for bookings that were already cancelled. 743 of them belong to a cancellation event that is also in training. In the largest one, a single agent cancelled 418 training rows
and 697 of the flagged validation rows on the same day.

This is not leakage of a column. It is an evaluation cohort that contains decisions nobody could have made. It holds at every cutoff tested (`cutoff_horizons.csv`): 6.1-9.3 % saving on all later arrivals,
0.3-2.2 % on later-created bookings.

## 3. Data pipeline
| Stage | Rows | Cancellations |
|---|---|---|
| Raw development rows | 78,703 | 28,479 |
| Removed: zero guests | -113 | -14 |
| After cleaning | 78,590 | 28,465 |

No other operation removes rows. 756 meal values are recoded, 4 missing children and 5 undefined segments or channels are imputed. 535 zero-night, 160 child-only and 12 very large bookings are kept.
X, y and scores are aligned by row id (asserted). No sample weights are used.

## 4. Repeated rows
| Measure | Value |
|---|---|
| Exact raw repeats beyond the first | 22,993 |
| Identical features and target beyond the first (original 16 features) | 31,596 |
| Patterns with both outcomes | 1,447 (9,424 rows) |
| Validation rows whose pattern occurs in training | 1,025 of 29,482 |
| Largest pattern | 180 rows |

Only 3.5 % of validation rows repeat a training pattern, so **memorising patterns is not the explanation**. On later-created bookings, the Random Forest reaches ROC-AUC 0.697 with all rows, 0.694 without repeats and 0.705 with
block weights (`duplicate_policies.csv`, diagnostic settings). Rows are kept: the effect is small and no booking identifier proves that they are errors. Block weighting is a sensible extension, but our NumPy KNN does not support weights.

## 5. Feature audit
The full table is in `DATA_DICTIONARY.md`. Three tests were added to the published definitions: (a) does the value differ *within one block* depending on who cancelled later (`outcome_dependence.csv`),
(b) does it depend on *when* the booking was cancelled (`value_by_cancellation_time.csv`), (c) does it help in the training year (`feature_ablation.csv`, `agent_folds.csv`).

| Feature | At the request? | Evidence | Decision |
|---|---|---|---|
| `customer_type` | Not reliably | In blocks of 10+ rooms, Transient-Party is 93 % for kept rows, 81 % for rows cancelled in the last week and 6 % for rows cancelled 121-240 days before arrival. Single bookings show no such pattern | **Removed** (was used) |
| `previous_cancellations` | No | Inside one block, rows with value 1 are cancelled 52 points more often than their block average | Stays out |
| `deposit_type` | No | Defined by payments up to arrival or cancellation. 40 points above the block average for Non Refund | Stays out |
| `country` | No | The paper says it is often learned at check-in. PRT is 23 points above the average of its own block | Stays out |
| `total_of_special_requests` | Partly | 48 % of kept bookings have a request, but only 3 % of those cancelled more than 240 days ahead. Requests accumulate | Stays out |
| `adr`, `days_in_waiting_list`, `previous_bookings_not_canceled` | No or unclear | Transactions, confirmation date, same derivation as above. No useful gain either | Stay out |
| `agent` | Yes | Legitimate, but no consistent gain on eight folds (mean average precision 0.389-0.407 for the code, 0.420 for the flag) | Yes/no flag stays |
| `company` | Yes | Presence flag only | Stays |
| `market_segment` | Yes | Describes how the booking arrived. Removing it lowers CV average precision from 0.437 to 0.402 | Stays |
| `meal` | Mostly | Full board is 39 points above the average of its block, but on only 105 rows. Removing `meal` does not change CV results | Stays, limitation noted |
| `adults` | Mostly | Small drift: rows cancelled early are more often exactly 2 adults | Stays, limitation noted |

## 6. Pipelines and models
- Imputers, encoder, scaler, selector and PCA are fitted inside a Pipeline on training rows only. Tests assert it, together with identical column order and no target column. **No error found.**
- 47 columns after encoding, minimum category size makes no difference (`encoding_frequency.csv`).
- All five classifiers and three dummy policies use the same rows. No convergence warning was raised. Search spaces were widened and results are in `reports/results/tuning_cv.csv`.
- KNN: 3,000 bookings compared with scikit-learn. 99.67 % agreement for K = 5, 99.83 % for K = 6, 100 % for K = 201. All 15 differences happen where several rows share the K-th distance.
- **Error found in the search design:** the old folds and the old ranking criterion had the same cohort problem as validation.

## 7. Before and after, same bookings
Primary cohort: 14,470 validation bookings created after 30 June 2016. Full table: `reports/audit/before_after_comparison.csv`.

| Version | Selected model | ROC-AUC | Average precision | Cost per 1,000 | Never flag |
|---|---|---|---|---|---|
| Original | SVM (RBF) | 0.597 | 0.349 | 264.6 | 264.8 |
| Corrected | Random Forest | 0.704 | 0.406 | 264.3 | 264.8 |

The ranking is clearly better. The cost is practically the same. The original Random Forest, which used `customer_type`, costs 262.2 on this cohort, slightly less than the corrected one. We do not use it, because the column is not reliably known at the request.
The original 21.5 % and the corrected 0.2 % are measured on **different populations** and must not be read as a loss of model quality.

## 8. Costs and threshold
A flag pays off only if more than 2 / (2 + 1) = 67 % of flagged bookings are cancelled. In the riskiest tenth of validation bookings 45 % were. The chosen threshold (0.657) flags 8 bookings. A threshold taken from the training year costs 3,844,
slightly **more** than never flagging (3,832).

Sensitivity only (the primary assumption is unchanged): with FP : FN of 1 : 1 the Random Forest saves 0.4 %, with 1 : 2 17.1 % and with 1 : 3 31.8 % against the best dummy policy.

## 9. Selection bias
Validation has now been looked at several times: the original comparison, the audit diagnostics and the corrected comparison. Feature decisions relied on data definitions and on folds inside the training year to limit this,
but validation results are still somewhat optimistic. The tie rule was also changed after development results had been seen (decision D13).
