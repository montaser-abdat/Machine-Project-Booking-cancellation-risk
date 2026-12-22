# Methodology decisions

Written on 2026-12-22, **before** hyperparameter tuning and model comparison. Later additions are dated.

## D1. Prediction time
The data paper (Antonio, de Almeida & Nunes, 2019) states that each row holds the booking as it was on
**the day before arrival** (from the change log), not at booking creation. Therefore:

- We do **not** claim that the dataset is a booking-time snapshot.
- BookingGuard is meant to be used **once the booking request has been recorded**. It uses only attributes that
  are part of the request itself (dates, guests, room, channel, customer type).
- Remaining limitation: if a guest later changed one of these attributes, the dataset holds the changed value.

## D2. Features
16 approved inputs (`src/config.py`). Every raw column has a documented decision in `DATA_DICTIONARY.md`.
Beyond the five mandatory exclusions we also exclude `deposit_type`, `adr`, `days_in_waiting_list`,
`total_of_special_requests`, `country`, `previous_cancellations` and `previous_bookings_not_canceled`.

Evidence found in development data for two exclusions that are easy to miss:

- `previous_cancellations`: most rows with the value 1 belong to guests marked as *not repeated*, which is
  contradictory, and nearly all were cancelled. Whole groups share the value 1 and the same outcome.
  The column therefore appears to count cancellations of the *same* group block.
- `country`: the paper says hotels often learn nationality only at check-in. Portuguese bookings show a far
  higher cancellation rate than any other large country, as expected if unknown guests default to Portugal.
  This default is our interpretation, the paper does not state it.

Numbers: `reports/results/leakage_audit.csv`.

## D3. Temporal split
Train: arrivals Jul 2015 - Jun 2016. Validation: Jul - Dec 2016. Test: Jan - Aug 2017.
The brief allows a "justified time/group split": hotels predict future bookings from past ones, and group blocks
with identical rows would leak across a random split.

- **Labels.** In training, every cancellation is dated on or before the arrival date, so all training
  outcomes were known by 30 June 2016. This is asserted with isolated metadata (`src/audit.py`).
- **Not a full booking-time simulation.** Many validation bookings were *created* before 30 June 2016. A live
  system could not have scored those at creation with this model. We therefore also report the
  **prospective subset** (bookings created after the cutoff).
- **Season.** Validation covers July - December only and the test covers January - August.

## D4. Duplicates: keep all rows
The dataset has no booking identifier and the paper says each row is one booking. Identical rows are concentrated in group and
tour-operator bookings, where many identical rooms are booked together. We keep them, and report a sensitivity
check with duplicates removed. Consequences: metrics give large groups more weight, and rows are not independent,
so confidence intervals resample whole **arrival days**, not rows.

## D5. Cleaning (fixed rules, same for all splits)
| Rule | Reason |
|---|---|
| Drop bookings with zero guests in total | Impossible as a reservation request |
| `agent`/`company` = NULL becomes "no agent"/"no company" | Structural, documented by the authors |
| `meal` = Undefined becomes SC | The paper defines both as "no meal package" |
| `market_segment`/`distribution_channel` = Undefined becomes missing | Genuine unknown, imputed in the pipeline |
| Missing `children` stays missing | Median imputation learned on training folds |
| Long stays, large lead times and large groups are kept | Rare but possible |

## D6. Cross-validation
Three expanding-window folds inside the training year (validate on Jan-Feb, Mar-Apr, May-Jun 2016).
Hyperparameters are ranked by the **mean minimum achievable cost per 1,000 bookings** over the folds. ROC-AUC is
reported next to it. RBF-SVM tuning uses a random sample of at most 10,000 rows from each training fold, because kernel SVM
cost grows faster than quadratically. The finalist is fitted on all training rows.

## D7. Model selection (declared before the tuned comparison)
1. Each tuned model is fitted on the training period only.
2. Its threshold minimises cost on validation. A cost tie goes to the higher threshold (fewer guests flagged).
3. The lowest validation cost wins. Models within **1 %** of the lowest cost count as tied, and the simplest wins:
   Logistic Regression, then Decision Tree, Random Forest, KNN, SVM.
4. If "never flag" is cheapest, that is reported as the result.

Disclosure: a quick feasibility probe with default settings on the same development data was run before writing
this rule (log entry EXP-000). It showed that several models have similar costs.

## D8. No refit after selection
The selected model stays fitted on the training period. Refitting on validation would invalidate the chosen
threshold and the historical-rate groups.

## D9. Threshold and score
Reference threshold: 0.5 for scores between 0 and 1, and 0 for the SVM margin. For a perfectly calibrated
probability, these costs imply flagging only above 2 / (2 + 1) = 0.667. Scores are not calibrated, so
the threshold is chosen empirically. The app shows the **observed cancellation rate of validation bookings with
similar scores**, never "probability".

## D10. The 2017 data
An earlier version of this project already evaluated on 2017. No scores, thresholds or files from it were used
here, but the cohort cannot be called never-seen. It is a **re-isolated holdout**. A strictly independent test
would need a different hotel dataset.

## D11. Final evaluation
One run of `src/final_evaluation.py` after freezing. It creates the lock file *before* reading the test rows.
Predeclared comparisons: never flag, always flag, random flagging at the training cancellation rate.
