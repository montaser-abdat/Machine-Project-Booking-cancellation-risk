# Data dictionary and availability audit

**Dataset:** Hotel Booking Demand. **Authors:** Nuno Antonio, Ana de Almeida, Luis Nunes (2019), *Hotel booking demand datasets*,
Data in Brief 22, 41-49, [doi:10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126) (open access, article licence CC BY 4.0).

**File used:** `hotel_bookings.csv`, the two hotel files merged with a `hotel` column.
SHA-256 `7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06`. It has 119,390 rows, which equals the paper's 40,060 + 79,330.

**Each row** is one booking due to arrive between 1 July 2015 and 31 August 2017.

**When the values were recorded.** The paper sets the observation time to **the day before arrival**, using the booking change
log where a value changed. No column is guaranteed to be a booking-creation value. "Part of the request" below means
that the attribute exists as soon as the booking is recorded. A later amendment can still have replaced the first value.

Evidence codes: **P** = stated in the data paper. **D** = measured on development data (`reports/results/leakage_audit.csv`). **J** = our judgement.

## Target
| Column | Meaning | Type |
|---|---|---|
| `is_canceled` | 1 = cancelled (no-shows are included in class 1), 0 = the guest checked in | binary |

## Approved inputs (15)
| Feature | Meaning | Type | Available | Evidence | Leakage risk | Why kept |
|---|---|---|---|---|---|---|
| `hotel` | City Hotel or Resort Hotel | categorical | At request | P | None | Basic context |
| `lead_time` | Days from booking entry to arrival | integer | At request | P | Low | Known once the dates are known |
| `arrival_date_month` | Month of arrival | categorical | At request | P | Low | Season |
| `stays_in_weekend_nights` | Saturday/Sunday nights booked | integer | At request | P, J | Low: stay can be amended | Part of the request. **See the note on nights** |
| `stays_in_week_nights` | Monday-Friday nights booked | integer | At request | P, J | Low: stay can be amended | Part of the request |
| `adults` | Number of adults | integer | At request | P, J | Low: can be amended | Part of the request |
| `children` | Number of children | integer | At request | P, J | Low: can be amended | Part of the request |
| `babies` | Number of babies | integer | At request | P, J | Low: can be amended | Part of the request |
| `meal` | Meal package: SC (none), BB, HB, FB | categorical | At request | P, J | Low: can be amended | Part of the request |
| `market_segment` | Commercial segment (Online TA, Groups, Direct...) | categorical | At request | P | Low | Describes how the booking arrived |
| `distribution_channel` | Booking channel (TA/TO, Direct, Corporate, GDS) | categorical | At request | P | Low | Describes how the booking arrived |
| `is_repeated_guest` | 1 if a customer profile existed before this booking | binary | At request | P | Medium: the profile may be linked later | Staff can look it up |
| `reserved_room_type` | Room type code requested | categorical | At request | P | Low: can be amended | Part of the request |
| `booked_via_agent` | 1 if `agent` is not NULL | binary, derived | At request | P: NULL = no agent | Low | Replaces an anonymous ID with many levels |
| `booked_by_company` | 1 if `company` is not NULL | binary, derived | At request | P: NULL = not applicable | Low | Replaces an anonymous ID with many levels |

**Note on nights.** The paper defines weekend nights as Saturday and Sunday. In every one of the development bookings the recorded
value equals the number of nights that *start on Sunday or Monday* instead (checked in `tests/test_nights.py`). We keep the recorded
values and make the app count in the same way, so that training and use agree. The staff only enter dates.

## Excluded columns
| Column | Meaning | Type | Really available | Evidence | Leakage risk | Reason for exclusion |
|---|---|---|---|---|---|---|
| `reservation_status` | Canceled / Check-Out / No-Show | categorical | After the outcome | P | Certain | It is the target in words |
| `reservation_status_date` | Date of the last status | date | After the outcome | P | Certain | Used only in the isolated label-timing check |
| `required_car_parking_spaces` | Parking spaces | integer | Close to arrival | D: 0 % cancelled when above 0 | High | Practically recorded only for guests who arrive |
| `assigned_room_type` | Room finally assigned | categorical | Close to arrival | P, D | High | Assignment happens late |
| `booking_changes` | Number of amendments | integer | Until check-in or cancellation | P | High | Accumulates over the booking's life |
| `deposit_type` | No Deposit / Non Refund / Refundable | categorical | Up to arrival or cancellation | P: derived from payments. D: 99 % cancelled for Non Refund | High | Depends on later payments |
| `adr` | Average daily rate | numeric | After transactions are posted | P | High | Lodging transactions divided by nights |
| `days_in_waiting_list` | Days until confirmed | integer | After confirmation | P | Medium | Not known when the request arrives |
| `total_of_special_requests` | Number of special requests | integer | Any time before arrival | P, J | Medium | Accumulates, so guests who stay have longer to add requests |
| `country` | Guest's country | categorical | Often only at check-in | P, D: PRT 56 % vs 20 % elsewhere | High | Corrected for guests who arrive |
| `customer_type` | Transient, Transient-Party, Contract, Group | categorical | Probably updated until arrival | D: in blocks of 10+ rooms, 93 % of kept rows are Transient-Party, but only 6 % of rows cancelled 121-240 days before arrival (`reports/audit/value_by_cancellation_time.csv`) | High | A value fixed at the request could not depend on when the booking was cancelled |
| `previous_cancellations` | Earlier cancelled bookings of the profile | integer | Unclear | D: 99 % cancelled among *non-repeated* guests with a value above 0. Rows of one block with value 1 are cancelled far more often than the rest of the same block | High | Contradictory, and marks whole cancelled groups |
| `previous_bookings_not_canceled` | Earlier kept bookings | integer | Unclear | P: same derivation as above | Medium | Excluded together with `previous_cancellations` |
| `arrival_date_year` | Year of arrival | integer | At request | P | None | Would only identify the period, 2017 never appears in training |
| `arrival_date_week_number` | Week of arrival | integer | At request | P | None | Redundant with month |
| `arrival_date_day_of_month` | Day of arrival | integer | At request | P | None | Used only to build the split date |
| `agent`, `company` (IDs) | Anonymous IDs | categorical | At request | P | Low | Only the presence flag is used. The agent code was tested on eight time folds and gave no consistent gain (`reports/audit/agent_folds.csv`) |

## Missing values
| Kind | Column | Handling |
|---|---|---|
| Structural | `agent`, `company` = "NULL" | "No agent" / "no company" flag |
| Category | `meal` = "Undefined" | Recoded to SC, as the paper defines them together |
| Genuine unknown | `market_segment`, `distribution_channel` = "Undefined" | Most frequent training value |
| Genuine unknown | `children` empty (4 development rows) | Training median |
