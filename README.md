# BookingGuard


**Hotel Booking Cancellation Risk: A Machine Learning Decision Support System**

Semester project, Data Mining & Machine Learning, An-Najah National University. Student: Montaser Abdat.

BookingGuard helps hotel staff find reservations that deserve a second look because they resemble bookings that were cancelled in the past.
It recommends a review. It never cancels a booking, charges a deposit or authorises overbooking.

![Booking assessment page](docs/screenshots/booking_assessment.png)

## Run the application (Windows PowerShell)

Requires Python 3.13.


```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\setup_data.py --source "<folder that contains hotel_bookings.csv>"
.\.venv\Scripts\python.exe scripts\reproduce.py --only-reference
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The trained model is included. The third and fourth commands add the dataset and build the file for the "similar bookings" table.

## Dataset

Antonio, N., de Almeida, A. & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41-49.
<https://doi.org/10.1016/j.dib.2018.11.126>

The CSV is **not** stored in this repository. The project uses the merged version named `hotel_bookings.csv` (119,390 rows, 32 columns), which is widely shared on
Kaggle as "Hotel booking demand". `scripts/setup_data.py` accepts only the file with the SHA-256 fingerprint listed in `DATA_DICTIONARY.md`.

## Method in short

| Topic | Decision |
|---|---|
| Task | Binary classification, 1 = cancelled |
| Cost | Total cost = missed cancellations + 2 x unnecessary flags (illustrative) |
| Split | By arrival date: train Jul 2015 - Jun 2016, validation Jul - Dec 2016, final test Jan - Aug 2017. Models are compared on validation bookings created after the training period |
| Inputs | 15 features that belong to the booking request. 16 raw columns excluded, mainly because of leakage |
| Models | Logistic Regression, Decision Tree, Random Forest, KNN written in NumPy, SVM, plus dummy policies |
| Selection | Lowest validation cost. Ties within 1% are decided by cross-validated ranking quality |

Results are in `reports/BookingGuard_Report.pdf` and on the *Model Evaluation* page of the app.

## Project map

| Path | Content |
|---|---|
| `app.py`, `app_pages/` | Streamlit application |
| `src/` | Data loading, cleaning, split, pipelines, metrics, tuning, selection, freezing, final evaluation, prediction |
| `src/models/knn_scratch.py` | KNN from scratch |
| `experiments/` | Five controlled experiments, KNN verification, interpretation |
| `reports/` | Report, figures, result tables, `experiment_log.csv` |
| `notebooks/` | Executed exploratory analysis |
| `docs/` | Requirements matrix, decisions, reproducibility, AI log, contribution, Arabic defense guide, audit |
| `tests/` | Automated tests |

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Honest limits

- The data describes two Portuguese hotels in 2015-2017.
- The 2017 period was already evaluated in an earlier version of this project, so it is a re-isolated holdout and not a never-seen test.
- Under the assumed costs no model is meaningfully cheaper than never flagging. The model ranks bookings by risk, and staff should read it that way.
- An independent audit corrected an earlier, misleading saving of 21.5%. See `docs/ROOT_CAUSE_ANALYSIS.md`.
- The model score is not a probability.

AI assistance is disclosed in `docs/AI_ASSISTANCE_LOG.md`.
