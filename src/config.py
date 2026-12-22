"""Single place for paths, dates, feature lists and decision rules."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_FILE_NAME = "hotel_bookings.csv"
RAW_SHA256 = "7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06"
SPLIT_MANIFEST = ROOT / "data" / "split_manifest.json"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "reports" / "figures"
RESULTS = ROOT / "reports" / "results"
FINAL_TEST_DIR = RESULTS / "final_test"
EXPERIMENT_LOG = ROOT / "reports" / "experiment_log.csv"

SEED = 42
TARGET = "is_canceled"

# Illustrative decision costs (not measured by the hotels).
COST_FALSE_POSITIVE = 2
COST_FALSE_NEGATIVE = 1

# Cohorts are defined by ARRIVAL date, not by booking-creation date.
TRAIN_START = pd.Timestamp("2015-07-01")
TRAIN_END = pd.Timestamp("2016-06-30")
VALIDATION_END = pd.Timestamp("2016-12-31")
TEST_END = pd.Timestamp("2017-08-31")

NUMERIC_FEATURES = [
    "lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
]
BINARY_FEATURES = ["is_repeated_guest", "booked_via_agent", "booked_by_company"]
CATEGORICAL_FEATURES = [
    "hotel", "arrival_date_month", "meal", "market_segment", "distribution_channel",
    "reserved_room_type",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# Raw columns that never enter the feature matrix. DATA_DICTIONARY.md gives the evidence.
EXCLUDED_COLUMNS = {
    "reservation_status": "Outcome of the booking (leakage).",
    "reservation_status_date": "Date of the outcome (leakage).",
    "required_car_parking_spaces": "Practically only recorded for guests who arrive (leakage).",
    "assigned_room_type": "Decided close to or at arrival (leakage).",
    "booking_changes": "Accumulates until check-in or cancellation (leakage).",
    "deposit_type": "Derived from payments made up to arrival or cancellation (leakage).",
    "adr": "Computed from lodging transactions, unknown at booking (leakage risk).",
    "days_in_waiting_list": "Only known after the booking is confirmed (not available yet).",
    "total_of_special_requests": "Requests can be added until arrival (not available yet).",
    "country": "Often corrected only at check-in, so it encodes arrival (leakage).",
    "previous_cancellations": "Contradicts is_repeated_guest and marks whole cancelled groups (leakage).",
    "previous_bookings_not_canceled": "Same derivation as previous_cancellations (leakage risk).",
    "customer_type": "Contradicts its definition for whole cancelled blocks, probably updated later (leakage risk).",
    "arrival_date_year": "Identifies the split period and cannot generalise to a new year.",
    "arrival_date_week_number": "Redundant with arrival month.",
    "arrival_date_day_of_month": "Used only to build the arrival date for the split.",
}

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
