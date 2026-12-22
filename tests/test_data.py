"""Schema, cleaning, leakage exclusion and temporal split."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_cleaning import clean_bookings, make_features, valid_booking_mask
from src.data_loading import RAW_COLUMNS, load_development, raw_csv_path
from src.splitting import assign_split, development_split, prospective_mask

needs_data = pytest.mark.skipif(raw_csv_path(required=False) is None, reason="raw dataset not installed")


def raw_row(**changes):
    row = dict(hotel="City Hotel", is_canceled=0, lead_time=10, arrival_date_year=2016,
               arrival_date_month="May", arrival_date_week_number=20, arrival_date_day_of_month=10,
               stays_in_weekend_nights=1, stays_in_week_nights=2, adults=2, children=0.0, babies=0,
               meal="BB", country="PRT", market_segment="Direct", distribution_channel="Direct",
               is_repeated_guest=0, previous_cancellations=0, previous_bookings_not_canceled=0,
               reserved_room_type="A", assigned_room_type="A", booking_changes=0,
               deposit_type="No Deposit", agent="NULL", company="NULL", days_in_waiting_list=0,
               customer_type="Transient", adr=80.0, required_car_parking_spaces=0,
               total_of_special_requests=0, reservation_status="Check-Out",
               reservation_status_date="2016-05-13")
    return pd.DataFrame([row | changes])


def test_split_boundaries_are_exact():
    dates = pd.to_datetime(["2015-07-01", "2016-06-30", "2016-07-01", "2016-12-31", "2017-01-01", "2017-08-31"])
    assert assign_split(pd.Series(dates)).tolist() == ["train", "train", "validation", "validation", "test", "test"]


def test_dates_outside_the_documented_period_fail():
    with pytest.raises(ValueError):
        assign_split(pd.Series(pd.to_datetime(["2015-06-30"])))


def test_null_agent_means_no_agent_not_missing():
    X = make_features(clean_bookings(pd.concat([raw_row(), raw_row(agent="9", company="40")])))
    assert X["booked_via_agent"].tolist() == [0, 1]
    assert X["booked_by_company"].tolist() == [0, 1]


def test_undefined_meal_is_no_meal_package():
    assert clean_bookings(raw_row(meal="Undefined"))["meal"].iloc[0] == "SC"


def test_undefined_segment_is_a_genuine_unknown():
    assert pd.isna(clean_bookings(raw_row(market_segment="Undefined"))["market_segment"].iloc[0])


def test_bookings_without_guests_are_invalid_but_rare_ones_stay():
    df = pd.concat([raw_row(adults=0), raw_row(adults=40), raw_row(stays_in_weekend_nights=0, stays_in_week_nights=0)])
    assert valid_booking_mask(df).tolist() == [False, True, True]


def test_no_leakage_column_reaches_the_features():
    X = make_features(clean_bookings(raw_row()))
    assert list(X.columns) == config.FEATURES
    assert not set(X.columns) & set(config.EXCLUDED_COLUMNS)
    assert config.TARGET not in X.columns
    assert {"reservation_status", "reservation_status_date", "required_car_parking_spaces",
            "assigned_room_type", "booking_changes", "deposit_type", "adr"} <= set(config.EXCLUDED_COLUMNS)


def test_every_raw_column_has_a_documented_decision():
    used = {"agent", "company", "arrival_date_month", config.TARGET} | (set(config.FEATURES) & set(RAW_COLUMNS))
    assert used | set(config.EXCLUDED_COLUMNS) == set(RAW_COLUMNS)


def test_prospective_mask_uses_creation_date():
    df = pd.concat([raw_row(lead_time=5, arrival_date_month="July"), raw_row(lead_time=60, arrival_date_month="July")])
    assert prospective_mask(df, pd.Timestamp("2016-06-30")).tolist() == [True, False]


@needs_data
def test_development_loader_never_returns_2017():
    dev = load_development()
    assert dev["arrival_date"].max() <= config.VALIDATION_END
    assert dev[config.TARGET].isin([0, 1]).all()


@needs_data
def test_train_and_validation_do_not_overlap():
    train, valid = development_split()
    assert train["arrival_date"].max() < valid["arrival_date"].min()
    assert not set(train["row_id"]) & set(valid["row_id"])


@needs_data
def test_duplicate_policy_keeps_identical_rows():
    manifest = json.loads(config.SPLIT_MANIFEST.read_text())
    train, valid = development_split()
    assert manifest["splits"]["train"]["rows"] == len(train)
    assert manifest["splits"]["validation"]["rows"] == len(valid)
    assert train.drop(columns="row_id").duplicated().any()
