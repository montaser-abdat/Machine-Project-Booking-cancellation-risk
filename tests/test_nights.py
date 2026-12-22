"""The app must count nights exactly like the dataset does, or training and use would disagree."""
from datetime import date

import pytest

from src.data_loading import load_development, raw_csv_path
from src.prediction import split_nights


def test_single_nights_follow_the_dataset_rule():
    assert split_nights(date(2016, 7, 3), date(2016, 7, 4)) == (1, 0)     # Sunday night
    assert split_nights(date(2016, 7, 4), date(2016, 7, 5)) == (1, 0)     # Monday night
    assert split_nights(date(2016, 7, 8), date(2016, 7, 9)) == (0, 1)     # Friday night


def test_full_week_has_two_weekend_nights():
    assert split_nights(date(2016, 7, 6), date(2016, 7, 13)) == (2, 5)


@pytest.mark.skipif(raw_csv_path(required=False) is None, reason="raw dataset not installed")
def test_rule_reproduces_every_development_booking():
    import pandas as pd
    dev = load_development()
    nights = dev["stays_in_weekend_nights"] + dev["stays_in_week_nights"]
    leave = dev["arrival_date"] + pd.to_timedelta(nights, unit="D")
    counted = [split_nights(a.date(), b.date())[0] for a, b in zip(dev["arrival_date"], leave)]
    assert counted == dev["stays_in_weekend_nights"].tolist()
