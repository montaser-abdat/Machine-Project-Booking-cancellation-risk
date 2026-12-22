"""Temporal split by arrival date, the integrity manifest and time-aware CV folds."""
import hashlib
import json

import numpy as np
import pandas as pd

from src import config


def assign_split(arrival: pd.Series) -> pd.Series:
    if arrival.min() < config.TRAIN_START or arrival.max() > config.TEST_END:
        raise ValueError("Arrival dates fall outside July 2015 - August 2017.")
    names = np.select([arrival <= config.TRAIN_END, arrival <= config.VALIDATION_END],
                      ["train", "validation"], default="test")
    return pd.Series(names, index=arrival.index)


def development_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cleaned training and validation rows."""
    from src.data_cleaning import clean_bookings
    from src.data_loading import load_development
    dev = clean_bookings(load_development())
    return tuple(dev[dev["split"] == name].reset_index(drop=True) for name in ("train", "validation"))


def prospective_mask(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.Series:
    """True for bookings created after the training cutoff (creation = arrival - lead time)."""
    months = {m: i for i, m in enumerate(config.MONTHS, 1)}
    arrival = pd.to_datetime(pd.DataFrame({
        "year": df["arrival_date_year"], "month": df["arrival_date_month"].map(months),
        "day": df["arrival_date_day_of_month"]}))
    return arrival - pd.to_timedelta(df["lead_time"], unit="D") > cutoff


# Expanding window inside the initial training year: always learn from the past, score the future.
CV_CUTOFFS = [("2015-12-31", "2016-02-29"), ("2016-02-29", "2016-04-30"), ("2016-04-30", "2016-06-30")]


def time_folds(arrival: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    folds = []
    for train_end, valid_end in CV_CUTOFFS:
        train = arrival <= pd.Timestamp(train_end)
        valid = (arrival > pd.Timestamp(train_end)) & (arrival <= pd.Timestamp(valid_end))
        folds.append((np.flatnonzero(train), np.flatnonzero(valid)))
    return folds


def row_hash(row_ids) -> str:
    return hashlib.sha256(",".join(map(str, sorted(row_ids))).encode()).hexdigest()


def write_manifest() -> dict:
    """Record what belongs to each split. For 2017 only counts, dates and a hash are stored."""
    from src.data_loading import split_index
    index = split_index()
    train, valid = development_split()
    splits = {}
    for name, group in index.groupby("split", sort=False):
        splits[name] = {
            "raw_rows": len(group),
            "first_arrival": str(group["arrival_date"].min().date()),
            "last_arrival": str(group["arrival_date"].max().date()),
            "raw_row_id_sha256": row_hash(group["row_id"]),
        }
    splits["train"]["rows"], splits["validation"]["rows"] = len(train), len(valid)
    manifest = {
        "split_id": "arrival-date-v1", "dataset_sha256": config.RAW_SHA256,
        "rule": "train <= 2016-06-30 < validation <= 2016-12-31 < test <= 2017-08-31 (arrival date)",
        "duplicate_policy": "identical rows are kept (no booking identifier exists)",
        "splits": splits,
        "note": "Only structural facts are stored for the test split. Its target is not inspected here.",
    }
    config.SPLIT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    print(json.dumps(write_manifest()["splits"], indent=2))
