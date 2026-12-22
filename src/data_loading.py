"""Read and verify the raw CSV without exposing 2017 rows to development code."""
import hashlib
import os
from pathlib import Path

import pandas as pd

from src import config
from src.splitting import assign_split

RAW_COLUMNS = [
    "hotel", "is_canceled", "lead_time", "arrival_date_year", "arrival_date_month",
    "arrival_date_week_number", "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies", "meal", "country", "market_segment",
    "distribution_channel", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type", "assigned_room_type", "booking_changes",
    "deposit_type", "agent", "company", "days_in_waiting_list", "customer_type", "adr",
    "required_car_parking_spaces", "total_of_special_requests", "reservation_status",
    "reservation_status_date",
]


def raw_csv_path(required: bool = True) -> Path | None:
    """data/raw/hotel_bookings.csv, or the file named by BOOKINGGUARD_DATA."""
    path = Path(os.environ.get("BOOKINGGUARD_DATA", config.RAW_DIR / config.RAW_FILE_NAME))
    if path.is_file():
        return path
    if required:
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run: python scripts/setup_data.py --source <folder or csv>")
    return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_with_split() -> pd.DataFrame:
    """Parse the file, check its fingerprint and schema, and add row_id, arrival_date and split."""
    path = raw_csv_path()
    actual = file_sha256(path)
    if actual != config.RAW_SHA256:
        raise ValueError(f"Unexpected dataset fingerprint {actual}. Expected {config.RAW_SHA256}.")
    # 'NULL' is kept as text because the authors use it to mean "not applicable", not "missing".
    df = pd.read_csv(path, keep_default_na=False, na_values=["", "NA"])
    if list(df.columns) != RAW_COLUMNS:
        raise ValueError("The dataset columns do not match the documented schema.")
    df["row_id"] = range(len(df))
    df["arrival_date"] = pd.to_datetime(pd.DataFrame({
        "year": df["arrival_date_year"],
        "month": df["arrival_date_month"].map({m: i for i, m in enumerate(config.MONTHS, 1)}),
        "day": df["arrival_date_day_of_month"],
    }))
    df["split"] = assign_split(df["arrival_date"])
    return df


def load_development() -> pd.DataFrame:
    """Raw rows with arrivals up to 31 December 2016. 2017 rows are dropped before returning."""
    df = _read_with_split()
    return df[df["split"] != "test"].reset_index(drop=True)


def load_sealed_test() -> pd.DataFrame:
    """2017 rows. Only src/final_evaluation.py may call this, after the lock file is created."""
    df = _read_with_split()
    return df[df["split"] == "test"].reset_index(drop=True)


def split_index() -> pd.DataFrame:
    """Row ids, arrival dates and split names only, for the integrity manifest."""
    return _read_with_split()[["row_id", "arrival_date", "split"]]
