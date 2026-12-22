"""Rule-based cleaning. Nothing here is learned from data, so it is safe on any split."""
import numpy as np
import pandas as pd

from src import config


def valid_booking_mask(df: pd.DataFrame) -> pd.Series:
    """A reservation needs at least one guest. Unusual but possible bookings are kept."""
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    return guests > 0


def clean_bookings(df: pd.DataFrame) -> pd.DataFrame:
    """Drop impossible rows and give every kind of 'missing' its documented meaning."""
    out = df[valid_booking_mask(df)].copy()
    # The data paper lists Undefined and SC as the same thing: no meal package.
    out["meal"] = out["meal"].replace("Undefined", "SC")
    # Here 'Undefined' is a genuine unknown, so the pipeline imputes it from training data.
    for column in ("market_segment", "distribution_channel"):
        out[column] = out[column].replace("Undefined", np.nan)
    return out


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return exactly the approved feature columns, in a fixed order."""
    out = df.copy()
    # NULL means "no travel agent" / "no company" (structural), not an unknown value.
    out["booked_via_agent"] = (out["agent"] != "NULL").astype(int)
    out["booked_by_company"] = (out["company"] != "NULL").astype(int)
    return out[config.FEATURES].reset_index(drop=True)


def features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    return make_features(df), df[config.TARGET].to_numpy()
