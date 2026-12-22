"""Everything the app needs to assess one booking. Uses the same pipeline object as training."""
import json
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_loading import file_sha256
from src.freeze import CONFIG_FILE, MODEL_FILE, REFERENCE_FILE
from src.preprocessing import risk_scores
from src.score_groups import find_score_group

LABELS = {
    "hotel": "Hotel type", "lead_time": "Lead time (days)", "arrival_date_month": "Arrival month",
    "stays_in_weekend_nights": "Weekend nights", "stays_in_week_nights": "Week nights", "adults": "Adults",
    "children": "Children", "babies": "Babies", "meal": "Meal plan", "market_segment": "Market segment",
    "distribution_channel": "Booking channel", "is_repeated_guest": "Returning guest",
    "reserved_room_type": "Room type code", "booked_via_agent": "Booked through an agent",
    "booked_by_company": "Booked by a company",
}


class ArtifactError(RuntimeError):
    """A saved file is missing or was changed. The message tells the user what to run."""


@dataclass
class Bundle:
    config: dict
    model: Any
    reference: dict


def load_bundle() -> Bundle:
    for path in (CONFIG_FILE, MODEL_FILE, REFERENCE_FILE):
        if not path.exists():
            raise ArtifactError(f"{path.name} is missing. Run: python scripts/reproduce.py --only-reference")
    frozen = json.loads(CONFIG_FILE.read_text())
    if file_sha256(MODEL_FILE) != frozen["model_sha256"]:
        raise ArtifactError("model.joblib does not match frozen_config.json. Restore both files from the repository.")
    return Bundle(frozen, joblib.load(MODEL_FILE), joblib.load(REFERENCE_FILE))


def split_nights(arrival: date, departure: date) -> tuple[int, int]:
    """(weekend nights, week nights) counted the way the dataset counts them.

    The data paper says weekend nights are Saturday and Sunday. The recorded values, however, match
    nights that START on Sunday or Monday in every development booking (tests/test_nights.py).
    The app must follow the recorded values, because the model learned from them."""
    nights = [arrival + timedelta(days=i) for i in range((departure - arrival).days)]
    weekend = sum(night.weekday() in (6, 0) for night in nights)
    return weekend, len(nights) - weekend


def validate_booking(booking: dict, frozen: dict) -> list[str]:
    """Problems that must be fixed before the booking can be assessed."""
    errors = []
    for name in config.NUMERIC_FEATURES:
        value = booking.get(name)
        if value is None:
            if name in ("children", "babies"):
                continue                          # optional: the pipeline fills these
            errors.append(f"{LABELS[name]} is required.")
        elif not isinstance(value, (int, float, np.number)):
            errors.append(f"{LABELS[name]} must be a number.")
        elif value < 0:
            errors.append(f"{LABELS[name]} cannot be negative.")
        elif value != int(value):
            errors.append(f"{LABELS[name]} must be a whole number.")
    if errors:
        return errors
    if sum(booking.get(n) or 0 for n in ("adults", "children", "babies")) == 0:
        errors.append("Enter at least one guest.")
    if booking["stays_in_weekend_nights"] + booking["stays_in_week_nights"] == 0:
        errors.append("Enter at least one night.")
    return errors


def input_warnings(booking: dict, frozen: dict) -> list[str]:
    """Bookings the model can score but has little or no experience with."""
    warnings = []
    for name, (low, high) in frozen["training_limits"].items():
        value = booking.get(name)
        if value is not None and not low <= value <= high:
            warnings.append(f"{LABELS[name]} = {value:g} is outside the training data ({low:g} to {high:g}).")
    lead, longest = booking.get("lead_time"), frozen["longest_validated_lead_time"]
    if lead is not None and longest < lead <= frozen["training_limits"]["lead_time"][1]:
        warnings.append(f"The system was checked on bookings made up to {longest} days ahead. This one is {lead:g} days ahead, so its score is less certain.")
    for name, known in frozen["categories"].items():
        if booking.get(name) is not None and booking[name] not in known:
            warnings.append(f"{LABELS[name]} '{booking[name]}' did not appear in the training data.")
    return warnings


def as_frame(booking: dict) -> pd.DataFrame:
    row = {name: booking.get(name) for name in config.FEATURES}
    frame = pd.DataFrame([row]).astype({c: float for c in config.NUMERIC_FEATURES + config.BINARY_FEATURES})
    for column in config.CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
    return frame


def similar_bookings(bundle: Bundle, frame: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """The k closest distinct training bookings, found with the NumPy KNN."""
    ref = bundle.reference
    distances, rows = ref["knn"].kneighbors(ref["preprocessor"].transform(frame), k)
    return ref["profiles"].iloc[rows[0]].reset_index(drop=True).assign(distance=distances[0])


def assess(bundle: Bundle, booking: dict) -> dict:
    errors = validate_booking(booking, bundle.config)
    if errors:
        raise ValueError(" ".join(errors))
    frame = as_frame(booking)
    score = float(risk_scores(bundle.model, frame)[0])
    return {"score": score, "threshold": bundle.config["threshold"], "flagged": score >= bundle.config["threshold"],
            "group": find_score_group(bundle.config["score_groups"], score),
            "similar": similar_bookings(bundle, frame), "warnings": input_warnings(booking, bundle.config)}
