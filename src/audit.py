"""Dataset audit on development rows: validity, leakage evidence, duplicates, label timing."""
import json

import pandas as pd

from src import config
from src.data_cleaning import clean_bookings, make_features, valid_booking_mask
from src.data_loading import load_development


def leakage_evidence(dev: pd.DataFrame) -> pd.DataFrame:
    """Cancellation rates that look too good to be known before the outcome."""
    overall = dev[config.TARGET].mean()
    not_repeated_with_history = (dev["is_repeated_guest"] == 0) & (dev["previous_cancellations"] > 0)
    groups = {
        "All development bookings": pd.Series(True, index=dev.index),
        "deposit_type = Non Refund": dev["deposit_type"] == "Non Refund",
        "deposit_type = No Deposit": dev["deposit_type"] == "No Deposit",
        "previous_cancellations = 1": dev["previous_cancellations"] == 1,
        "previous_cancellations > 0 but guest not repeated": not_repeated_with_history,
        "previous_bookings_not_canceled > 0": dev["previous_bookings_not_canceled"] > 0,
        "required_car_parking_spaces > 0": dev["required_car_parking_spaces"] > 0,
        "assigned_room_type differs from reserved": dev["assigned_room_type"] != dev["reserved_room_type"],
        "booking_changes > 0": dev["booking_changes"] > 0,
        "total_of_special_requests > 0": dev["total_of_special_requests"] > 0,
        "Groups segment, customer_type Transient": (dev["market_segment"] == "Groups") & (dev["customer_type"] == "Transient"),
        "Groups segment, customer_type Transient-Party": (dev["market_segment"] == "Groups") & (dev["customer_type"] == "Transient-Party"),
        "country = PRT": dev["country"] == "PRT",
        "country is another country": ~dev["country"].isin(["PRT", "NULL"]),
    }
    return pd.DataFrame([{
        "group": name, "bookings": int(mask.sum()), "cancellation_rate": dev.loc[mask, config.TARGET].mean(),
        "difference_from_overall": dev.loc[mask, config.TARGET].mean() - overall,
    } for name, mask in groups.items()])


def cleaning_summary(dev: pd.DataFrame) -> pd.DataFrame:
    valid = valid_booking_mask(dev)
    kept = dev[valid]
    rows = [("Development rows in the raw file", len(dev)),
            ("Removed: no guests at all", int((~valid).sum())),
            ("Rows kept", len(kept)),
            ("meal 'Undefined' recoded to SC (no meal package)", int((kept["meal"] == "Undefined").sum())),
            ("market_segment 'Undefined' treated as missing", int((kept["market_segment"] == "Undefined").sum())),
            ("distribution_channel 'Undefined' treated as missing",
             int((kept["distribution_channel"] == "Undefined").sum())),
            ("children missing (imputed in the pipeline)", int(kept["children"].isna().sum())),
            ("agent NULL = no travel agent (structural)", int((kept["agent"] == "NULL").sum())),
            ("company NULL = no company (structural)", int((kept["company"] == "NULL").sum()))]
    return pd.DataFrame(rows, columns=["step", "rows"])


def duplicate_audit(dev: pd.DataFrame) -> dict:
    """Identical raw rows, and rows that share all model features, with conflicting labels counted."""
    raw_columns = [c for c in dev.columns if c not in ("row_id", "split", "arrival_date")]
    extra_raw = dev.duplicated(raw_columns)
    clean = clean_bookings(dev)
    table = make_features(clean).assign(target=clean[config.TARGET].to_numpy(), split=clean["split"].to_numpy())
    per_profile = table.groupby(config.FEATURES, dropna=False)["target"].agg(["size", "nunique"])
    is_extra = table.duplicated(config.FEATURES + ["target", "split"])
    train_profiles = pd.MultiIndex.from_frame(table.loc[table.split == "train", config.FEATURES].astype(str))
    valid_profiles = pd.MultiIndex.from_frame(table.loc[table.split == "validation", config.FEATURES].astype(str))
    in_group = dev.duplicated(raw_columns, keep=False)
    return {
        "development_rows_raw": len(dev),
        "exact_raw_repeats_beyond_first": int(extra_raw.sum()),
        "share_of_exact_repeats_in_groups_or_offline_agents": float(
            dev.loc[in_group, "market_segment"].isin(["Groups", "Offline TA/TO"]).mean()),
        "share_of_all_rows_in_groups_or_offline_agents": float(
            dev["market_segment"].isin(["Groups", "Offline TA/TO"]).mean()),
        "largest_identical_block": int(dev.groupby(raw_columns, dropna=False).size().max()),
        "rows_after_cleaning": len(table),
        "feature_and_target_repeats_beyond_first": int(is_extra.sum()),
        "rows_if_repeats_were_dropped": int((~is_extra).sum()),
        "cancellation_rate_keeping_all": float(table["target"].mean()),
        "cancellation_rate_if_dropped": float(table.loc[~is_extra, "target"].mean()),
        "feature_profiles_with_both_outcomes": int((per_profile["nunique"] == 2).sum()),
        "rows_in_profiles_with_both_outcomes": int(per_profile.loc[per_profile["nunique"] == 2, "size"].sum()),
        "validation_rows_with_a_feature_twin_in_training": int(valid_profiles.isin(train_profiles).sum()),
    }


def label_timing(dev: pd.DataFrame) -> dict:
    """Isolated metadata check: were the training labels known at the training cutoff?"""
    status_date = pd.to_datetime(dev["reservation_status_date"])
    cancelled, train = dev[config.TARGET] == 1, dev["split"] == "train"
    created = dev["arrival_date"] - pd.to_timedelta(dev["lead_time"], unit="D")
    valid = dev["split"] == "validation"
    return {
        "cancellations_dated_after_arrival": int((cancelled & (status_date > dev["arrival_date"])).sum()),
        "training_cancellations_dated_after_cutoff": int(
            (cancelled & train & (status_date > config.TRAIN_END)).sum()),
        "no_shows_counted_as_cancelled": int((dev["reservation_status"] == "No-Show").sum()),
        "validation_rows": int(valid.sum()),
        "validation_rows_created_after_cutoff": int((valid & (created > config.TRAIN_END)).sum()),
    }


def main():
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    dev = load_development()
    leakage_evidence(dev).to_csv(config.RESULTS / "leakage_audit.csv", index=False)
    cleaning_summary(dev).to_csv(config.RESULTS / "cleaning_summary.csv", index=False)
    audit = {"duplicates": duplicate_audit(dev), "label_timing": label_timing(dev)}
    assert audit["label_timing"]["training_cancellations_dated_after_cutoff"] == 0
    (config.RESULTS / "dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    print(leakage_evidence(dev).round(3).to_string())


if __name__ == "__main__":
    main()
