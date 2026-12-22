"""Exploratory data analysis on development data (arrivals up to 31 December 2016)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src import config
from src.data_cleaning import clean_bookings, make_features
from src.data_loading import load_development
from src.plotting import CANCELLED, INK, KEPT, MUTED, label_bars, save

LEAD_BINS = [-1, 7, 30, 90, 180, 365, 10_000]
LEAD_LABELS = ["0-7", "8-30", "31-90", "91-180", "181-365", "over 365"]


def eda_table() -> pd.DataFrame:
    """Approved features plus target, arrival month and split."""
    clean = clean_bookings(load_development())
    return make_features(clean).assign(
        customer_type=clean["customer_type"].to_numpy(),        # explored only, not a model input
        cancelled=clean[config.TARGET].to_numpy(), arrival_date=clean["arrival_date"].to_numpy(),
        split=clean["split"].to_numpy(), arrival_period=clean["arrival_date"].dt.to_period("M").astype(str).to_numpy())


def rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    out = df.groupby(column, observed=True)["cancelled"].agg(bookings="size", cancellation_rate="mean")
    return out.reset_index().rename(columns={column: "value"}).assign(feature=column)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Describe numeric features and count values outside the 1.5 x IQR fences."""
    rows = []
    for name in config.NUMERIC_FEATURES:
        s = df[name].dropna()
        q1, q3 = s.quantile([.25, .75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        rows.append({"feature": name, "mean": s.mean(), "median": s.median(), "std": s.std(), "q1": q1, "q3": q3,
                     "min": s.min(), "max": s.max(), "iqr_upper_fence": high,
                     "outside_iqr_share": ((s < low) | (s > high)).mean(), "missing": int(df[name].isna().sum())})
    return pd.DataFrame(rows)


def plot_class_balance(df):
    table = df.groupby(["split", "hotel"])["cancelled"].agg(["size", "mean"]).reset_index()
    names = [f"{'Train' if r.split == 'train' else 'Validation'}: {r.hotel}" for r in table.itertuples()]
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    kept = ax.barh(names, table["size"] * (1 - table["mean"]), color=KEPT, height=.55, label="Not cancelled")
    ax.barh(names, table["size"] * table["mean"], left=table["size"] * (1 - table["mean"]) + 120,
            color=CANCELLED, height=.55, label="Cancelled")
    for bar, size, rate in zip(kept, table["size"], table["mean"]):
        ax.text(size + 450, bar.get_y() + bar.get_height() / 2, f"{rate:.0%} cancelled", va="center", fontsize=8.5)
    ax.set(xlabel="Bookings", title="Bookings and cancellations by period and hotel", xlim=(0, 41000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.45, -.32))
    save(fig, "eda_class_balance")


def plot_lead_time(df):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 3))
    bins = np.arange(0, 421, 20)
    for value, color, name in ((0, KEPT, "Not cancelled"), (1, CANCELLED, "Cancelled")):
        left.hist(df.loc[df.cancelled == value, "lead_time"], bins=bins, density=True, histtype="step",
                  linewidth=2, color=color, label=name)
    left.set(title="Lead-time distribution per class", xlabel="Days between booking and arrival", ylabel="Density")
    left.legend()
    table = rate_by(df.assign(lead=pd.cut(df.lead_time, LEAD_BINS, labels=LEAD_LABELS)), "lead")
    bars = right.barh(table["value"].astype(str), table["cancellation_rate"], color=CANCELLED, height=.55)
    right.set(title="Cancellation rate by lead time", xlabel="Cancellation rate", ylabel="Lead time (days)", xlim=(0, .85))
    right.xaxis.set_major_formatter(PercentFormatter(1)); right.invert_yaxis(); right.grid(axis="y", visible=False)
    label_bars(right, bars, [f"{r:.0%}" for r in table["cancellation_rate"]])
    save(fig, "eda_lead_time")


def plot_rates(df):
    features = {"hotel": "Hotel", "customer_type": "Customer type", "market_segment": "Market segment",
                "distribution_channel": "Distribution channel"}
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.2), gridspec_kw={"height_ratios": [4, 7]})
    for ax, (column, title) in zip(axes.ravel(), features.items()):
        table = rate_by(df, column).query("bookings >= 100").sort_values("cancellation_rate", ascending=False)
        bars = ax.barh([f"{v} (n={n:,})" for v, n in zip(table["value"], table["bookings"])],
                       table["cancellation_rate"], color=CANCELLED, height=.55)
        ax.axvline(df["cancelled"].mean(), color=MUTED, linestyle=(0, (6, 4)), linewidth=1.3)
        ax.set(title=title, xlim=(0, .8)); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        label_bars(ax, bars, [f"{r:.0%}" for r in table["cancellation_rate"]])
    axes[1, 0].set_xlabel(f"Cancellation rate (dashed line: overall {df['cancelled'].mean():.0%})")
    save(fig, "eda_rates")


def plot_time(df):
    table = rate_by(df, "arrival_period")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.2, 4.4), sharex=True)
    first_validation = list(table["value"]).index("2016-07")
    colors = [KEPT if i < first_validation else "#8db9dc" for i in range(len(table))]
    top.bar(table["value"], table["bookings"], color=colors, width=.62)
    top.set(title="Bookings per arrival month (dark: training, light: validation)", ylabel="Bookings")
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}")); top.grid(axis="x", visible=False)
    bottom.plot(table["value"], table["cancellation_rate"], color=CANCELLED, marker="o", markersize=5)
    bottom.set(title="Cancellation rate per arrival month", ylabel="Cancellation rate", ylim=(0, .55))
    bottom.yaxis.set_major_formatter(PercentFormatter(1)); bottom.tick_params(axis="x", rotation=60)
    for ax in (top, bottom):
        ax.axvline(first_validation - .5, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.3)
    save(fig, "eda_time")


def plot_outliers(df):
    names = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults"]
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.9))
    for ax, name in zip(axes, names):
        ax.boxplot([df.loc[df.cancelled == v, name] for v in (0, 1)], tick_labels=["Not\ncancelled", "Cancelled"],
                   widths=.5, flierprops=dict(marker=".", markersize=3, markerfacecolor=MUTED, markeredgecolor="none"),
                   medianprops=dict(color=CANCELLED, linewidth=2), boxprops=dict(color=INK), whiskerprops=dict(color=INK))
        ax.set_title(name.replace("stays_in_", "").replace("_", " ")); ax.grid(axis="x", visible=False)
    save(fig, "eda_outliers")


def plot_correlation(df):
    corr = df[config.NUMERIC_FEATURES + config.BINARY_FEATURES + ["cancelled"]].corr(method="spearman")
    labels = [c.replace("stays_in_", "").replace("_", " ") for c in corr.columns]
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, bool)), vmin=-1, vmax=1, annot=True, fmt=".2f",
                cmap=sns.blend_palette([KEPT, "#f2f2f2", CANCELLED], as_cmap=True), xticklabels=labels, yticklabels=labels,
                annot_kws={"size": 7.5}, cbar_kws={"label": "Spearman correlation", "shrink": .7}, ax=ax)
    ax.set_title("Correlation between inputs and cancellation"); ax.grid(False)
    save(fig, "eda_correlation")


def main():
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    df = eda_table()
    numeric_summary(df).to_csv(config.RESULTS / "eda_numeric_summary.csv", index=False)
    lead = df.assign(lead_time_group=pd.cut(df.lead_time, LEAD_BINS, labels=LEAD_LABELS))
    columns = ["hotel", "customer_type", "market_segment", "distribution_channel", "meal", "reserved_room_type",
               "arrival_period", "lead_time_group", "is_repeated_guest", "booked_via_agent", "booked_by_company"]
    pd.concat([rate_by(lead, c).astype({"value": str}) for c in columns]).to_csv(
        config.RESULTS / "eda_rates.csv", index=False)
    overview = {
        "scope": "development data only (arrivals 2015-07-01 to 2016-12-31), after cleaning",
        "bookings": len(df), "input_features": len(config.FEATURES),
        "numeric_and_binary_features": len(config.NUMERIC_FEATURES + config.BINARY_FEATURES),
        "categorical_features": len(config.CATEGORICAL_FEATURES),
        "cancelled": int(df.cancelled.sum()), "cancellation_rate": float(df.cancelled.mean()),
        "median_lead_time_cancelled": float(df.loc[df.cancelled == 1, "lead_time"].median()),
        "median_lead_time_kept": float(df.loc[df.cancelled == 0, "lead_time"].median()),
        "by_split": {k: {"bookings": len(g), "cancellation_rate": float(g.cancelled.mean())}
                     for k, g in df.groupby("split")},
    }
    (config.RESULTS / "eda_overview.json").write_text(json.dumps(overview, indent=2) + "\n")
    for plot in (plot_class_balance, plot_lead_time, plot_rates, plot_time, plot_outliers, plot_correlation):
        plot(df)
    print(json.dumps(overview, indent=2))


if __name__ == "__main__":
    main()
