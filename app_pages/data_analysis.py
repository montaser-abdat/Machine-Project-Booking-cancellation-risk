import pandas as pd
import streamlit as st

from src import config
from src.ui import figure, percent, result, result_json, table

overview, audit = result_json("eda_overview.json"), result_json("dataset_audit.json")
duplicates, timing = audit["duplicates"], audit["label_timing"]
rates = result("eda_rates.csv").set_index(["feature", "value"])["cancellation_rate"]

st.title("Data analysis")
st.write("Hotel Booking Demand dataset by Antonio, de Almeida and Nunes (2019): real bookings from one city hotel and one resort hotel in Portugal. "
         "This page uses **development data only**, arrivals from July 2015 to December 2016. The 2017 bookings are not analysed here.")
a, b, c, d = st.columns(4)
a.metric("Development bookings", f"{overview['bookings']:,}")
b.metric("Cancelled", percent(overview["cancellation_rate"]))
c.metric("Input features", overview["input_features"])
d.metric("Hotels", 2)

st.header("Cancellations by period and hotel")
figure("eda_class_balance", "Bookings after cleaning. No-shows count as cancelled.")
st.write(f"About {percent(overview['cancellation_rate'])} of bookings are cancelled. The classes are moderately imbalanced, so accuracy alone would be misleading: "
         f"a system that never flags anything is already {percent(1 - overview['cancellation_rate'])} accurate.")

st.header("What relates to cancellation")
figure("eda_lead_time", "Lead time is the number of days between booking and arrival.")
st.write(f"**Shown by the data:** cancelled bookings were made earlier (median {overview['median_lead_time_cancelled']:.0f} days before arrival, against "
         f"{overview['median_lead_time_kept']:.0f}). **Not shown:** that booking early causes a cancellation. Large groups also book far ahead.")
figure("eda_rates", "Groups with fewer than 100 bookings are hidden. n is the number of bookings.")
st.write(f"**Shown by the data:** group bookings were cancelled far more often ({percent(rates['market_segment', 'Groups'])}) than direct bookings "
         f"({percent(rates['market_segment', 'Direct'])}). **Not shown:** why. The data holds no reasons for cancelling.")
figure("eda_correlation", "Spearman correlation. Values near 0 mean no monotonic relation.")
st.write("Lead time has the strongest single relation with cancellation, and it is still moderate. Correlation is not causation.")

st.header("Time")
figure("eda_time", "The dashed line separates training from validation.")
st.write(f"Of the validation bookings, {timing['validation_rows_created_after_cutoff']:,} were created after the training period ended. Only these are used to compare models.")
st.write("Volumes and cancellation rates move from month to month. That is why the models are always tested on later months than the ones they learned from.")
table(pd.DataFrame([
    ["Training", "July 2015 to June 2016", f"{overview['by_split']['train']['bookings']:,}", percent(overview["by_split"]["train"]["cancellation_rate"])],
    ["Validation", "July to December 2016", f"{overview['by_split']['validation']['bookings']:,}", percent(overview["by_split"]["validation"]["cancellation_rate"])],
    ["Final test", "January to August 2017", "Sealed until the final evaluation", "Not shown here"],
], columns=["Period", "Arrivals", "Bookings", "Cancelled"]))

st.header("Missing values and cleaning")
table(result("cleaning_summary.csv").rename(columns={"step": "Step", "rows": "Rows"}), {"Rows": "{:,}"})
st.write("Most 'NULL' values are not missing. They mean that no travel agent or company was involved, so they become a yes/no input.")

st.header("Unusual values")
figure("eda_outliers", "Boxes show the middle half of the bookings. Dots lie beyond 1.5 times the interquartile range.")
numbers = result("eda_numeric_summary.csv")
table(numbers[["feature", "median", "mean", "min", "max", "iqr_upper_fence", "outside_iqr_share", "missing"]].rename(columns={
    "feature": "Feature", "median": "Median", "mean": "Mean", "min": "Min", "max": "Max", "iqr_upper_fence": "IQR upper limit",
    "outside_iqr_share": "Outside IQR limits", "missing": "Missing"}),
    {"Mean": "{:.2f}", "Outside IQR limits": "{:.1%}", "Median": "{:.0f}", "Min": "{:.0f}", "Max": "{:.0f}", "IQR upper limit": "{:.0f}"})
st.write("Long stays, large parties and very early bookings are rare but possible, so they stay. Only bookings without any guest are removed.")

st.header("Repeated rows")
st.write(f"{duplicates['exact_raw_repeats_beyond_first']:,} development rows repeat another row exactly, and the largest identical block has "
         f"{duplicates['largest_identical_block']} rows. {percent(duplicates['share_of_exact_repeats_in_groups_or_offline_agents'])} of the repeated rows are group or tour-operator bookings, "
         f"against {percent(duplicates['share_of_all_rows_in_groups_or_offline_agents'])} of all rows. They look like many rooms booked together, and the dataset has no booking number, "
         "so they are kept. The Model Evaluation page shows how the result changes when each block is counted once.")

st.header("Columns that were left out")
table(pd.DataFrame(config.EXCLUDED_COLUMNS.items(), columns=["Column", "Reason"]))
leak = result("leakage_audit.csv")
table(leak[["group", "bookings", "cancellation_rate"]].rename(columns={"group": "Group", "bookings": "Bookings", "cancellation_rate": "Cancelled"}),
      {"Bookings": "{:,}", "Cancelled": "{:.1%}"})
st.write("Rates close to 0% or 100% are a warning sign: the column was probably written after the outcome was known.")
