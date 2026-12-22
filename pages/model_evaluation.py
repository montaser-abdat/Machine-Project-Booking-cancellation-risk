import json

import pandas as pd
import streamlit as st

from src import config
from src.model_specs import dummy_policies
from src.ui import figure, final_test_done, percent, result, result_json, table

NAMES = {"model": "Model", "policy": "Policy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC",
         "average_precision": "Average precision", "accuracy": "Accuracy", "total_cost": "Decision cost", "cost_per_1000": "Cost per 1,000",
         "tp": "TP", "fp": "FP", "fn": "FN", "tn": "TN"}
FORMATS = {n: "{:.3f}" for n in ("Precision", "Recall", "F1", "ROC-AUC", "Average precision", "Accuracy")} | {
    "Decision cost": "{:,.0f}", "Cost per 1,000": "{:.1f}", "TP": "{:,}", "FP": "{:,}", "FN": "{:,}", "TN": "{:,}"}
COLUMNS = ["precision", "recall", "f1", "roc_auc", "average_precision", "accuracy", "total_cost", "cost_per_1000", "tp", "fp", "fn", "tn"]

choice = result_json("selection.json")
comparison = result("validation_comparison.csv")
chosen = choice["selected_model"]
final = comparison[(comparison["setting"] == "baseline") | ((comparison["setting"] == "tuned") & (comparison["threshold_rule"] == "cost-optimal"))]
final = final.sort_values("total_cost")
best, never = final[final["model"] == chosen].iloc[0], final[final["model"] == "Dummy: never flag"].iloc[0]

st.title("Model evaluation")
st.write("Class 1 means *cancelled*. A missed cancellation costs 1 unit and an unnecessary flag costs 2 units. These costs are assumptions chosen for this project, "
         "not amounts measured by the hotels.")

st.header("Validation results, July to December 2016")
shown = final[["model", *COLUMNS]].rename(columns=NAMES)
shown["Model"] = [f"{m} (selected)" if m == chosen else m for m in shown["Model"]]
table(shown, FORMATS)
st.caption("Tuned models at their cost-optimal threshold, sorted by decision cost. Average precision is the step-wise area under the precision-recall curve. "
           "Dummy policies have no score, so ranking metrics are not available. The thresholds were chosen on this same period, so these costs are slightly optimistic.")

st.subheader(f"Why {chosen} was selected")
top_auc = final.loc[final["roc_auc"].idxmax()]
top_accuracy = final.loc[final["accuracy"].idxmax()]
gaps = result("validation_cost_vs_selected.csv").set_index("policy")
runner = final[~final["model"].isin([chosen]) & ~final["model"].str.startswith("Dummy")].iloc[0]
gap = gaps.loc[runner["model"]]
st.markdown(
    f"- The rule was written before the comparison: lowest validation cost wins, and a simpler model wins if it is within {choice['tolerance']:.0%}.\n"
    f"- {chosen} has the lowest cost: **{best['total_cost']:,.0f}** against {never['total_cost']:,.0f} for never flagging anyone ({1 - best['total_cost'] / never['total_cost']:.0%} lower).\n"
    f"- It is not the best on every measure. {top_auc['model']} ranks bookings better overall (ROC-AUC {top_auc['roc_auc']:.3f} against {best['roc_auc']:.3f}).\n"
    f"- The runner-up is {runner['model']}, {gap['cost_difference_per_1000']:.1f} cost units per 1,000 bookings behind. The 95% interval of that difference is {gap['ci_low']:.1f} to {gap['ci_high']:.1f}"
    + (", which includes zero, so the two are **not clearly different**." if gap["ci_low"] <= 0 <= gap["ci_high"] else "."))

st.subheader("Where the saving comes from")
subsets = result("validation_subsets.csv")
view = subsets[subsets["policy"].isin([chosen, "Dummy: never flag"])].pivot(index="subset", columns="policy", values="cost_per_1000").reset_index()
view = view.merge(subsets[subsets["policy"] == chosen][["subset", "bookings", "recall"]], on="subset")
view["saving"] = 1 - view[chosen] / view["Dummy: never flag"]
table(view[["subset", "bookings", "Dummy: never flag", chosen, "saving", "recall"]].rename(columns={
    "subset": "Validation bookings", "bookings": "Bookings", "Dummy: never flag": "Never flag, cost per 1,000", chosen: f"{chosen}, cost per 1,000",
    "saving": "Saving", "recall": "Recall"}),
    {"Bookings": "{:,}", "Never flag, cost per 1,000": "{:.1f}", f"{chosen}, cost per 1,000": "{:.1f}", "Saving": "{:.1%}", "Recall": "{:.3f}"})
blocks = result_json("error_profile.json")["flagged_blocks"]
st.warning(f"Almost the whole saving comes from large blocks of identical group or tour-operator bookings made long in advance. The {blocks['flagged_rows']:,} flagged rows are only "
           f"{blocks['distinct_blocks']:,} different reservations. For bookings created after the training period, and when each block is counted once, the model is hardly better than never flagging.",
           icon=":material/priority_high:")

st.header("Confusion matrices")
figure("exp4_confusion", "Validation bookings. Left: the usual SVM threshold of 0. Middle: the selected threshold. Right: doing nothing.")
st.header("Ranking curves")
figure("exp4_ranking", "Validation ROC and precision-recall curves of the five tuned models. Dashed: random ranking.")

st.header("Final test results, January to August 2017")
if final_test_done():
    tests = config.FINAL_TEST_DIR.relative_to(config.RESULTS)
    outcome = result(f"{tests}/results.csv")
    table(outcome[["policy", *COLUMNS]].rename(columns=NAMES), FORMATS)
    model_row, idle = outcome.iloc[0], outcome[outcome["policy"] == "Dummy: never flag"].iloc[0]
    change = 1 - model_row["total_cost"] / idle["total_cost"]
    interval = result(f"{tests}/intervals.csv").set_index("policy").loc[chosen]
    st.write(f"The frozen model was evaluated once. Its decision cost was {abs(change):.1%} {'lower' if change >= 0 else 'higher'} than never flagging "
             f"(difference {interval['cost_difference_per_1000']:.1f} per 1,000 bookings, 95% interval {interval['ci_low']:.1f} to {interval['ci_high']:.1f}).")
    figure("final_test", "Final test, frozen model and threshold.")
    st.write("By subset:")
    table(result(f"{tests}/subsets.csv")[["subset", "policy", "bookings", "cancellation_rate", "precision", "recall", "cost_per_1000"]].rename(
        columns=NAMES | {"subset": "Subset", "bookings": "Bookings", "cancellation_rate": "Cancelled"}), FORMATS | {"Bookings": "{:,}", "Cancelled": "{:.1%}"})
else:
    st.info("The final test has not been run yet. It runs once, after the model is frozen.", icon=":material/lock:")
st.caption("An earlier version of this project already looked at 2017 results. This period is therefore a re-isolated holdout, not data that nobody has ever seen.")

st.header("NumPy KNN checked against scikit-learn")
knn = result("knn_verification.csv")
table(knn[["k", "queries", "agreement", "disagreements", "disagreements_with_border_tie", "agreement_without_border_tie", "numpy_seconds", "sklearn_seconds"]].rename(columns={
    "k": "K", "queries": "Bookings checked", "agreement": "Agreement", "disagreements": "Different answers", "disagreements_with_border_tie": "of which distance ties",
    "agreement_without_border_tie": "Agreement without ties", "numpy_seconds": "NumPy seconds", "sklearn_seconds": "scikit-learn seconds"}),
    {"Bookings checked": "{:,}", "Agreement": "{:.2%}", "Agreement without ties": "{:.2%}", "NumPy seconds": "{:.1f}", "scikit-learn seconds": "{:.1f}"})
st.write("Every different answer happens where several training bookings are exactly as far away as the K-th neighbour. Which of them counts as 'nearest' is then arbitrary.")
