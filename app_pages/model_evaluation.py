import pandas as pd
import streamlit as st

from src import config
from src.ui import figure, final_test_done, percent, result, result_json, table

NAMES = {"model": "Model", "policy": "Policy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC",
         "average_precision": "Average precision", "accuracy": "Accuracy", "total_cost": "Decision cost", "cost_per_1000": "Cost per 1,000",
         "tp": "TP", "fp": "FP", "fn": "FN", "tn": "TN"}
FORMATS = {n: "{:.3f}" for n in ("Precision", "Recall", "F1", "ROC-AUC", "Average precision", "Accuracy")} | {
    "Decision cost": "{:,.0f}", "Cost per 1,000": "{:.1f}", "TP": "{:,}", "FP": "{:,}", "FN": "{:,}", "TN": "{:,}"}
COLUMNS = ["precision", "recall", "f1", "roc_auc", "average_precision", "accuracy", "total_cost", "cost_per_1000"]
COUNTS = ["tp", "fp", "fn", "tn"]

choice = result_json("selection.json")
comparison = result("validation_comparison.csv")
chosen = choice["selected_model"]
final = comparison[(comparison["setting"] == "baseline") | ((comparison["setting"] == "tuned") & (comparison["threshold_rule"] == "cost-optimal"))]
final = final.sort_values("total_cost")
best, never = final[final["model"] == chosen].iloc[0], final[final["model"] == "Dummy: never flag"].iloc[0]

st.title("Model evaluation")
st.write("Class 1 means *cancelled*. A missed cancellation costs 1 unit and an unnecessary flag costs 2 units. These costs are assumptions chosen for this project, "
         "not amounts measured by the hotels.")

st.header("Validation results")
st.write(f"{int(best['tp'] + best['fp'] + best['fn'] + best['tn']):,} bookings that were **created after the training period ended** (30 June 2016) and arrived by December 2016. "
         "These are the bookings a hotel could really have checked with this model.")
shown = final[["model", *COLUMNS]].rename(columns=NAMES)
shown["Model"] = [f"{m} (selected)" if m == chosen else m for m in shown["Model"]]
table(shown, FORMATS)
st.caption("Tuned models at their cost-optimal threshold, sorted by decision cost. Average precision is the step-wise area under the precision-recall curve. "
           "Dummy policies have no score, so ranking metrics are not available.")
st.markdown("**Correct and wrong decisions behind these numbers**")
counts = final[["model", *COUNTS]].rename(columns=NAMES | {"tp": "Cancelled, flagged (TP)", "fp": "Kept, flagged (FP)", "fn": "Cancelled, not flagged (FN)", "tn": "Kept, not flagged (TN)"})
table(counts, {c: "{:,}" for c in counts.columns[1:]})

saving = 1 - best["total_cost"] / never["total_cost"]
groups = result("score_groups.csv")
st.warning(f"**No model is meaningfully cheaper than never flagging.** The selected model saves {saving:.1%}. With these costs a flag only pays off when more than two out of three flagged bookings are cancelled, "
           f"and even in the riskiest tenth of bookings only {groups.iloc[-1]['observed_rate']:.0%} were. The model is useful for **ranking** bookings, not for cutting this assumed cost.", icon=":material/priority_high:")

st.subheader(f"Why {chosen} was selected")
ranking = choice["cv_average_precision"]
st.markdown(
    f"- Lowest validation cost comes first. All models within {choice['tolerance']:.0%} of the lowest cost count as tied: {', '.join(choice['within_tolerance'])}.\n"
    f"- The tie is decided by average precision in cross-validation inside the training year, which does not use validation bookings. {chosen} is best there ({ranking[chosen]:.3f}, next {sorted(ranking.values())[-2]:.3f}).\n"
    f"- It also ranks the later validation bookings best by ROC-AUC ({best['roc_auc']:.3f}).\n"
    "- Accuracy played no role. Never flagging has almost the same accuracy.")

st.subheader("The same model on different groups of bookings")
cohorts = result("validation_cohorts.csv").query("model == @chosen")
table(cohorts[["cohort", "bookings", "cancellation_rate", "roc_auc", "average_precision", "precision", "recall", "cost_per_1000", "never_flag_cost_per_1000"]].rename(columns=NAMES | {
    "cohort": "Validation bookings", "bookings": "Bookings", "cancellation_rate": "Cancelled", "never_flag_cost_per_1000": "Never flag"}),
    {k: v for k, v in FORMATS.items() if k in ("Precision", "Recall", "ROC-AUC", "Average precision", "Cost per 1,000")} | {"Bookings": "{:,}", "Cancelled": "{:.0%}", "Never flag": "{:.1f}"})
st.write("Bookings that were already cancelled before the training period ended look like an easy win, but nobody could have used the model for them. An earlier version of this project counted them "
         "and reported a saving of 21.5%. The audit removed that error. Bookings that were still open at the cutoff had already survived for months, so the model overestimates their risk.")

st.header("Confusion matrices")
figure("exp4_confusion", "Validation bookings. Left: the usual threshold of 0.5. Middle: the selected threshold. Right: doing nothing.")
st.header("Ranking curves")
figure("exp4_ranking", "Validation ROC and precision-recall curves of the five tuned models. Dashed: random ranking.")

st.header("Final test results, January to August 2017")
if final_test_done():
    tests = config.FINAL_TEST_DIR.relative_to(config.RESULTS)
    outcome = result(f"{tests}/results.csv")
    table(outcome[["policy", *COLUMNS]].rename(columns=NAMES), FORMATS)
    table(outcome[["policy", *COUNTS]].rename(columns=NAMES), FORMATS)
    model_row, idle = outcome.iloc[0], outcome[outcome["policy"] == "Dummy: never flag"].iloc[0]
    change = 1 - model_row["total_cost"] / idle["total_cost"]
    interval = result(f"{tests}/intervals.csv").set_index("policy").loc[chosen]
    st.write(f"The frozen model was evaluated once. Its decision cost was {abs(change):.1%} {'lower' if change >= 0 else 'higher'} than never flagging "
             f"(difference {interval['cost_difference_per_1000']:.1f} per 1,000 bookings, 95% interval {interval['ci_low']:.1f} to {interval['ci_high']:.1f}).")
    figure("final_test", "Final test, frozen model and threshold.")
    st.write("The table above covers bookings created after 31 December 2016, when both the model and its threshold existed. Other groups:")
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
