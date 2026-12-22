import pandas as pd
import streamlit as st

from src.ui import figure, percent, result, result_json, table

chosen = result_json("selection.json")["selected_model"]
st.title("Experiments and explainability")
st.write("Each experiment changes one thing and keeps the rest fixed. All results come from validation bookings or from cross-validation inside the training year. "
         "ROC-AUC measures ranking (0.5 is random, 1 is perfect). Lower cost is better.")

# ---------------------------------------------------------------- 1
st.header("1. Does scaling matter?")
scaling, share = result("exp1_scaling.csv"), result("exp1_distance_share.csv").set_index("version")
st.markdown("**Question:** do distance-based models need features on a similar scale? **Changed:** scaling on or off. **Fixed:** rows, features, settings and seed.")
figure("exp1_scaling", "SVM uses the same 10,000 training rows in both versions. The decision tree is a control that should not react.")
view = scaling.pivot(index=["model", "setting"], columns="version", values=["cv_roc_auc", "roc_auc"]).reset_index()
view.columns = ["Model", "Setting", "CV ROC-AUC raw", "CV ROC-AUC scaled", "Validation ROC-AUC raw", "Validation ROC-AUC scaled"]
table(view, {c: "{:.3f}" for c in view.columns[2:]})
lead_only = result("exp1_lead_time_only.csv").iloc[0]["roc_auc"]
knn_rows = scaling[scaling["setting"] == "k=51"].set_index("version")["roc_auc"]
st.write(f"Without scaling, lead time alone makes up {share.loc['raw', 'lead_time_share']:.1%} of the squared distance, because it runs to hundreds of days while other inputs are 0 or 1. "
         f"After scaling its share falls to {share.loc['scaled', 'lead_time_share']:.0%}. The decision tree does not react, as expected.")
svm_rows = scaling[scaling["model"].str.startswith("SVM")].set_index("version")
st.write(f"**The usual expectation was not confirmed.** Unscaled KNN ranks better, both in cross-validation and on validation (K = 51: {knn_rows['raw']:.3f} against {knn_rows['scaled']:.3f}). "
         f"SVM gains from scaling in cross-validation ({svm_rows.loc['raw', 'cv_roc_auc']:.3f} to {svm_rows.loc['scaled', 'cv_roc_auc']:.3f}) but not on the later bookings. "
         f"A likely reason is that lead time is by far the strongest input: unscaled KNN first matches on lead time and uses the rest to break ties, while scaling gives many weak inputs the same weight. A KNN that sees only lead time reaches {lead_only:.3f}. "
         "We still scale the final KNN and SVM, because otherwise the unit of measurement (days) decides which input counts.")

# ---------------------------------------------------------------- 2
st.header("2. All features, a selection, or PCA?")
st.markdown("**Question:** can fewer inputs do the same job? **Changed:** the inputs. **Fixed:** rows, tuned settings and seed. Selection and PCA are fitted inside the training pipeline.")
features = result("exp2_features.csv")
figure("exp2_features", "The number in brackets is the number of columns after encoding.")
table(features[["model", "features", "columns_used", "cv_average_precision", "roc_auc", "cost_per_1000"]].rename(columns={
    "model": "Model", "features": "Inputs", "columns_used": "Columns", "cv_average_precision": "CV average precision", "roc_auc": "Validation ROC-AUC",
    "cost_per_1000": "Validation cost per 1,000"}), {"CV average precision": "{:.3f}", "Validation ROC-AUC": "{:.3f}", "Validation cost per 1,000": "{:.1f}"})
by = features.set_index(["model", "features"])
st.write(f"The differences are small. For Logistic Regression, 20 selected columns rank as well as all {features.iloc[0]['columns_used']} ({by.loc[('Logistic Regression', 'Best 20 columns'), 'roc_auc']:.3f} against "
         f"{by.loc[('Logistic Regression', 'All features'), 'roc_auc']:.3f}). For KNN, PCA with {by.loc[('KNN (NumPy)', 'PCA 80% variance'), 'columns_used']} components ranks better ({by.loc[('KNN (NumPy)', 'PCA 80% variance'), 'roc_auc']:.3f} against "
         f"{by.loc[('KNN (NumPy)', 'All features'), 'roc_auc']:.3f}), because fewer noisy dimensions make distances more meaningful. PCA columns are mixtures that staff cannot interpret, and the selected Random Forest does not need fewer columns, "
         "so all approved features were kept.")
st.subheader("What leakage would have looked like")
figure("exp2_leakage_demo", f"{chosen} with forbidden columns added. Demonstration only, never eligible for selection.")
demo = result("exp2_leakage_demo.csv")
st.write(f"Adding the late columns lifts ROC-AUC from {demo.iloc[0]['roc_auc']:.2f} to {demo.iloc[-1]['roc_auc']:.2f}. The number looks better and is worth less, because those values "
         "are not known when staff need the answer.")

# ---------------------------------------------------------------- 3
st.header("3. Tuning, underfitting and overfitting")
st.markdown("**Question:** how complex should each model be? **Changed:** one setting at a time. **Method:** learn from arrivals up to a cutoff, score the bookings created after it, three times.")
figure("exp3_curves", "Blue: bookings the model learned from. Orange: later bookings, with the spread of the three folds. Dashed: best cross-validated value.")
curves = result("exp3_curves.csv")
tree = curves[curves["model"] == "Decision Tree"]
first, peak, last = tree.iloc[0], tree.loc[tree["cv_auc"].idxmax()], tree.iloc[-1]
st.markdown(f"- **Underfitting:** a tree of depth {first['value']:.0f} is weak on both sides ({first['train_auc']:.2f} training, {first['cv_auc']:.2f} later months).\n"
            f"- **Good complexity:** depth {peak['value']:.0f} gives the best later-month score ({peak['cv_auc']:.2f}).\n"
            f"- **Overfitting:** depth {last['value']:.0f} is almost perfect on training ({last['train_auc']:.2f}) but falls to {last['cv_auc']:.2f} on later months.\n"
            "- Random Forest and Logistic Regression lose much less than the single tree when they become more complex.")
table(result("exp3_default_vs_tuned.csv")[["model", "setting", "train_roc_auc", "roc_auc", "cost_per_1000"]].rename(columns={
    "model": "Model", "setting": "Settings", "train_roc_auc": "Training ROC-AUC", "roc_auc": "Validation ROC-AUC", "cost_per_1000": "Validation cost per 1,000"}),
    {"Training ROC-AUC": "{:.3f}", "Validation ROC-AUC": "{:.3f}", "Validation cost per 1,000": "{:.1f}"})

# ---------------------------------------------------------------- 4
st.header("4. Decision threshold")
st.markdown("**Question:** from which score should staff be asked to look? **Changed:** the threshold only. **Fixed:** the fitted model.")
figure("exp4_threshold", f"{chosen} on validation bookings. Dashed line on the right: chosen threshold.")
choices, stable = result("exp4_thresholds.csv"), result("exp4_threshold_stability.csv").iloc[0]
table(choices[["policy", "precision", "recall", "f1", "tp", "fp", "fn", "tn", "cost_per_1000"]].rename(columns={
    "policy": "Policy", "precision": "Precision", "recall": "Recall", "f1": "F1", "tp": "TP", "fp": "FP", "fn": "FN", "tn": "TN", "cost_per_1000": "Cost per 1,000"}),
    {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "Cost per 1,000": "{:.1f}", **{c: "{:,}" for c in ("TP", "FP", "FN", "TN")}})
st.write(f"The usual threshold costs more than doing nothing. The chosen one flags only a handful of bookings. When days are resampled, the best threshold moves between {stable['threshold_low']:.2f} and "
         f"{stable['threshold_high']:.2f}, and the cost on days that were left out is about {stable['optimism_per_1000']:.0f} per 1,000 higher than on the days used to choose it.")
levels = result("score_groups.csv")
figure("exp4_score_groups", "Ten equal groups of validation bookings, ordered by score. These rates are shown on the assessment page.")
st.write(f"The observed rate rises steadily from {levels.iloc[0]['observed_rate']:.0%} to {levels.iloc[-1]['observed_rate']:.0%}, so the score orders bookings sensibly. No group reaches the 67% that a flag needs to pay off under the assumed costs.")

st.subheader("What if a flag were cheaper?")
ratios = result_json("../audit/cost_ratio_view.json")
table(pd.DataFrame(ratios), {"Saving": "{:.1%}", "Bookings flagged": "{:.1%}"})
st.write("Sensitivity check only. The project keeps the first row as its assumption. If the hotel considers a missed cancellation worse than an unnecessary reminder, the same model becomes useful.")

# ---------------------------------------------------------------- 5
st.header("5. Robustness")
st.markdown("**Question:** what happens when the input is damaged or different? **Method:** copies of validation bookings, frozen thresholds, five random seeds.")
figure("exp5_robustness", "Ranking quality when cells are blank, numbers are noisy, or the market segment is new.")
perturbed = result("exp5_perturbations.csv").query("model == @chosen")
table(perturbed[["scenario", "kind", "level", "roc_auc", "recall", "cost_per_1000"]].rename(columns={
    "scenario": "Change", "kind": "Type", "level": "Level", "roc_auc": "ROC-AUC", "recall": "Recall", "cost_per_1000": "Cost per 1,000"}),
    {"Level": "{:.2f}", "ROC-AUC": "{:.3f}", "Recall": "{:.3f}", "Cost per 1,000": "{:.1f}"})
worst = perturbed.loc[perturbed["roc_auc"].idxmin()]
st.write(f"The cost hardly moves because few bookings are flagged, so ranking quality is the useful measure. Worst case: {worst['scenario'][0].lower() + worst['scenario'][1:]} (level {worst['level']:.2f}), "
         f"with ROC-AUC {worst['roc_auc']:.2f} against {perturbed.iloc[0]['roc_auc']:.2f} without damage.")
st.subheader("Moving to another hotel")
shift = result("exp5_hotel_shift.csv")
table(shift[["trained_on", "used_on", "bookings", "roc_auc", "precision", "recall", "cost_per_1000", "never_flag_cost_per_1000"]].rename(columns={
    "trained_on": "Learned from", "used_on": "Used at", "bookings": "Bookings", "roc_auc": "ROC-AUC", "precision": "Precision", "recall": "Recall",
    "cost_per_1000": "Cost per 1,000", "never_flag_cost_per_1000": "Never flag"}),
    {"Bookings": "{:,}", "ROC-AUC": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "Cost per 1,000": "{:.1f}", "Never flag": "{:.1f}"})
away = shift.set_index(["trained_on", "used_on"])["roc_auc"]
st.write(f"A model that learned only from the city hotel reaches ROC-AUC {away['City Hotel', 'Resort Hotel']:.2f} at the resort, where the resort's own model reaches {away['Resort Hotel', 'Resort Hotel']:.2f}. "
         "A new hotel should check the system with its own data before using it.")

# ---------------------------------------------------------------- interpretation
st.header("Which inputs matter?")
figure("permutation_importance", "One input is shuffled at a time. Long bars mean the model relied on that input.")
top = result("permutation_importance.csv")
st.write(f"The model relies most on {top.iloc[0]['feature'].replace('_', ' ')}, followed by {top.iloc[1]['feature'].replace('_', ' ')}. This describes the model, not the reasons why guests cancel. "
         "Related inputs, such as market segment and booking channel, can hide each other's importance.")

st.header("Where the model is wrong")
st.write("The review threshold flags almost nobody, so errors are studied on the riskiest tenth of validation bookings.")
figure("error_subgroups", "Groups with fewer than 300 validation bookings are hidden. n is the number of bookings.")
groups = result("error_subgroups.csv")
table(groups[["group", "bookings", "cancellation_rate", "roc_auc", "share_in_riskiest_tenth", "precision_riskiest_tenth", "recall_riskiest_tenth"]][groups["grouped_by"] != "is_repeated_guest"].rename(columns={
    "group": "Group", "bookings": "Bookings", "cancellation_rate": "Cancelled", "roc_auc": "ROC-AUC", "share_in_riskiest_tenth": "In riskiest tenth",
    "precision_riskiest_tenth": "Precision there", "recall_riskiest_tenth": "Recall there"}),
    {"Bookings": "{:,}", "Cancelled": "{:.0%}", "ROC-AUC": "{:.2f}", "In riskiest tenth": "{:.1%}", "Precision there": "{:.2f}", "Recall there": "{:.2f}"})
profile = result_json("error_profile.json")
kept, missed = profile["high_score_kept"], profile["low_score_cancelled"]
st.markdown(f"- **High score but kept** ({kept['bookings']:,}): {percent(kept['share_online_ta'])} are online bookings, with a median lead time of {kept['median_lead_time']:.0f} days. They look the same as cancelled ones.\n"
            f"- **Low score but cancelled** ({missed['bookings']:,}): {percent(missed['share_online_ta'])} are online bookings, median lead time {missed['median_lead_time']:.0f} days. Nothing in the request separates them from bookings that were kept.")
st.subheader("Five anonymous examples")
cases = result("error_examples.csv")
cases["actual"], cases["flagged"] = cases["actual"].map({1: "Cancelled", 0: "Kept"}), cases["flagged"].map({1: "Yes", 0: "No"})
table(cases[["case", "score", "actual", "flagged", "hotel", "lead_time", "market_segment"]].rename(columns={
    "case": "Case", "score": "Score", "actual": "Outcome", "flagged": "Flagged", "hotel": "Hotel", "lead_time": "Lead time", "market_segment": "Segment"}), {"Score": "{:.2f}"})
