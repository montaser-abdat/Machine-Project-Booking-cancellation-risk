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
view = scaling.pivot(index=["model", "setting"], columns="version", values=["roc_auc", "min_cost_per_1000"]).reset_index()
view.columns = ["Model", "Setting", "ROC-AUC raw", "ROC-AUC scaled", "Lowest cost raw", "Lowest cost scaled"]
table(view, {c: "{:.3f}" if "AUC" in c else "{:.1f}" for c in view.columns[2:]})
st.write(f"Without scaling, lead time alone makes up {share.loc['raw', 'lead_time_share']:.1%} of the squared distance, because it runs to hundreds of days while other inputs are 0 or 1. "
         f"After scaling its share falls to {share.loc['scaled', 'lead_time_share']:.0%}. KNN and SVM rank bookings better with scaling, and the tree is unchanged.")

# ---------------------------------------------------------------- 2
st.header("2. All features, a selection, or PCA?")
st.markdown("**Question:** can fewer inputs do the same job? **Changed:** the inputs. **Fixed:** rows, tuned settings and seed. Selection and PCA are fitted inside the training pipeline.")
features = result("exp2_features.csv")
figure("exp2_features", "The number in brackets is the number of columns after encoding.")
table(features[["model", "features", "columns_used", "cv_cost_per_1000", "roc_auc", "cost_per_1000"]].rename(columns={
    "model": "Model", "features": "Inputs", "columns_used": "Columns", "cv_cost_per_1000": "CV cost per 1,000", "roc_auc": "Validation ROC-AUC",
    "cost_per_1000": "Validation cost per 1,000"}), {"CV cost per 1,000": "{:.1f}", "Validation ROC-AUC": "{:.3f}", "Validation cost per 1,000": "{:.1f}"})
pca = features[features["features"] == "PCA 95% variance"].iloc[0]
knn_all, knn_pca = features[features["model"].str.startswith("KNN")].set_index("features").loc[["All features", "PCA 80% variance"]].to_dict("records")
st.write(f"Keeping only the 10 to 30 strongest columns raised the cross-validated cost for both models. PCA kept 95% of the variance in {pca['columns_used']} columns instead of "
         f"{features.iloc[0]['columns_used']} with about the same cross-validated cost. For KNN it even ranked validation bookings better ({knn_pca['roc_auc']:.3f} against {knn_all['roc_auc']:.3f}), "
         "because fewer noisy dimensions make distances more meaningful. We kept all features: PCA gave no clear cross-validated gain, and its mixed columns cannot be explained to staff.")
st.subheader("What leakage would have looked like")
figure("exp2_leakage_demo", f"{chosen} with forbidden columns added. Demonstration only, never eligible for selection.")
demo = result("exp2_leakage_demo.csv")
st.write(f"Adding the late columns lifts ROC-AUC from {demo.iloc[0]['roc_auc']:.2f} to {demo.iloc[-1]['roc_auc']:.2f}. The number looks better and is worth less, because those values "
         "are not known when staff need the answer.")

# ---------------------------------------------------------------- 3
st.header("3. Tuning, underfitting and overfitting")
st.markdown("**Question:** how complex should each model be? **Changed:** one setting at a time. **Method:** learn from past months, score the next two months, three times.")
figure("exp3_curves", "Blue: bookings the model learned from. Orange: later months, with the spread of the three folds. Dashed: best cross-validated value.")
curves = result("exp3_curves.csv")
tree = curves[curves["model"] == "Decision Tree"]
first, peak, last = tree.iloc[0], tree.loc[tree["cv_auc"].idxmax()], tree.iloc[-1]
st.markdown(f"- **Underfitting:** a tree of depth {first['value']:.0f} is weak on both sides ({first['train_auc']:.2f} training, {first['cv_auc']:.2f} later months).\n"
            f"- **Good complexity:** depth {peak['value']:.0f} gives the best later-month score ({peak['cv_auc']:.2f}).\n"
            f"- **Overfitting:** depth {last['value']:.0f} is almost perfect on training ({last['train_auc']:.2f}) but falls to {last['cv_auc']:.2f} on later months.\n"
            "- Random Forest and Logistic Regression barely lose on later months when they become more complex, so they show little harmful overfitting here.")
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
st.write(f"The usual threshold costs more than doing nothing. The chosen one trades recall for precision. When days are resampled, the best threshold moves between {stable['threshold_low']:.2f} and "
         f"{stable['threshold_high']:.2f}, and the cost on days that were left out is about {stable['optimism_per_1000']:.0f} per 1,000 higher than on the days used to choose it.")
figure("exp4_score_groups", "Ten equal groups of validation bookings, ordered by score. These rates are shown on the assessment page.")
st.write("The rate rises only slowly through the first nine groups and jumps in the last one. The model separates a small high-risk group well and tells the other bookings apart poorly.")

# ---------------------------------------------------------------- 5
st.header("5. Robustness")
st.markdown("**Question:** what happens when the input is damaged or different? **Method:** copies of validation bookings, frozen thresholds, five random seeds.")
figure("exp5_robustness", "Cost when cells are blank, numbers are noisy, or the market segment is new.")
perturbed = result("exp5_perturbations.csv").query("model == @chosen")
table(perturbed[["scenario", "kind", "level", "roc_auc", "recall", "cost_per_1000"]].rename(columns={
    "scenario": "Change", "kind": "Type", "level": "Level", "roc_auc": "ROC-AUC", "recall": "Recall", "cost_per_1000": "Cost per 1,000"}),
    {"Level": "{:.2f}", "ROC-AUC": "{:.3f}", "Recall": "{:.3f}", "Cost per 1,000": "{:.1f}"})
worst = perturbed.loc[perturbed["cost_per_1000"].idxmax()]
st.write(f"Worst case: {worst['scenario'][0].lower() + worst['scenario'][1:]} (level {worst['level']:.2f}), with a cost of {worst['cost_per_1000']:.0f} against {perturbed.iloc[0]['cost_per_1000']:.0f} without damage.")
st.subheader("Moving to another hotel")
shift = result("exp5_hotel_shift.csv")
table(shift[["trained_on", "used_on", "bookings", "roc_auc", "precision", "recall", "cost_per_1000", "never_flag_cost_per_1000"]].rename(columns={
    "trained_on": "Learned from", "used_on": "Used at", "bookings": "Bookings", "roc_auc": "ROC-AUC", "precision": "Precision", "recall": "Recall",
    "cost_per_1000": "Cost per 1,000", "never_flag_cost_per_1000": "Never flag"}),
    {"Bookings": "{:,}", "ROC-AUC": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "Cost per 1,000": "{:.1f}", "Never flag": "{:.1f}"})
city_away = shift[(shift["trained_on"] == "City Hotel") & (shift["used_on"] == "Resort Hotel")].iloc[0]
st.write(f"A model that learned only from the city hotel costs {city_away['cost_per_1000']:.0f} at the resort, against {city_away['never_flag_cost_per_1000']:.0f} for never flagging. "
         "A new hotel should check the system with its own data before using it.")

# ---------------------------------------------------------------- interpretation
st.header("Which inputs matter?")
figure("permutation_importance", "One input is shuffled at a time. Long bars mean the model relied on that input.")
top = result("permutation_importance.csv")
st.write(f"The model relies most on {top.iloc[0]['feature'].replace('_', ' ')}, followed by {top.iloc[1]['feature'].replace('_', ' ')}. This describes the model, not the reasons why guests cancel. "
         "Related inputs, such as market segment and booking channel, can hide each other's importance.")

st.header("Where the model is wrong")
figure("error_subgroups", "Groups with fewer than 300 validation bookings are hidden.")
groups = result("error_subgroups.csv")
table(groups[groups["grouped_by"].isin(["hotel", "market_segment", "lead_time_group"])][["group", "bookings", "cancellation_rate", "flagged_share", "precision", "recall", "fp", "fn", "cost_per_1000"]].rename(columns={
    "group": "Group", "bookings": "Bookings", "cancellation_rate": "Cancelled", "flagged_share": "Flagged", "precision": "Precision", "recall": "Recall", "fp": "FP", "fn": "FN", "cost_per_1000": "Cost per 1,000"}),
    {"Bookings": "{:,}", "Cancelled": "{:.0%}", "Flagged": "{:.1%}", "Precision": "{:.2f}", "Recall": "{:.2f}", "FP": "{:,}", "FN": "{:,}", "Cost per 1,000": "{:.0f}"})
profile = result_json("error_profile.json")
missed = profile["false_negative"]
st.write(f"Missed cancellations are mostly ordinary bookings: {percent(missed['share_online_ta'])} came through online travel agencies, with a median lead time of {missed['median_lead_time']:.0f} days. "
         "They look like bookings that were kept, so the model cannot separate them with the information it has.")
st.subheader("Five anonymous examples")
cases = result("error_examples.csv")
cases["actual"], cases["flagged"] = cases["actual"].map({1: "Cancelled", 0: "Kept"}), cases["flagged"].map({1: "Yes", 0: "No"})
table(cases[["case", "score", "actual", "flagged", "hotel", "lead_time", "market_segment", "customer_type"]].rename(columns={
    "case": "Case", "score": "Score", "actual": "Outcome", "flagged": "Flagged", "hotel": "Hotel", "lead_time": "Lead time", "market_segment": "Segment", "customer_type": "Customer type"}), {"Score": "{:.2f}"})
