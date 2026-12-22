"""Build reports/BookingGuard_Report.docx. Every number is read from reports/results/.

    python scripts/build_report.py
The PDF is exported from the .docx with Word (Save as PDF) or LibreOffice.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config                               # noqa: E402

R = config.RESULTS
FONT, INK, TEAL = "Calibri", RGBColor(0x1D, 0x2B, 0x36), RGBColor(0x1F, 0x5E, 0x63)


def csv(name):
    return pd.read_csv(R / name)


def js(name):
    return json.loads((R / name).read_text())


doc = Document()
section = doc.sections[0]
section.page_width, section.page_height = Cm(21), Cm(29.7)
section.left_margin = section.right_margin = Cm(2.1)
section.top_margin = section.bottom_margin = Cm(1.9)
counters = {"Figure": 0, "Table": 0}


def set_font(style, size, bold=False, color=INK, before=0, after=6, keep=False):
    s = doc.styles[style]
    s.font.name, s.font.size, s.font.bold, s.font.italic, s.font.color.rgb = FONT, Pt(size), bold, False, color
    fonts = s.element.get_or_add_rPr().get_or_add_rFonts()
    for attribute in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attribute), FONT)
    for attribute in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(attribute), None)
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
    s.paragraph_format.keep_with_next = keep


set_font("Normal", 11, after=5)
doc.styles["Normal"].paragraph_format.line_spacing = 1.04
set_font("Title", 21, True, TEAL, after=2)
set_font("Heading 1", 14, True, TEAL, before=11, after=3, keep=True)
set_font("Heading 2", 11.5, True, INK, before=7, after=2, keep=True)
set_font("Caption", 9.5, False, RGBColor(0x4A, 0x58, 0x62), after=8)
set_font("List Bullet", 11, after=2)


def text(content, style=None):
    """**bold** and *italic* are supported."""
    p = doc.add_paragraph(style=style)
    for i, part in enumerate(content.split("**")):
        for j, piece in enumerate(part.split("*")):
            if piece:
                run = p.add_run(piece)
                run.bold, run.italic = (i % 2 == 1) or None, (j % 2 == 1) or None
    return p


def bullets(*items):
    for item in items:
        text(item, "List Bullet")


def caption(kind, content, keep_next=False):
    counters[kind] += 1
    p = text(f"**{kind} {counters[kind]}.** {content}", "Caption")
    p.paragraph_format.keep_with_next = keep_next


def figure(name, content, width=15.2):
    p = doc.add_paragraph()
    p.alignment, p.paragraph_format.keep_with_next, p.paragraph_format.space_after = WD_ALIGN_PARAGRAPH.CENTER, True, Pt(2)
    p.add_run().add_picture(str(config.FIGURES / f"{name}.png"), width=Cm(width))
    p._p.xpath(".//wp:docPr")[0].set("descr", content.replace("*", ""))
    caption("Figure", content)


def table(header, rows, content, widths, size=9.5, bold_row=None):
    caption("Table", content, keep_next=True)
    t = doc.add_table(rows=0, cols=len(header))
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    for r, values in enumerate([header, *rows]):
        row = t.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if r == 0:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for c, value in enumerate(values):
            cell = row.cells[c]
            cell.width = Cm(widths[c])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after, p.paragraph_format.space_before = Pt(1.5), Pt(1.5)
            p.paragraph_format.keep_with_next = r < len(rows)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 or not str(value)[:1].isdigit() and r > 0 and len(str(value)) > 12 else WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(str(value))
            run.font.size, run.bold = Pt(size), (r == 0 or r - 1 == bold_row) or None
            borders = OxmlElement("w:tcBorders")
            line = OxmlElement("w:bottom")
            for key, v in (("val", "single"), ("sz", "8" if r == 0 else "4"), ("color", "1F5E63" if r == 0 else "D9D4C8")):
                line.set(qn(f"w:{key}"), v)
            borders.append(line)
            cell._tc.get_or_add_tcPr().append(borders)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


# ------------------------------------------------------------------ load results
choice, audit, overview = js("selection.json"), js("dataset_audit.json"), js("eda_overview.json")
frozen = json.loads((config.ARTIFACTS / "frozen_config.json").read_text())
name, dup, timing = choice["selected_model"], audit["duplicates"], audit["label_timing"]
val = csv("validation_comparison.csv")
tuned = val[(val.setting == "tuned") & (val.threshold_rule == "cost-optimal")].sort_values("total_cost")
best = tuned[tuned.model == name].iloc[0]
second = tuned[tuned.model != name].iloc[0]
never = val[val.model == "Dummy: never flag"].iloc[0]
versus = csv("validation_cost_vs_selected.csv").set_index("policy")
interval = csv("validation_cost_intervals.csv").set_index("policy").loc[name]
subset = csv("validation_subsets.csv").set_index(["subset", "policy"])
leak = csv("leakage_audit.csv").set_index("group")["cancellation_rate"]
profile = js("error_profile.json")
blocks = profile["flagged_blocks"]
recent = csv("exp4_prospective_ranking.csv").set_index("model").loc[name]
final_dir = config.FINAL_TEST_DIR
final, final_subset = pd.read_csv(final_dir / "results.csv"), pd.read_csv(final_dir / "subsets.csv").set_index(["subset", "policy"])
final_ci = pd.read_csv(final_dir / "intervals.csv").set_index("policy").loc[name]
lock = json.loads((final_dir / "EVALUATION_LOCK.json").read_text())
model_test, never_test = final[final.policy == name].iloc[0], final[final.policy == "Dummy: never flag"].iloc[0]
saving_validation = 1 - best.total_cost / never.total_cost
saving_test = 1 - model_test.total_cost / never_test.total_cost
PROSPECTIVE, ONCE = "Prospective: created after 30 June 2016", "Identical rows counted once"


def direction(saving):
    return f"{abs(saving):.1%} {'below' if saving >= 0 else 'above'}"


# ------------------------------------------------------------------ title
doc.add_paragraph("BookingGuard", style="Title")
text("**Hotel Booking Cancellation Risk: A Machine Learning Decision Support System**")
text("Montaser Abdat. Data Mining & Machine Learning, Computer Engineering, An-Najah National University. December 2026")

doc.add_heading("Abstract", 1)
text(f"BookingGuard recommends which hotel reservations staff should review because they resemble bookings that were cancelled. We use the public Hotel Booking Demand data, split by arrival "
     f"date, and only 16 inputs that belong to the booking request. Five classifiers and dummy policies are compared by a decision cost in which an unnecessary flag costs twice as much as a "
     f"missed cancellation. On validation, {name} has the lowest cost, {saving_validation:.0%} below never flagging anyone. On the final 2017 holdout its cost is {direction(saving_test)} the same policy. "
     f"The validation saving comes almost entirely from large blocks of identical group bookings. For individual bookings the model gives almost no saving, which is the main limitation of the system.")

doc.add_heading("1. Problem, decision and cost", 1)
text("A cancelled reservation can leave a room empty, but contacting every guest wastes time and can annoy people who intend to come. The users are receptionists, hotel managers and revenue managers. "
     "The decision is whether a reservation deserves an extra check, such as a reminder or a manual review. The system never cancels, charges or overbooks.")
text("The task is supervised binary classification with class 1 = cancelled (no-shows included). A missed cancellation (false negative) costs 1 unit and an unnecessary flag (false positive) costs 2 units:")
p = text("**Total cost = FN + 2 × FP**"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
text("We assume the flag is worse because it disturbs a guest who would have arrived, while a missed cancellation is a loss the hotel already faces today. These are illustrative values, not measured "
     "amounts. With a perfectly calibrated probability they would mean flagging only above 2/3.")

doc.add_heading("2. Data", 1)
text(f"The dataset [1] describes real bookings of a city hotel and a resort hotel in Portugal with arrivals from July 2015 to August 2017 (119,390 rows). Exploration used development data only: "
     f"{overview['bookings']:,} bookings after cleaning, of which {overview['cancellation_rate']:.1%} were cancelled. A system that never flags is therefore already {1 - overview['cancellation_rate']:.0%} accurate, "
     "so accuracy cannot select a model.")
figure("eda_lead_time", f"Lead time and cancellation in development data. The median lead time is {overview['median_lead_time_cancelled']:.0f} days for cancelled and "
       f"{overview['median_lead_time_kept']:.0f} for kept bookings. This is an association, not a cause.", 14.6)
doc.add_heading("Cleaning", 2)
cleaning = csv("cleaning_summary.csv").set_index("step")["rows"]
bullets(f"**Impossible values:** {cleaning['Removed: no guests at all']} development rows without any guest were removed. Rare but possible values (long stays, large parties) were kept, "
        "although the IQR rule marks them as outliers.",
        "**Missing values:** NULL in agent and company means \"not applicable\" [1] and became a yes/no input. Undefined meal means no meal package. Truly unknown values are imputed from training data.",
        f"**Repeated rows:** {dup['exact_raw_repeats_beyond_first']:,} rows repeat another row exactly, in blocks of up to {dup['largest_identical_block']}. "
        f"{dup['share_of_exact_repeats_in_groups_or_offline_agents']:.0%} of them are group or tour-operator bookings. The data has no booking number and each row is defined as one booking, so they were kept. "
        "Section 6 reports the result with each block counted once.")

doc.add_heading("3. Leakage and prediction time", 1)
text("The authors recorded each booking as it was **the day before arrival** [1]. We do not claim to have booking-time values. The system is meant for a recorded booking request, and uses only details that "
     "belong to that request. If a guest later amended a detail, the data holds the new value.")
table(["Excluded column", "Evidence", "Cancelled"], [
    ["deposit_type = Non Refund", "Derived from payments up to arrival or cancellation [1]", f"{leak['deposit_type = Non Refund']:.1%}"],
    ["required_car_parking_spaces > 0", "Practically recorded only for guests who arrive", f"{leak['required_car_parking_spaces > 0']:.1%}"],
    ["previous_cancellations > 0, new guest", "Contradictory, marks whole cancelled groups", f"{leak['previous_cancellations > 0 but guest not repeated']:.1%}"],
    ["country = PRT", f"Often learned at check-in [1]. Other countries: {leak['country is another country']:.1%}", f"{leak['country = PRT']:.1%}"],
], "Examples of excluded columns. The overall development rate is " f"{leak['All development bookings']:.1%}.", [6.1, 8.2, 2.2])
demo = csv("exp2_leakage_demo.csv")
text(f"In total {len(config.EXCLUDED_COLUMNS)} raw columns were excluded, each documented in the data dictionary. As a demonstration, adding seven late columns would raise the validation ROC-AUC from "
     f"{demo.iloc[0].roc_auc:.2f} to {demo.iloc[-1].roc_auc:.2f}. That number would be misleading, because the values are not known when staff need the answer.")

doc.add_heading("4. Method", 1)
doc.add_heading("Temporal split", 2)
text(f"Training covers arrivals from July 2015 to June 2016 ({overview['by_split']['train']['bookings']:,} bookings), validation July to December 2016 ({overview['by_split']['validation']['bookings']:,}) and the "
     f"final test January to August 2017 ({lock['rows_after_cleaning']:,}). A random split would mix future and past and place parts of the same group block on both sides. All training outcomes were known at the cutoff. "
     f"However, only {timing['validation_rows_created_after_cutoff'] / timing['validation_rows']:.0%} of validation bookings were *created* after it, so this is not a full booking-time simulation. We report that subset separately.")
doc.add_heading("Pipelines and models", 2)
text("Numbers are median-imputed, and standardised for Logistic Regression, KNN and SVM. Categories are one-hot encoded, with rare or unknown values sharing one column. Every learned step sits inside a scikit-learn [2] "
     "Pipeline and is fitted on training rows only. Hyperparameters were searched with three expanding-window folds inside the training year, ranked by the lowest achievable cost. SVM tuning used up to 10,000 rows "
     "per fold because kernel SVM scales poorly. The final SVM used all training rows.")
doc.add_heading("KNN from scratch", 2)
knn = csv("knn_verification.csv")
text(f"KNN was written in NumPy: vectorised Euclidean distances in memory-bounded chunks, majority voting and deterministic ties. On {knn.iloc[0].queries:,} validation bookings with identical inputs it agrees with "
     f"scikit-learn on {knn.agreement.min():.2%} to {knn.agreement.max():.2%} of predictions for K = {', '.join(map(str, knn.k[:-1]))} and {knn.k.iloc[-1]}. All {knn.disagreements.sum()} differences occur where "
     f"several rows share the K-th distance, so the nearest set is not unique. Without such ties agreement is {knn.agreement_without_border_tie.min():.0%}. The NumPy version is slower ({knn.numpy_seconds.max():.1f} s against {knn.sklearn_seconds.max():.1f} s at most).")

doc.add_heading("5. Controlled experiments", 1)
doc.add_heading("Experiment 1: scaling", 2)
scale, share = csv("exp1_scaling.csv").set_index(["setting", "version"]), csv("exp1_distance_share.csv").set_index("version")
svm_setting = next(s for s, _ in scale.index if s.startswith("C="))
text(f"*Hypothesis: scaling improves distance-based models.* Only scaling changed. Unscaled, lead time makes up {share.loc['raw', 'lead_time_share']:.1%} of the squared distance, so all other inputs are nearly ignored. "
     f"Scaled, its share is {share.loc['scaled', 'lead_time_share']:.0%}. ROC-AUC rises from {scale.loc[('k=51', 'raw'), 'roc_auc']:.3f} to {scale.loc[('k=51', 'scaled'), 'roc_auc']:.3f} for KNN (K = 51) and from "
     f"{scale.loc[(svm_setting, 'raw'), 'roc_auc']:.3f} to {scale.loc[(svm_setting, 'scaled'), 'roc_auc']:.3f} for SVM. The decision tree, a control, does not change. Limitation: one scaler and one validation period.")
figure("exp1_scaling", "Effect of scaling (left) and share of each input type in the squared distance (right).", 14.2)
doc.add_heading("Experiment 2: features", 2)
feat = csv("exp2_features.csv").set_index(["model", "features"])
KNN_NAME, LR_NAME = "KNN (NumPy)", "Logistic Regression"
rows = [[label, feat.loc[(LR_NAME, label), "columns_used"], *(f"{feat.loc[(m, label), c]:{f}}" for m in (LR_NAME, KNN_NAME) for c, f in (("cv_cost_per_1000", ".1f"), ("roc_auc", ".3f"), ("cost_per_1000", ".1f")))]
        for label in dict.fromkeys(feat.index.get_level_values(1))]
table(["Inputs", "Columns", "LR: CV cost", "LR: AUC", "LR: cost", "KNN: CV cost", "KNN: AUC", "KNN: cost"], rows,
      "All features, the best columns by ANOVA F-score, and PCA. AUC and cost per 1,000 are on validation.", [3.6, 1.7, 1.95, 1.75, 1.75, 2.1, 1.85, 1.85], 9)
text(f"*Hypothesis: a smaller input keeps the performance.* Selecting 10 to 30 columns raised the cross-validated cost of both models, because rare categories that identify cancelled blocks were dropped. PCA with 95% of the variance kept the "
     f"cross-validated cost almost unchanged with {feat.loc[(LR_NAME, 'PCA 95% variance'), 'columns_used']} columns, and helped KNN on validation. We kept all 16 features because PCA columns cannot be explained to staff and gave no clear "
     "cross-validated gain. Limitation: one selection method was tested.")
doc.add_heading("Experiment 3: tuning, underfitting and overfitting", 2)
curves = csv("exp3_curves.csv")
tree = curves[curves.model == "Decision Tree"]
low, peak, high = tree.iloc[0], tree.loc[tree.cv_auc.idxmax()], tree.iloc[-1]
text(f"*Hypothesis: more complexity helps up to a point.* The tree underfits at depth {low.value:.0f} (training {low.train_auc:.2f}, later months {low.cv_auc:.2f}), is best at depth {peak.value:.0f} ({peak.cv_auc:.2f}) and overfits at depth "
     f"{high.value:.0f} ({high.train_auc:.2f} against {high.cv_auc:.2f}). KNN overfits at K = 1. Random Forest and Logistic Regression lose little when complexity grows. On validation, tuning lowered the cost per 1,000 of the tree from "
     f"{val[(val.model == 'Decision Tree') & (val.setting == 'default') & (val.threshold_rule == 'cost-optimal')].iloc[0].cost_per_1000:.0f} to {tuned[tuned.model == 'Decision Tree'].iloc[0].cost_per_1000:.0f}, of Random Forest from "
     f"{val[(val.model == 'Random Forest') & (val.setting == 'default') & (val.threshold_rule == 'cost-optimal')].iloc[0].cost_per_1000:.0f} to {tuned[tuned.model == 'Random Forest'].iloc[0].cost_per_1000:.0f}, and did not change Logistic Regression. "
     "Limitation: three folds within one year.")
figure("exp3_curves", "Training and time-aware cross-validation scores while one setting changes.", 14.2)

doc.add_heading("Experiment 4: threshold", 2)
thresholds, stable = csv("exp4_thresholds.csv"), csv("exp4_threshold_stability.csv").iloc[0]
reference = thresholds.iloc[0]
text(f"*Hypothesis: the default threshold is wrong for these costs.* The SVM margin is not a probability, so its reference threshold is 0, not 0.5. There the cost is {reference.cost_per_1000:.0f} per 1,000, **worse** than never flagging "
     f"({never.cost_per_1000:.0f}). The cheapest threshold, {frozen['threshold']:.2f}, costs {best.cost_per_1000:.0f}: precision rises from {reference.precision:.2f} to {best.precision:.2f} and recall falls from {reference.recall:.2f} to {best.recall:.2f}. "
     f"Resampling days moves the best threshold between {stable.threshold_low:.2f} and {stable.threshold_high:.2f}, and days left out cost about {stable.optimism_per_1000:.0f} per 1,000 more, which measures the optimism of choosing on validation.")
figure("exp4_threshold", f"Validation cost, precision and recall of {name} at every threshold.", 14.6)

doc.add_heading("Experiment 5: robustness", 2)
rob = csv("exp5_perturbations.csv")
rob = rob[rob.model == name].set_index(["scenario", "level"])
shift = csv("exp5_hotel_shift.csv")
base = rob.loc[("No change", 0.0)]


def level(scenario, value):
    return f"{rob.loc[(scenario, value), 'cost_per_1000']:.0f}"


table(["Change to validation copies", "Type", "Cost per 1,000", "ROC-AUC"],
      [[label, r.kind, f"{r.cost_per_1000:.0f}", f"{r.roc_auc:.3f}"] for label, r in (
          ("No change", base), ("5% of all cells blank", rob.loc[("Missing cells in every input", .05)]), ("20% of all cells blank", rob.loc[("Missing cells in every input", .2)]),
          ("Lead time always missing", rob.loc[("lead_time always missing", 1.0)]), ("Small noise in dates (0.1 std. dev.)", rob.loc[("Noise in lead time and stay", .1)]),
          ("Large noise (1 std. dev.)", rob.loc[("Noise in lead time and stay", 1.0)]), ("Segment always unseen", rob.loc[("Unseen market segment", 1.0)]))],
      f"Robustness of {name} with the frozen threshold. Never flagging costs {never.cost_per_1000:.0f}. Random changes are means of five seeds.", [7, 3.6, 2.8, 2.2])
away = shift[shift.trained_on != shift.used_on]
text(f"*Hypothesis: damaged input reduces the benefit.* Noise and scattered blanks reduce the saving step by step, and losing lead time or customer type removes almost all of it. A model trained at one hotel and used at the other costs "
     + " and ".join(f"{r.cost_per_1000:.0f} (city to resort)" if r.trained_on == "City Hotel" else f"{r.cost_per_1000:.0f} (resort to city)" for r in away.itertuples())
     + " per 1,000, against " + " and ".join(f"{r.never_flag_cost_per_1000:.0f}" for r in away.itertuples()) + " for never flagging. The city model is worse than doing nothing at the resort, so a new hotel needs its own validation.")

doc.add_heading("6. Model selection and error analysis", 1)
rows = [[r.model, f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.roc_auc:.3f}", f"{r.average_precision:.3f}", f"{r.accuracy:.3f}", f"{r.total_cost:,}", f"{r.cost_per_1000:.0f}"] for r in tuned.itertuples()]
rows += [[r.model, f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", "n/a", "n/a", f"{r.accuracy:.3f}", f"{r.total_cost:,}", f"{r.cost_per_1000:.0f}"] for r in val[val.setting == "baseline"].sort_values("total_cost").itertuples()]
table(["Model (tuned)", "Prec.", "Recall", "F1", "ROC-AUC", "AP", "Acc.", "Cost", "/1,000"], rows,
      "Validation results at each model's cost-optimal threshold. AP = average precision.", [5.2, 1.35, 1.4, 1.3, 1.75, 1.35, 1.3, 1.6, 1.45], 9, bold_row=0)
gap = versus.loc[second.model]
text(f"The rule was written before the comparison: the lowest validation cost wins, and a simpler model wins within 1%. **{name}** (C = {frozen['params']['C']}, gamma = {frozen['params']['gamma']}) is selected with cost {best.total_cost:,}, against {never.total_cost:,} for never flagging "
     f"(difference {interval.cost_difference_per_1000:.0f} per 1,000, 95% interval {interval.ci_low:.0f} to {interval.ci_high:.0f}, resampling arrival days). {second.model} is {gap.cost_difference_per_1000:.1f} per 1,000 behind, with an interval of {gap.ci_low:.1f} to {gap.ci_high:.1f} that "
     f"{'includes' if gap.ci_low <= 0 <= gap.ci_high else 'excludes'} zero. It also ranks better overall, so the evidence for SVM over {second.model} is weak.")
figure("exp4_ranking", "Validation ROC and precision-recall curves of the tuned models.", 13.6)
imp = csv("permutation_importance.csv")
text(f"**Where the saving comes from.** The {blocks['flagged_rows']:,} flagged rows are only {blocks['distinct_blocks']} different reservations, and {blocks['correct_blocks']} of these were cancelled. Counting each block once, the cost is "
     f"{subset.loc[(ONCE, name), 'cost_per_1000']:.0f} against {subset.loc[(ONCE, 'Dummy: never flag'), 'cost_per_1000']:.0f} for never flagging. For bookings created after the training period it is {subset.loc[(PROSPECTIVE, name), 'cost_per_1000']:.1f} against "
     f"{subset.loc[(PROSPECTIVE, 'Dummy: never flag'), 'cost_per_1000']:.1f}, and ROC-AUC drops from {recent.roc_auc_all:.2f} to {recent.roc_auc_prospective:.2f}. The benefit is therefore real mainly for large blocks booked long in advance.")
fn, fp = profile["false_negative"], profile["false_positive"]
groups = csv("error_subgroups.csv").set_index(["grouped_by", "group"])
text(f"**Errors.** Of the {fn['bookings']:,} missed cancellations, {fn['share_online_ta']:.0%} came through online travel agencies, where the model flags almost nothing. They look like kept bookings. The {fp['bookings']} unnecessary flags have a median lead time of {fp['median_lead_time']:.0f} days and "
     f"are mostly group bookings. Recall is {groups.loc[('hotel', 'City Hotel'), 'recall']:.2f} at the city hotel and {groups.loc[('hotel', 'Resort Hotel'), 'recall']:.2f} at the resort. **Permutation importance** on validation ranks "
     f"{imp.iloc[0].feature}, {imp.iloc[1].feature} and {imp.iloc[2].feature} highest (+{imp.iloc[0].cost_increase_per_1000:.0f}, +{imp.iloc[1].cost_increase_per_1000:.0f} and +{imp.iloc[2].cost_increase_per_1000:.0f} cost per 1,000 when shuffled). This describes the model, not causes.")

doc.add_heading("7. Final evaluation on 2017", 1)
text(f"Model, features, threshold, score groups and metrics were frozen first. The evaluation then ran once, protected by a lock file. **Disclosure:** an earlier version of this project already evaluated on 2017, so this is a re-isolated holdout, not a never-seen one.")
rows = [[r.policy, f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", "n/a" if pd.isna(r.roc_auc) else f"{r.roc_auc:.3f}", f"{r.accuracy:.3f}", f"{r.tp:,}", f"{r.fp:,}", f"{r.fn:,}", f"{r.tn:,}", f"{r.cost_per_1000:.0f}"] for r in final.itertuples()]
table(["Policy", "Prec.", "Recall", "F1", "ROC-AUC", "Acc.", "TP", "FP", "FN", "TN", "/1,000"], rows, f"Final test, {lock['rows_after_cleaning']:,} bookings, {lock['cancellation_rate']:.1%} cancelled.",
      [4.6, 1.2, 1.3, 1.2, 1.65, 1.15, 1.25, 1.25, 1.3, 1.3, 1.3], 8.5, bold_row=0)
pro, pro_never = final_subset.loc[(PROSPECTIVE, name)], final_subset.loc[(PROSPECTIVE, "Dummy: never flag")]
text(f"The cost is {direction(saving_test)} never flagging (difference {final_ci.cost_difference_per_1000:.1f} per 1,000, 95% interval {final_ci.ci_low:.1f} to {final_ci.ci_high:.1f}), compared with {saving_validation:.1%} on validation. For the {int(pro.bookings):,} bookings created after the training "
     f"cutoff it is {pro.cost_per_1000:.1f} against {pro_never.cost_per_1000:.1f}. " + (final_dir / "interpretation.txt").read_text().strip())

doc.add_heading("8. Application", 1)
text("The Streamlit application separates daily work from evidence. On the assessment page staff enter dates, guests and channel in plain language. They see a recommendation, the score with the review threshold, the **historical cancellation rate among validation bookings with "
     "similar scores**, the size of that group and the five most similar training bookings found by the NumPy KNN. The score is never shown as a probability. Other pages present the data, the comparison, the experiments and the limitations from saved result files.")
figure("app_assessment", "Booking assessment page with an invented group booking.", 11.2)

doc.add_heading("9. Limitations and conclusion", 1)
bullets("Two Portuguese hotels, 2015 to 2017. Booking habits have changed, and other hotels may differ.",
        "Values were recorded the day before arrival, so amended details may differ from the original request.",
        "The threshold and the historical rates come from the same validation data, which is not an independent calibration test.",
        "The costs are assumptions. Other costs could change the selected model and threshold.")
text(f"Once leaking columns are removed and time is respected, cancellations are hard to predict: the best validation ROC-AUC is {tuned.roc_auc.max():.2f}. {name} lowers the assumed cost by reliably recognising risky group blocks, while most individual cancellations stay undetected. "
     "BookingGuard is therefore useful as a cautious reminder for group reservations, and not as a predictor for each guest. A next step would be true booking-time data from the hotel that wants to use it.")

doc.add_heading("Disclosure and references", 1)
text("The code, experiments and text were produced with substantial AI assistance (Claude). Details are in docs/AI_ASSISTANCE_LOG.md, and the student's confirmed part is in docs/INDIVIDUAL_CONTRIBUTION.md.")
for item in ("[1] Antonio, N., de Almeida, A. & Nunes, L. (2019). Hotel booking demand datasets. Data in Brief, 22, 41-49. doi:10.1016/j.dib.2018.11.126",
             "[2] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
             "[3] Course slides, Data Mining & Machine Learning, An-Najah National University: preprocessing, PCA, modelling and evaluation, decision tree, KNN, ensemble learning."):
    text(item).paragraph_format.space_after = Pt(2)

output = config.ROOT / "reports" / "BookingGuard_Report.docx"
doc.core_properties.title, doc.core_properties.author = "BookingGuard technical report", "Montaser Abdat"
doc.save(output)
print("Saved", output.relative_to(config.ROOT))
