"""Draw the final-test figure from the SAVED predictions. This does not evaluate the model again."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config                                          # noqa: E402
from src.plotting import CANCELLED, INK, KEPT, MUTED, save      # noqa: E402

results = pd.read_csv(config.FINAL_TEST_DIR / "results.csv")
predictions = pd.read_csv(config.FINAL_TEST_DIR / "predictions.csv.gz")
groups = pd.read_csv(config.FINAL_TEST_DIR / "score_groups.csv").query("group > 0")
model = results.iloc[0]
fig, (left, middle, right) = plt.subplots(1, 3, figsize=(9.4, 3))
cells = np.array([[model.tn, model.fp], [model.fn, model.tp]], dtype=int)
left.imshow(cells, cmap="Blues", vmin=0, vmax=cells.max() * 1.3)
for (i, j), value in np.ndenumerate(cells):
    left.text(j, i, f"{'TN FP FN TP'.split()[2 * i + j]}\n{value:,}", ha="center", va="center", color="white" if value > cells.max() * .6 else INK)
left.set_xticks([0, 1], ["Not flagged", "Flagged"]); left.set_yticks([0, 1], ["Kept", "Cancelled"], rotation=90, va="center"); left.grid(False)
left.set_title(f"Confusion matrix, cost {int(model.total_cost):,}")
fpr, tpr, _ = roc_curve(predictions.actual, predictions.score)
precision, recall, _ = precision_recall_curve(predictions.actual, predictions.score)
middle.plot(fpr, tpr, color=KEPT, label=f"ROC (area {model.roc_auc:.3f})"); middle.step(recall, precision, color=CANCELLED, where="post", label=f"Precision-recall (AP {model.average_precision:.3f})")
middle.set(title="Ranking curves", xlabel="False-positive rate / recall", ylabel="Recall / precision", ylim=(0, 1.35)); middle.set_yticks([0, .25, .5, .75, 1]); middle.legend(fontsize=7.5, loc="upper left")
x = np.arange(len(groups))
right.bar(x - .2, groups.validation_rate, .36, color="#8db9dc", label="Validation 2016"); right.bar(x + .2, groups.observed_rate, .36, color=KEPT, label="Final test 2017")
right.axhline(predictions.actual.mean(), color=MUTED, linestyle=(0, (6, 4)), linewidth=1.2)
right.set_xticks(x, groups.group.astype(int)); right.set(title="Cancelled per score group", xlabel="Score group (10 = highest)", ylim=(0, 1.25)); right.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
right.grid(axis="x", visible=False); right.legend(fontsize=7.5, loc="upper left")
save(fig, "final_test")
print(json.dumps({"rows": len(predictions)}))
