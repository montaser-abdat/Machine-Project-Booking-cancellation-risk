"""Shared chart style. Colours were checked for colour-blind separation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

from src import config            # noqa: E402

KEPT, CANCELLED = "#1f6fb2", "#d9702b"
INK, MUTED, GRID = "#1d2b36", "#5c6b76", "#e3e6e8"
MODEL_COLORS = {"Logistic Regression": "#1f6fb2", "Decision Tree": "#d9702b", "Random Forest": "#1a9c82",
                "KNN (NumPy)": "#c99200", "SVM (RBF)": "#b0578d"}
TRAIN_COLOR, VALID_COLOR = "#1f6fb2", "#d9702b"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 170, "font.family": "DejaVu Sans", "font.size": 9.5,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#b9c0c5", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def save(fig, name: str):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def label_bars(ax, bars, texts, pad=0.01):
    """Write one value at the end of every horizontal bar."""
    limit = ax.get_xlim()[1]
    for bar, text in zip(bars, texts):
        ax.text(bar.get_width() + limit * pad, bar.get_y() + bar.get_height() / 2, text,
                va="center", fontsize=8.5, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
