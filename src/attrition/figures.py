"""Static figures for the notebook and the local report."""
from io import BytesIO

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .models import LOGIT, TREE

INK, MUTED, GRID = "#142D42", "#465F72", "#DBE4E8"
TEAL, RUST, BLUE = "#007B74", "#B74C24", "#38569A"


def canvas(source, section, title, foot, height=5.2):
    fig = Figure(figsize=(11, height), facecolor="white")
    FigureCanvasAgg(fig)
    label = "ORIGINAL   /   CC0 SYNTHETIC" if source == "original" else f"{source.upper()}   /   LOCAL ONLY"
    fig.text(.045, .93, label + "      •      " + section, color=TEAL, weight="bold", size=10)
    fig.text(.045, .835, title, color=INK, weight="bold", size=18)
    fig.text(.045, .045, foot, color=MUTED, size=10)
    return fig


def axes(fig, rect, title, grid="x"):
    ax = fig.add_axes(rect)
    ax.set_title(title, loc="left", color=INK, weight="bold", size=11, pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, lw=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, pad=6, labelsize=10)
    return ax


def png(fig):
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=145, metadata={"Software": "Matplotlib"})
    return stream.getvalue()


def comparison(source, result):
    diff = result.paired.loc[f"{TREE} minus {LOGIT}"]
    title = ("No clear AUC advantage for boosted trees" if diff.low <= 0 <= diff.high else
             f"{result.choice} leads the paired comparison")
    fig = canvas(source, "01    MODEL SELECTION", title,
                 "Each row uses the same validation records. The interval is approximate because training sets overlap.")
    left = axes(fig, [.125, .22, .34, .45], "ROC AUC by validation fold")
    right = axes(fig, [.61, .22, .34, .45], "Difference in AUC   /   trees minus logistic")
    a, b = result.scores.loc[LOGIT], result.scores.loc[TREE]
    y = np.arange(5, 0, -1)
    for i, x1, x2 in zip(y, a, b):
        left.plot([x1, x2], [i, i], color=GRID, lw=4)
    left.scatter(a, y, color=TEAL, s=68, label=LOGIT, zorder=3)
    left.scatter(b, y, color=RUST, marker="D", s=46, label=TREE, zorder=3)
    left.set_yticks(y, [f"Fold {i+1}" for i in range(5)])
    left.legend(loc="upper left", bbox_to_anchor=(-.19, -.105), ncol=2,
                frameon=False, labelcolor=INK, handletextpad=.3, fontsize=10)
    right.axvline(0, color=MUTED, ls="--", lw=1)
    right.hlines(y, 0, b - a, color=BLUE, lw=2)
    right.scatter(b - a, y, color=BLUE, s=32)
    right.hlines(0, diff.low, diff.high, color=INK, lw=2.5)
    right.scatter(diff.difference, 0, s=66, color=INK)
    right.set_yticks([0], ["Mean"])
    right.text(0, -.21, f"95% interval   [{diff.low:+.4f}, {diff.high:+.4f}]",
               transform=right.transAxes, color=INK, size=10)
    for ax in (left, right):
        ax.set_ylim(-.45, 5.5)
        ax.margins(x=.10)
        ax.locator_params(axis="x", nbins=5)
    return png(fig)


def reliability(source, result, y, stats, bins):
    m = stats.loc[result.choice]
    fig = canvas(source, "02    OUT-OF-FOLD ERRORS",
                 f"A 10% review budget finds {m.recall:.0%} of positive labels",
                 "Dots grow with bin size. Below the diagonal, the model overestimates the observed frequency.", 5.6)
    left = axes(fig, [.105, .215, .355, .48], "Recall as the review budget grows", "both")
    right = axes(fig, [.60, .215, .355, .48], "Predicted vs observed positive rate", "both")
    p = result.oof[result.choice].to_numpy()
    order = np.lexsort((np.random.default_rng(result.seed).permutation(len(y)), -p))
    curve = np.cumsum(np.asarray(y)[order]) / np.sum(y)
    for ax in (left, right):
        ax.plot([0, 1], [0, 1], ls="--", lw=1.2, color=MUTED)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    idx = np.unique(np.linspace(0, len(y)-1, min(len(y), 1500), dtype=int))
    left.plot((idx + 1) / len(y), curve[idx], color=TEAL, lw=2.5)
    left.plot([.10, .10], [0, m.recall], color=RUST, ls=":")
    left.scatter(.10, m.recall, color=RUST, zorder=3, s=70)
    left.annotate(f"{int(m.TP)} / {int(m.positive)}", (.10, m.recall),
                  xytext=(.32, .105), textcoords="axes fraction", color=RUST, weight="bold",
                  arrowprops={"arrowstyle": "-", "color": RUST, "lw": 1})
    left.set_xlabel("Share of rows reviewed", color=INK, labelpad=9)
    right.scatter(bins.predicted, bins.observed, s=20 + 270*np.sqrt(bins.n/bins.n.max()),
                  color=BLUE, alpha=.85, edgecolor="white", lw=1)
    right.set_xlabel("Mean predicted probability", color=INK, labelpad=9)
    return png(fig)


def drivers(source, result):
    fig = canvas(source, "03    MODEL INTERPRETATION",
                 "Which inputs carry the most ranking information?",
                 "These associations describe a synthetic generator. They cannot explain departures or guide decisions about people.",
                 5.8)
    imp = result.importance
    coefs = result.coefficients.filter(like="number__", axis=0).rename(
        index=lambda name: name.removeprefix("number__"))
    keys = [name for name in imp.index if name in coefs.index][:7]
    y = np.arange(len(keys))[::-1]
    a, b = imp.loc[keys], coefs.loc[keys]
    left = axes(fig, [.271, .205, .284, .50],
                f"{result.choice}  /  AUC drop\nMean ± 1 SD across five folds")
    right = axes(fig, [.645, .205, .30, .50],
                 "Logistic coefficients across five fits\nDot = mean, bar = min to max")
    for ax in (left, right):
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        ax.set_ylim(-.5, len(keys) - .5)
        ax.margins(x=.12)
        ax.locator_params(axis="x", nbins=5)
    left.set_yticks(y, [key.replace("_", " ").capitalize().replace(" ai ", " AI ")
                        for key in keys], color=INK)
    left.errorbar(a["mean"], y, xerr=a["std"], color=TEAL, lw=2, fmt="o", capsize=4)
    right.set_yticks([])
    for i, row in zip(y, b.itertuples()):
        color = RUST if row.weight >= 0 else BLUE
        right.hlines(i, row.minimum, row.maximum, color=color, lw=2)
        right.scatter(row.weight, i, color=color, s=48)
    left.set_xlabel("Shuffled on validation folds", color=INK, labelpad=9)
    right.set_xlabel("Log odds per training SD", color=INK, labelpad=9)
    return png(fig)
