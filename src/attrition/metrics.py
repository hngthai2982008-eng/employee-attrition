"""Aggregate diagnostics. Never write individual predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .schema import SENSITIVE, TARGET
from .models import REDUCED


def capacity(p, seed, share=.10):
    count = int(np.floor(len(p) * share))
    tie_break = np.random.default_rng(seed).permutation(len(p))
    order = np.lexsort((tie_break, -np.asarray(p)))
    flagged = np.zeros(len(p), dtype=bool)
    flagged[order[:count]] = True
    return flagged


def evaluate(y, p, selected):
    y, p = np.asarray(y), np.asarray(p)
    tp = int(y[selected].sum())
    return {
        "n": len(y), "positive": int(y.sum()), "rate": y.mean(),
        "AUC": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "Brier": brier_score_loss(y, p, pos_label=1), "selected": selected.sum(),
        "TP": tp, "FP": int(selected.sum()) - tp, "FN": int(y.sum()) - tp,
        "precision": tp / selected.sum() if selected.any() else np.nan,
        "recall": tp / y.sum() if y.sum() else np.nan,
    }


def calibration(y, p):
    # Fixed bins make sparse probability ranges visible.
    df = pd.DataFrame({"observed": np.asarray(y), "predicted": np.asarray(p)})
    bins = pd.cut(df.predicted, np.linspace(0, 1, 11), include_lowest=True, labels=False)
    table = df.groupby(bins).agg(n=("observed", "size"), predicted=("predicted", "mean"),
                                 observed=("observed", "mean"))
    table.index = [f"{i*10}–{(i+1)*10}%" for i in table.index]
    table["gap"] = table.observed - table.predicted
    return table


def diagnostics(frame, plan, result):
    dev = frame.iloc[plan.dev]
    y = dev[TARGET].to_numpy()
    if not dev.index.equals(result.oof.index):
        raise ValueError("Unexpected OOF index.")
    metrics, groups = {}, []
    for name, prob in result.oof.items():
        p = prob.to_numpy()
        selected = capacity(p, plan.seed)
        metrics[name] = evaluate(y, p, selected)
        if name not in [result.choice, result.choice + REDUCED]:
            continue
        for col in SENSITIVE:
            values = dev[col]
            if col == "age":
                values = pd.cut(values, [-np.inf, 30, 45, np.inf], right=False,
                                labels=["<30", "30–44", "45+"])
            labels = values.astype("string").fillna("Missing")
            for label in sorted(labels.unique()):
                mask = labels.eq(label).to_numpy(dtype=bool)
                stats = evaluate(y[mask], p[mask], selected[mask])
                groups.append({"field": col, "group": label, "model": name, **stats})
    p = result.oof[result.choice].to_numpy()
    selected = capacity(p, plan.seed)
    errors = []
    for label, mask in [
        ("True positive", selected & (y == 1)), ("False positive", selected & (y == 0)),
        ("False negative", ~selected & (y == 1)), ("True negative", ~selected & (y == 0)),
    ]:
        part = pd.Series(p[mask])
        errors.append({"outcome": label, "n": len(part), "mean p": part.mean(),
                       "p10": part.quantile(.10), "median": part.median(),
                       "p90": part.quantile(.90)})
    return (pd.DataFrame(metrics).T, pd.DataFrame(groups).set_index(["field", "group", "model"]),
            calibration(y, p), pd.DataFrame(errors).set_index("outcome"))
