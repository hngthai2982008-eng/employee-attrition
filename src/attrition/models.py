"""Fixed candidates, paired validation and a single final evaluation."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .schema import CATEGORICAL, NUMERIC, TARGET, predictors

PRIOR, LOGIT, TREE = "Prior", "Logistic", "Boosted trees"
REDUCED = " (omit 3)"
CANDIDATES = (PRIOR, LOGIT, TREE, LOGIT + REDUCED, TREE + REDUCED)


def design(frame, plan, name):
    if name not in CANDIDATES:
        raise ValueError("Unknown model")
    columns = predictors(frame, sensitive=not name.endswith(REDUCED),
                         post_outcome=plan.post_outcome)
    x = frame.loc[:, columns].copy()
    # Strip global category dictionaries before fitting any vocabulary.
    for col in x.columns.intersection(CATEGORICAL):
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    return x


def pipeline(name, columns, seed):
    if name == PRIOR:
        return DummyClassifier(strategy="prior", random_state=seed)
    numeric = [c for c in NUMERIC if c in columns]
    categorical = [c for c in CATEGORICAL if c in columns]
    num_steps = [("fill", SimpleImputer(strategy="median", keep_empty_features=True))]
    if name.startswith(LOGIT):
        num_steps.append(("scale", StandardScaler()))
        encode = OneHotEncoder(handle_unknown="ignore", max_categories=32, dtype=np.float32)
        model = LogisticRegression(C=1, max_iter=500, random_state=seed)
    elif name.startswith(TREE):
        encode = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                max_categories=32, dtype=np.float32)
        model = HistGradientBoostingClassifier(
            categorical_features=[False] * len(numeric) + [True] * len(categorical),
            max_iter=100, max_leaf_nodes=15, learning_rate=.07,
            l2_regularization=1, early_stopping=False, random_state=seed,
        )
    else:
        raise ValueError("Unknown model")
    cat_steps = [
        ("fill", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", encode),
    ]
    prep = ColumnTransformer([
        ("number", Pipeline(num_steps), numeric),
        ("category", Pipeline(cat_steps), categorical),
    ], sparse_threshold=1.0, n_jobs=1)
    return Pipeline([("prepare", prep), ("model", model)])


def assignment_bytes(folds):
    """Serialize both ordered sides of every actual fit, including boundaries."""
    return b"".join(np.asarray(a, dtype="<i8").tobytes()
                    for pair in folds for idx in pair for a in ([len(idx)], idx))


def interval(values):
    """Approximate paired 95% t interval with overlapping training sets."""
    v = np.asarray(values)
    k = len(v)
    half = t.ppf(.975, k - 1) * v.std(ddof=1) * np.sqrt(1 / k + 1 / (k - 1))
    return v.mean(), v.mean() - half, v.mean() + half


def differences(scores):
    pairs = ((LOGIT, PRIOR), (TREE, PRIOR), (TREE, LOGIT),
             (LOGIT + REDUCED, LOGIT), (TREE + REDUCED, TREE))
    return pd.DataFrame(
        {f"{a} minus {b}": interval(scores.loc[a] - scores.loc[b]) for a, b in pairs},
        index=["difference", "low", "high"],
    ).T


@dataclass
class Comparison:
    scores: pd.DataFrame
    oof: pd.DataFrame
    paired: pd.DataFrame
    assignment_hashes: dict
    importance: pd.DataFrame
    coefficients: pd.DataFrame
    choice: str
    seed: int

    def summary(self):
        out = self.scores.copy()
        out["mean"] = self.scores.mean(axis=1)
        out["SD"] = self.scores.std(axis=1)
        return out


def inspect_fold(model, x, y, seed):
    if len(x) > 2000:
        rows = np.random.default_rng(seed).choice(len(x), 2000, replace=False)
        x, y = x.iloc[rows], y[rows]
    result = permutation_importance(
        model, x, y, scoring="roc_auc", n_repeats=3, n_jobs=1, random_state=seed,
    )
    return pd.Series(result.importances_mean, index=x.columns)


@threadpool_limits.wrap(limits=1)
def compare(frame, plan):
    y = frame[TARGET]
    scores, hashes, predictions, weights = {}, {}, {}, []
    drops = {LOGIT: [], TREE: []}
    for name in CANDIDATES:
        # Allocate only the development matrix, retaining source indices.
        x = design(frame.iloc[plan.dev], plan, name)
        oof = pd.Series(np.nan, index=plan.dev)
        scores[name] = []
        used = []
        for i, (train, valid) in enumerate(plan.folds):
            fit_x, valid_x = x.loc[train], x.loc[valid]
            used.append((fit_x.index.to_numpy(), valid_x.index.to_numpy()))
            model = pipeline(name, x.columns, plan.seed)
            model.fit(fit_x, y.loc[train])
            p = model.predict_proba(valid_x)[:, 1]
            oof.loc[valid] = p
            scores[name].append(roc_auc_score(y.loc[valid], p))
            if name in drops:
                drops[name].append(inspect_fold(model, valid_x, y.loc[valid], plan.seed + i))
            if name == LOGIT:
                labels = model["prepare"].get_feature_names_out()
                weights.append(pd.Series(model["model"].coef_[0], index=labels))
            del fit_x, valid_x, model
        hashes[name] = sha256(assignment_bytes(used)).hexdigest()
        if oof.isna().any() or len(set(hashes.values())) != 1:
            raise ValueError("Missing predictions or inconsistent folds.")
        predictions[name] = oof
        del x
    scores = pd.DataFrame(scores, index=[f"F{i+1}" for i in range(len(plan.folds))]).T
    pairs = differences(scores)
    choice = TREE if pairs.loc[f"{TREE} minus {LOGIT}", "low"] > 0 else LOGIT
    importance = pd.DataFrame(drops[choice]).agg(["mean", "std"]).T.sort_values(
        "mean", ascending=False)
    # Positions may change across folds. Only compare terms present in every fit.
    coefs = pd.concat(weights, axis=1).dropna()
    coefs = pd.DataFrame({"weight": coefs.mean(axis=1),
                          "minimum": coefs.min(axis=1),
                          "maximum": coefs.max(axis=1)})
    return Comparison(scores, pd.DataFrame(predictions), pairs, hashes, importance,
                      coefs.reindex(coefs.weight.abs().sort_values(ascending=False).index),
                      choice, plan.seed)


@threadpool_limits.wrap(limits=1)
def final_predictions(frame, plan, choice):
    x = design(frame, plan, choice)
    fitted = pipeline(choice, x.columns, plan.seed).fit(x.iloc[plan.dev],
                                                        frame[TARGET].iloc[plan.dev])
    return fitted.predict_proba(x.iloc[plan.holdout])[:, 1]
