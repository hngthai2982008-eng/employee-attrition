"""Structural checks precede splitting. Label diagnostics use development rows only."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .schema import IDS, TARGET, predictors

SEED = 202612
K = 5


@dataclass
class Plan:
    seed: int
    groups: np.ndarray
    dev: np.ndarray
    holdout: np.ndarray
    folds: tuple
    method: str
    structure: dict
    post_outcome: tuple

    @property
    def fingerprint(self):
        h = sha256()
        for idx in [self.holdout, *[v for _, v in self.folds]]:
            h.update(np.asarray([len(idx)], dtype="<i8").tobytes())
            h.update(np.asarray(idx, dtype="<i8").tobytes())
        return h.hexdigest()


def link_groups(frame, columns):
    """Join repeated employee IDs and matching profiles, including transitive links.

    Encode exact prefixes and suffixes so omitting a field takes one pair of
    codes per distinct profile. A code represents equal values in every field
    it covers. Missing values share a code, as do positive and negative zero.
    """
    n = len(frame)
    edges = []
    rows = np.arange(n, dtype=np.int32)

    def connect(keys, idx):
        codes, unique = pd.factorize(keys, use_na_sentinel=False)
        if len(unique) == len(idx):
            return idx, codes
        first = np.full(len(unique), n, dtype=np.int32)
        np.minimum.at(first, codes, idx)
        parent = first[codes]
        mask = idx != parent
        edges.append((idx[mask], parent[mask]))
        return first, codes

    if "employee_id" in frame:
        connect(frame.employee_id, rows)

    def encode(values):
        return pd.factorize(values, use_na_sentinel=False)[0].astype(np.int32)

    def pair(left, right):
        # Both codes are in [0, n). Base n packs the pair injectively into
        # int64 for any frame addressable by our int32 row indices.
        return left.astype(np.int64) * n + right

    prefixes = [np.zeros(n, dtype=np.int32)]
    for name in columns:
        prefixes.append(encode(pair(prefixes[-1], encode(frame[name]))))
    unique, codes = connect(prefixes.pop(), rows)
    near = np.zeros(n, dtype=bool)
    if len(columns) >= 3:
        suffix = np.zeros(len(unique), dtype=np.int32)
        for name in reversed(columns):
            # The prefix ends before this field and the suffix starts after it.
            reduced = pair(prefixes.pop()[unique], suffix)
            matches = pd.Series(reduced).duplicated(keep=False).to_numpy()
            if matches.any():
                near[unique[matches]] = True
                connect(reduced[matches], unique[matches])
            if prefixes:
                suffix = encode(pair(encode(frame[name])[unique], suffix))
    groups = rows
    if edges:
        a, b = (np.concatenate(side) for side in zip(*edges))
        graph = coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(n, n))
        groups = connected_components(graph, directed=False)[1]
    return groups, int(n - len(unique)), int(near[unique[codes]].sum())


def require_disjoint(groups, left, right):
    if np.intersect1d(groups[left], groups[right]).size:
        raise ValueError("Employee or profile group leaked across the split.")


def split(frame, seed=SEED, post_outcome=()):
    columns = predictors(frame, sensitive=False, post_outcome=post_outcome)
    if not columns:
        raise ValueError("No eligible predictors.")
    groups, copies, neighbors = link_groups(frame, columns)
    count = len(np.unique(groups))
    if count == 1:
        raise ValueError("Cannot split the data because all rows belong to one group.")
    grouped = count < len(frame)
    strategy = StratifiedGroupKFold if grouped else StratifiedKFold
    y = frame[TARGET].to_numpy()

    def partitions(idx):
        cv = strategy(K, shuffle=True, random_state=seed)
        for a, b in cv.split(idx, y[idx], groups[idx] if grouped else None):
            left, right = idx[a], idx[b]
            require_disjoint(groups, left, right)
            if min(len(np.unique(y[left])), len(np.unique(y[right]))) < 2:
                raise ValueError("Both classes required on each side. Review group sizes.")
            yield left, right

    dev, test = next(partitions(np.arange(len(y))))
    folds = tuple(partitions(dev))
    if not np.array_equal(np.sort(np.concatenate([v for _, v in folds])), dev):
        raise ValueError("Incomplete out-of-fold coverage.")
    structure = {
        "rows": len(y), "columns": len(frame.columns), "missing cells": int(frame.isna().sum().sum()),
        "duplicate full rows": int(frame.duplicated().sum()),
        "duplicate profiles": copies, "one-field neighbor rows": neighbors,
        "groups": count, "development": len(dev), "final holdout": len(test),
    }
    for col in IDS:
        if col in frame:
            structure[f"repeated {col}"] = int(frame[col].duplicated().sum())
    return Plan(seed, groups, dev, test, folds, strategy.__name__, structure, tuple(post_outcome))


def screen(frame, plan):
    """Direction-free rank AUC, strongest category indicator or missingness flag."""
    data = frame.iloc[plan.dev]
    y = data[TARGET]
    features = predictors(data, post_outcome=plan.post_outcome)
    records = []
    for name in data.columns.drop(TARGET):
        s = data[name]
        scores = [0.5]
        if s.isna().any():
            scores.append(roc_auc_score(y, s.isna()))
        if pd.api.types.is_numeric_dtype(s) or name in IDS:
            x = pd.to_numeric(s, errors="coerce")
            if x.notna().any():
                scores.append(roc_auc_score(y, x.fillna(x.min() - 1)))
        elif s.nunique() <= 100:
            scores += [roc_auc_score(y, s.eq(c).fillna(False)) for c in s.dropna().unique()]
        else:
            scores.append(np.nan)
        auc = float(np.max([max(a, 1 - a) for a in scores]))
        records.append(dict(feature=name, eligible=name in features, missing=s.isna().sum(),
                            unique=s.nunique(), constant=s.nunique() <= 1, auc=auc,
                            review=not np.isfinite(auc) or auc >= .90))
    return pd.DataFrame(records).set_index("feature").sort_values("auc", ascending=False)
