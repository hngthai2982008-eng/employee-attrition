"""Small source-labelled displays for the two notebook modes."""
from hashlib import sha256
from html import escape
from importlib.metadata import version
from pathlib import Path
import platform

from IPython.display import HTML, Image, display
import numpy as np
import pandas as pd

from .schema import TARGET, predictors
from .models import TREE, LOGIT


class Report:
    def __init__(self, data, root):
        self.source = data.source
        self.root = Path(root)
        self.label = ("ORIGINAL · CC0 synthetic" if data.source == "original"
                      else f"{data.source.upper()} · private local run")
        self.digest = sha256()
        print(self.label)
        print("Python", platform.python_version(), " | ".join(
            f"{pkg} {version(pkg)}" for pkg in ["numpy", "pandas", "scikit-learn", "scipy"]))
        for name, digest in data.fingerprints.items():
            print(name, digest)
            self.digest.update(digest.encode())
        if data.test_overlap:
            print("Test rows also found in training", data.test_overlap)

    def table(self, title, frame, digits=4):
        self.digest.update(title.encode())
        self.digest.update(frame.to_csv(float_format="%.17g", lineterminator="\n").encode())
        table = frame.copy()
        for key in table:
            series = table[key]
            if series.dtype.kind == "f" and (series.dropna() % 1 == 0).all():
                table[key] = series.astype("Int64")
        rendered = table.to_html(
            border=0, escape=True, na_rep="—", float_format=lambda v: f"{v:.{digits}f}")
        caption = escape(self.label + "  /  " + title)
        rendered = rendered.replace("<thead>", (
            '<caption style="text-align:left;font-weight:bold;padding:10px;'
            'background:#142d42;color:white">' + caption + "</caption><thead>"))
        display(HTML(rendered))

    def audit(self, data, plan, screen):
        df = data.frame
        eligible = predictors(df, post_outcome=plan.post_outcome)
        y = df[TARGET].iloc[plan.dev]
        print(self.label, " | ", plan.method, " | seed", plan.seed)
        print("Split SHA-256", plan.fingerprint)
        self.digest.update(plan.fingerprint.encode())
        for start in range(0, len(plan.structure), 3):
            print("  ·  ".join(f"{k} {v:,}" for k, v in
                              list(plan.structure.items())[start:start+3]))
        print(f"Development positives {y.sum():,} of {len(y):,} ({y.mean():.1%})")
        print("Excluded from models", ", ".join(c for c in df if c not in eligible))
        print("Constant features", int(screen.constant.sum()), " | Review flags", int(screen.review.sum()))
        show = screen.loc[screen.review | ~screen.eligible | screen.constant | (screen.missing > 0)]
        self.table("Development screen · top five and exceptions",
                   pd.concat([screen.head(), show]).loc[lambda t: ~t.index.duplicated()])
        if (screen.review & screen.eligible).any():
            raise ValueError("Review suspicious fields before fitting. Exclude post-outcome fields in split().")

    def decision(self, cv):
        diff = cv.paired.loc[f"{TREE} minus {LOGIT}"]
        print(self.label, " | Selected", cv.choice)
        if diff.low <= 0 <= diff.high:
            print("This experiment did not show an advantage for trees. "
                  "Prefer logistic regression for its simplicity.")
        print("Shared train/validation SHA-256", next(iter(cv.assignment_hashes.values())))

    def figure(self, title, payload):
        if self.source == "original":
            folder = self.root / "docs" / "figures"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{self.source}-{title}.png").write_bytes(payload)
        display(Image(data=payload, width=900, format="png"))

    def errors(self, stats, cv, bins):
        m = stats.loc[cv.choice]
        high = bins[bins.predicted >= .70]
        print(self.label, " | ", cv.choice)
        print(f"Of {int(m.selected)} selected rows, {int(m.FP)} were false alarms. "
              f"The budget missed {int(m.FN)} of {int(m.positive)} positives.")
        if len(high):
            print(f"Above 70% predicted, {int(high.n.sum())} rows averaged "
                  f"{np.average(high.predicted, weights=high.n):.1%} predicted vs "
                  f"{np.average(high.observed, weights=high.n):.1%} observed.")

    def finish(self, cv, final):
        self.table("Final holdout · selected full model", pd.DataFrame([final], index=[cv.choice]).T)
        print(f"{self.source} metrics SHA-256 {self.digest.hexdigest()}")
