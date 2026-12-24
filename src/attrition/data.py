"""Source contracts. Input paths and labels are deliberately separate."""
import csv
import hashlib
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd

from . import _original, schema
from .schema import CATEGORICAL, IDS, NUMERIC, POST_OUTCOME, SENSITIVE, TARGET, Dataset, predictors

KAGGLE = Path("/kaggle/input/playground-series-s6e12")


def validate(frame, *, competition=False, labelled=True):
    identifier = "id" if competition else "employee_id"
    return schema.validate(frame, identifier=identifier, labelled=labelled)


def check_submission(file, expected_ids):
    """Strict row-level validation against the ordered sample or test IDs."""
    with Path(file).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["id", "attrition"]:
            raise ValueError("Expected header id,attrition")
        seen = set()
        for item in expected_ids:
            row = next(reader, [])
            if len(row) != 2 or row[0] != str(item) or not row[0] or row[0] in seen:
                raise ValueError("Missing, duplicate or out-of-order id")
            seen.add(row[0])
            # Check the complete decimal spelling before any rounding can occur.
            if not re.fullmatch(r"0(?:\.[0-9]+)?|1(?:\.0+)?", row[1]):
                raise ValueError("Expected a plain ASCII decimal probability between 0 and 1")
        if not seen or next(reader, None) is not None:
            raise ValueError("Missing or extra ids")


def read_competition(path, labelled):
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
    if len(set(header)) != len(header):
        raise ValueError("Duplicate column in competition input.")
    types = {k: "float32" for k in NUMERIC if k in header}
    types.update({k: "category" for k in CATEGORICAL if k in header})
    types.update({k: "string" for k in IDS if k in header})
    return validate(pd.read_csv(path, dtype=types), competition=True, labelled=labelled)


def load(root, source="original"):
    raw = Path(root) / "data" / "raw"
    if source == "original":
        result = subprocess.run(
            [sys.executable, "-I", _original.__file__, str(raw / "original-cc0")],
            capture_output=True,
        )
        if result.returncode:
            detail = result.stderr.decode(errors="replace").strip().splitlines()
            raise ValueError(detail[-1] if detail else "Original input check failed")
        fingerprints = {"archive.zip": _original.ARCHIVE, _original.MEMBER: _original.CSV}
        return schema.original(BytesIO(result.stdout), fingerprints)
    if source != "competition":
        raise ValueError("Choose original or competition.")
    folder = raw / "competition"
    if not folder.exists() or (not any(folder.iterdir()) and KAGGLE.is_dir()):
        folder = KAGGLE
    names = ("train.csv", "test.csv", "sample_submission.csv")
    if not all((folder / f).is_file() for f in names):
        raise FileNotFoundError("Competition mode needs train.csv, test.csv and sample_submission.csv.")
    hashes = {}
    for f in names:
        with (folder / f).open("rb") as stream:
            hashes[f] = hashlib.file_digest(stream, "sha256").hexdigest()
    train = read_competition(folder / names[0], True)
    test = read_competition(folder / names[1], False)
    if set(test) != set(train) - {TARGET}:
        raise ValueError("Train and test schemas disagree.")
    check_submission(folder / names[2], test["id"])
    overlap = {c: int(test[c].isin(train[c]).sum()) for c in IDS if c in train}
    if overlap["id"]:
        raise ValueError("Competition row ids overlap.")
    cols = predictors(train)
    # Count each test row once, even if it matches multiple training rows.
    overlap["identical predictors"] = len(test[cols].merge(train[cols].drop_duplicates(), on=cols))
    return Dataset(source, train, hashes, overlap)
