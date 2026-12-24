"""Reviewed predictors and original synthetic data shared by both notebooks."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "attrition"
SENSITIVE = ("age", "gender", "marital_status")
IDS = ("id", "employee_id")
CATEGORICAL = (
    "gender", "marital_status", "education_level", "department", "job_role",
    "work_mode", "uses_ai_tools_at_work",
)
NUMERIC = (
    "age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
    "years_at_company", "total_working_years", "years_since_promotion",
    "num_prior_companies", "commute_minutes", "overtime_hours_per_week",
    "business_travel_days_per_year", "training_hours", "manager_support_score",
    "burnout_score", "engagement_score", "work_life_balance_score", "performance_rating",
    "last_review_score", "perceived_ai_job_risk",
)
# Only reviewed fields may enter a pipeline. Extend this exclusion if timing is documented.
POST_OUTCOME = ("exit_date", "termination_reason", "exit_interview", "last_working_day")


@dataclass
class Dataset:
    source: str
    frame: pd.DataFrame
    fingerprints: dict[str, str]
    test_overlap: dict[str, int]


def predictors(frame, *, sensitive=True, post_outcome=()):
    blocked = {TARGET, *IDS, *POST_OUTCOME, *post_outcome}
    if not sensitive:
        blocked.update(SENSITIVE)
    return [c for c in NUMERIC + CATEGORICAL if c in frame and c not in blocked]


def validate(frame, *, identifier="employee_id", labelled=True):
    required = {*SENSITIVE, identifier}
    if labelled:
        required.add(TARGET)
    if frame.empty or not frame.columns.is_unique or not required.issubset(frame):
        raise ValueError(f"Empty data, duplicate columns or missing fields {required - set(frame)}")
    if not labelled and TARGET in frame:
        raise ValueError("Unlabelled test contains attrition.")
    if not predictors(frame, sensitive=False):
        raise ValueError("No reviewed non-sensitive features. Review the schema first.")
    for col in set(IDS).intersection(frame):
        if frame[col].isna().any() or frame[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing {col}")
        if col == "id" and not frame[col].is_unique:
            raise ValueError("Row id must be unique.")
    if labelled:
        mapping = {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0,
                   "1.0": 1, "0.0": 0}
        y = frame[TARGET].astype(str).str.strip().str.lower().map(mapping)
        if y.isna().any() or y.nunique() != 2:
            raise ValueError("Expected two complete binary attrition classes.")
        frame[TARGET] = y.astype("int8")
    for col in frame.columns.intersection(NUMERIC):
        values = pd.to_numeric(frame[col], errors="raise").astype("float32")
        if np.isinf(values).any():
            raise ValueError(f"Nonfinite numeric feature {col}")
        frame[col] = values
    for col in frame.columns.intersection(CATEGORICAL):
        frame[col] = frame[col].astype("string").astype("category")
    return frame.reset_index(drop=True)


def original(stream, fingerprints):
    frame = validate(pd.read_csv(stream))
    if set(frame) != {*NUMERIC, *CATEGORICAL, TARGET, "employee_id"} or len(frame) != 5000:
        raise ValueError("Unexpected pinned original schema.")
    return Dataset("original", frame, fingerprints, {})


def load_mounted(root, filename, csv_sha256, archive_reference):
    """Verify the extracted CSV before parsing. Only the CSV is mounted."""
    found = False
    for path in sorted(Path(root).rglob(filename)):
        if not path.is_file():
            continue
        found = True
        with path.open("rb") as stream:
            digest = sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
            if digest.hexdigest() == csv_sha256:
                stream.seek(0)
                # Preserve the original provenance order in the report digest.
                return original(stream, {"Archive SHA-256 (reference only)": archive_reference,
                                         filename: digest.hexdigest()})
    if found:
        raise ValueError("CSV SHA-256 mismatch for Employee Attrition & HR Analytics 2026 by uditjain13.")
    raise FileNotFoundError("Attach Employee Attrition & HR Analytics 2026 by uditjain13 to this notebook.")
