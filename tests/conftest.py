"""Small synthetic fixtures for software tests only."""
import numpy as np
import pandas as pd
import pytest

from attrition.data import validate


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(191)
    n = 240
    frame = pd.DataFrame({
        "employee_id": np.arange(n),
        "age": rng.integers(21, 65, n),
        "gender": rng.choice(["A", "B"], n),
        "marital_status": rng.choice(["M", "S"], n),
        "department": rng.choice(["D1", "D2"], n),
        "monthly_income": rng.normal(5000, 300, n),
        "commute_minutes": rng.uniform(0, 90, n),
        "job_level": rng.integers(1, 6, n),
        "attrition": rng.binomial(1, .25, n),
    })
    return validate(frame)
