"""Synthetic fixture tests for the end-to-end evaluation contract."""
import numpy as np
import pandas as pd
import pytest

from attrition import models
from attrition.audit import split
from attrition.data import SENSITIVE
from attrition.metrics import capacity, diagnostics, evaluate


@pytest.mark.parametrize("name", models.CANDIDATES)
def test_training_only_fit_with_validation_sentinels(synthetic, name):
    synthetic["id"] = np.arange(len(synthetic))
    synthetic["exit_date"] = synthetic.attrition
    synthetic["exit_interview"] = synthetic.attrition
    synthetic["new_outcome_proxy"] = synthetic.attrition
    # Simulate discovery that an otherwise approved field is post-outcome.
    plan = split(synthetic, post_outcome=("job_level",))
    train, valid = plan.folds[0]
    synthetic["department"] = synthetic.department.cat.add_categories("ValidationOnly")
    synthetic.loc[valid, "department"] = "ValidationOnly"
    synthetic.loc[valid, "monthly_income"] = 1e9
    synthetic.loc[train[:7], ["monthly_income", "department"]] = np.nan
    x = models.design(synthetic, plan, name)
    assert set(x).isdisjoint({"id", "employee_id", "exit_date", "attrition", "exit_interview",
                              "new_outcome_proxy", "job_level"})
    if name.endswith(models.REDUCED):
        assert set(x).isdisjoint(SENSITIVE)
    model = models.pipeline(name, x.columns, plan.seed).fit(x.loc[train], synthetic.attrition.loc[train])
    assert np.isfinite(model.predict_proba(x.loc[valid])).all()
    if name == models.PRIOR:
        assert model.class_prior_[1] == synthetic.attrition.loc[train].mean()
        return
    check_preprocessing(model, x, train)
    cat = model["prepare"].named_transformers_["category"]
    ccols = model["prepare"].transformers_[1][2]
    assert "ValidationOnly" not in cat["encode"].categories_[ccols.index("department")]


def check_preprocessing(model, x, train):
    prep = model["prepare"]
    assert list(prep.feature_names_in_) == list(x)
    (_, num, ncols), (_, cat, ccols) = prep.transformers_[:2]
    # Check every learned imputer, scaler and encoder against training rows.
    numeric = x.loc[train, ncols]
    np.testing.assert_allclose(num["fill"].statistics_, numeric.median())
    if "scale" in num.named_steps:
        filled = numeric.fillna(numeric.median()).to_numpy(dtype=float)
        assert num["scale"].n_samples_seen_ == len(train)
        np.testing.assert_allclose(num["scale"].mean_, filled.mean(axis=0))
        np.testing.assert_allclose(num["scale"].var_, filled.var(axis=0))
    for i, col in enumerate(ccols):
        values = x.loc[train, col].dropna()
        assert cat["fill"].statistics_[i] == values.mode().iat[0]
        assert set(cat["encode"].categories_[i]) == set(values)


def test_real_folds_and_final_fit_use_only_training_rows(synthetic, monkeypatch):
    plan = split(synthetic)
    synthetic["department"] = synthetic.department.cat.add_categories(["HoldoutOnly", "FoldOnly"])
    synthetic.loc[plan.holdout, "department"] = "HoldoutOnly"
    synthetic.loc[plan.holdout, "monthly_income"] = 1e7
    synthetic.loc[plan.folds[0][1], "department"] = "FoldOnly"
    synthetic.loc[plan.folds[0][1], "monthly_income"] = 1e5
    synthetic.loc[plan.dev[:5], ["monthly_income", "department"]] = np.nan
    created = {name: [] for name in models.CANDIDATES}
    factory = models.pipeline

    def observe(name, columns, seed):
        model = factory(name, columns, seed)
        created[name].append(model)
        return model

    monkeypatch.setattr(models, "pipeline", observe)
    result = models.compare(synthetic, plan)
    for name, pipelines in created.items():
        x = models.design(synthetic, plan, name)
        for model, (train, _) in zip(pipelines, plan.folds, strict=True):
            if name == models.PRIOR:
                assert model.class_prior_[1] == synthetic.attrition.loc[train].mean()
            else:
                check_preprocessing(model, x, train)

    weights = pd.concat([
        pd.Series(m["model"].coef_[0], index=m["prepare"].get_feature_names_out())
        for m in created[models.LOGIT]
    ], axis=1).dropna()
    reported = result.coefficients
    assert set(reported.index) == set(weights.index)
    weights = weights.loc[reported.index]
    np.testing.assert_allclose(reported.weight, weights.mean(axis=1))
    np.testing.assert_array_equal(reported.minimum, weights.min(axis=1))
    np.testing.assert_array_equal(reported.maximum, weights.max(axis=1))

    models.final_predictions(synthetic, plan, models.LOGIT)
    assert len(created[models.LOGIT]) == len(plan.folds) + 1
    check_preprocessing(created[models.LOGIT][-1],
                        models.design(synthetic, plan, models.LOGIT), plan.dev)


def test_identical_assignments_and_replay(synthetic, monkeypatch):
    plan = split(synthetic)
    captured = []
    serialize = models.assignment_bytes

    def observe(folds):
        captured.append(serialize(folds))
        return captured[-1]

    monkeypatch.setattr(models, "assignment_bytes", observe)
    first = models.compare(synthetic, plan)
    again = models.compare(synthetic, split(synthetic, seed=plan.seed))
    assert len(captured) == 2 * len(models.CANDIDATES)
    assert all(raw == serialize(plan.folds) for raw in captured)
    for key in ("scores", "paired", "oof", "coefficients", "importance"):
        pd.testing.assert_frame_equal(getattr(first, key), getattr(again, key), check_exact=True)
    for a, b in zip(diagnostics(synthetic, plan, first), diagnostics(synthetic, plan, again)):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert first.scores.loc[models.PRIOR].eq(.5).all()
    assert set(first.oof.index).isdisjoint(plan.holdout)
    assert np.isfinite(models.final_predictions(synthetic, plan, first.choice)).all()


def test_capacity_keeps_exact_budget_with_ties():
    p = np.full(100, .20)
    selected = capacity(p, 17)
    assert selected.sum() == 10
    np.testing.assert_array_equal(selected, capacity(p, 17))
    metrics = evaluate(np.ones(100), p, selected)
    assert metrics["precision"] == 1 and metrics["recall"] == .1
    assert np.isnan(metrics["AUC"])
