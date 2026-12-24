"""All generated CSVs are synthetic engineering fixtures."""
from itertools import combinations, product
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from attrition import data
from attrition.audit import link_groups, require_disjoint, screen, split
from attrition.models import compare


def test_distinct_profiles_cannot_mask_real_neighbors():
    frame = pd.DataFrame([(1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 1, 2)])
    groups, copies, neighbors = link_groups(frame, list(frame))
    assert groups[0] != groups[1] == groups[2]
    assert (copies, neighbors) == (0, 2)


def test_binary_profiles_with_even_parity_remain_separate():
    frame = pd.DataFrame(row for row in product((0, 1), repeat=10) if sum(row) % 2 == 0)
    groups, copies, neighbors = link_groups(frame, list(frame))
    assert len(set(groups)) == 512
    assert (copies, neighbors) == (0, 0)


def test_signed_zeros_are_exact_copies():
    frame = pd.DataFrame([(0., 0., 15), (-0., -0., 15), (-0., 0., 16)])
    groups, copies, neighbors = link_groups(frame, list(frame))
    assert (len(set(groups)), copies, neighbors) == (1, 1, 3)


def test_single_connected_group_cannot_be_split(synthetic):
    synthetic["employee_id"] = 7
    with pytest.raises(ValueError, match="(?i)cannot split.*one group"):
        split(synthetic)


def brute_force_links(frame, columns):
    """Pairwise value comparison and graph traversal on tiny test fixtures."""
    profiles = [tuple(None if pd.isna(v) else v for v in row)
                for row in frame[columns].itertuples(index=False, name=None)]
    edges = [{i} for i in range(len(frame))]
    neighbors = set()
    for a, b in combinations(range(len(frame)), 2):
        distance = sum(x != y for x, y in zip(profiles[a], profiles[b]))
        near = len(columns) >= 3 and distance == 1
        if near:
            neighbors.update((a, b))
        if distance == 0 or near or frame.employee_id.iat[a] == frame.employee_id.iat[b]:
            edges[a].add(b)
            edges[b].add(a)
    components = []
    for i in range(len(frame)):
        seen, stack = {i}, [i]
        while stack:
            fresh = edges[stack.pop()] - seen
            seen.update(fresh)
            stack.extend(fresh)
        components.append(min(seen))
    return components, len(frame) - len(set(profiles)), len(neighbors)


def test_random_groups_agree_with_brute_force():
    rng = np.random.default_rng(4172)
    for width in range(2, 9):
        for _ in range(10):
            n = int(rng.integers(8, 35))
            frame = pd.DataFrame(rng.choice([1., 0., -0., np.nan, 2.], (n, width)))
            frame[0] = pd.Categorical(rng.choice(["A", "B", None], n))
            columns = list(frame)
            frame["employee_id"] = rng.integers(0, 2 * n, n)
            frame = frame.sample(frac=1, random_state=rng)
            expected, copies, neighbors = brute_force_links(frame, columns)
            groups, actual_copies, actual_neighbors = link_groups(frame, columns)
            first = {}
            assert [first.setdefault(g, i) for i, g in enumerate(groups)] == expected
            assert (actual_copies, actual_neighbors) == (copies, neighbors)


def test_linked_profiles_and_negative_control(synthetic):
    repeated = synthetic.iloc[:60].copy()
    repeated["monthly_income"] += 555
    repeated["job_level"] += 1
    near = synthetic.iloc[60:80].copy()
    near["employee_id"] += 1000
    near["commute_minutes"] += 1
    duplicate = synthetic.iloc[80:110].copy()
    aliases = synthetic.iloc[110:130].copy()
    aliases["employee_id"] += 2000
    df = pd.concat([synthetic, repeated, near, duplicate, aliases], ignore_index=True)
    plan = split(df)
    assert plan.method == "StratifiedGroupKFold"
    assert plan.structure["duplicate full rows"] == 30
    assert plan.structure["one-field neighbor rows"] >= 40
    assert np.array_equal(plan.groups[:130], plan.groups[240:])
    for a, b in ((plan.dev, plan.holdout), *plan.folds):
        require_disjoint(plan.groups, a, b)
        assert set(df.employee_id.iloc[a]).isdisjoint(df.employee_id.iloc[b])
    plain = StratifiedKFold(5, shuffle=True, random_state=plan.seed)
    with pytest.raises(ValueError, match="leaked"):
        for a, b in plain.split(df, df.attrition):
            require_disjoint(plan.groups, a, b)


def test_audit_scope_and_flags(synthetic):
    synthetic["exit_date"] = synthetic.attrition
    synthetic["job_level"] = 1
    synthetic.loc[:8, "monthly_income"] = np.nan
    plan = split(synthetic)
    report = screen(synthetic, plan)
    assert report.loc["exit_date", "review"]
    assert not report.loc["exit_date", "eligible"]
    assert report.loc["job_level", "constant"]
    assert plan.structure["missing cells"] == 9
    synthetic.loc[plan.holdout, "attrition"] ^= 1
    pd.testing.assert_frame_equal(report, screen(synthetic, plan))


@pytest.mark.parametrize("change", ["missing", "target", "age", "employee"])
def test_reject_invalid_schema(synthetic, change):
    if change == "missing":
        synthetic = synthetic.drop(columns="attrition")
    elif change == "target":
        synthetic["attrition"] = 2
    elif change == "age":
        synthetic["age"] = np.inf
    else:
        synthetic["employee_id"] = np.nan
    with pytest.raises(ValueError):
        data.validate(synthetic)


@pytest.mark.parametrize("bad", [
    "attrition,id\n1,0\n2,1", "id,attrition\n1,0", "id,attrition\n1,0\n2,1\n3,1",
    "id,attrition\n2,0\n1,1", "id,attrition\n1,NaN\n2,1", "id,attrition\n1,1.1\n2,1",
    "id,attrition\n1,0\n2,-.1", "id,attrition\n1,0\n1,0", "id,attrition\n1,inf\n2,1",
])
def test_submission_refusal(tmp_path, bad):
    path = tmp_path / "competition-fixture.csv"
    path.write_text(bad, encoding="utf8")
    with pytest.raises(ValueError):
        data.check_submission(path, [1, 2])


def test_valid_submission(tmp_path):
    path = tmp_path / "competition-fixture.csv"
    path.write_text("id,attrition\n1,0\n2,1\n3,0.25\n", encoding="utf8")
    data.check_submission(path, [1, 2, 3])


@pytest.mark.parametrize("token", [
    "0.5_0", "-1e-400", "1.00000000000000001", "０.２５", "1e-1", "+0.5", " 0.5", "0.5 ",
])
def test_reject_non_decimal_or_out_of_range_probability(tmp_path, token):
    path = tmp_path / "competition-fixture.csv"
    path.write_text(f"id,attrition\n1,{token}\n", encoding="utf8")
    with pytest.raises(ValueError):
        data.check_submission(path, [1])


def test_accept_precise_ascii_probabilities(tmp_path):
    path = tmp_path / "competition-fixture.csv"
    path.write_text("id,attrition\n1,0.00000000000000001\n2,0.99999999999999999\n3,1.00\n")
    data.check_submission(path, [1, 2, 3])


@pytest.mark.parametrize("mounted", [True, False])
def test_competition_fixture(synthetic, tmp_path, monkeypatch, mounted):
    monkeypatch.setattr(data, "KAGGLE", tmp_path / "mounted")
    folder = data.KAGGLE if mounted else tmp_path / "data/raw/competition"
    folder.mkdir(parents=True)
    df = synthetic.rename(columns={"employee_id": "id"})
    df.iloc[:200].to_csv(folder / "train.csv", index=False)
    df.iloc[200:].drop(columns="attrition").to_csv(folder / "test.csv", index=False)
    df.iloc[200:][["id", "attrition"]].to_csv(folder / "sample_submission.csv", index=False)
    bundle = data.load(tmp_path, "competition")
    assert len(bundle.fingerprints) == 3 and bundle.source == "competition"
    assert bundle.test_overlap == {"id": 0, "identical predictors": 0}
    assert "id" not in data.predictors(bundle.frame)
    if mounted:
        plan = split(bundle.frame)
        results = compare(bundle.frame, plan)
        assert results.scores.shape == (5, 5)
        assert results.oof.index.equals(bundle.frame.index[plan.dev])


def test_competition_overlap_normalizes_signed_zero(synthetic, tmp_path):
    folder = tmp_path / "data/raw/competition"
    folder.mkdir(parents=True)
    df = synthetic.rename(columns={"employee_id": "id"})
    df.loc[0, "commute_minutes"] = 0.
    df.to_csv(folder / "train.csv", index=False)
    probe = df.iloc[:1].drop(columns="attrition").assign(id=999, commute_minutes=-0.)
    probe.to_csv(folder / "test.csv", index=False)
    (folder / "sample_submission.csv").write_text("id,attrition\n999,0.5\n")
    assert data.load(tmp_path, "competition").test_overlap["identical predictors"] == 1


def test_untrusted_archive_refused_before_extraction(tmp_path):
    folder = tmp_path / "data/raw/original-cc0"
    folder.mkdir(parents=True)
    (folder / "archive.zip").write_bytes(b"synthetic invalid archive fixture")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        data.load(tmp_path)
    assert not (folder / "extracted").exists()


@pytest.mark.original
def test_original_pins_and_tamper(tmp_path):
    rel = Path("data/raw/original-cc0")
    folder = tmp_path / rel
    folder.mkdir(parents=True)
    archive = folder / "archive.zip"
    shutil.copyfile(Path(__file__).resolve().parents[1] / rel / "archive.zip", archive)
    assert data.load(tmp_path).frame.shape == (5000, 29)
    csv = folder / "extracted" / data._original.MEMBER
    csv.write_bytes(csv.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch for original employee"):
        data.load(tmp_path)
    archive.write_bytes(archive.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch for original archive"):
        data.load(tmp_path)
