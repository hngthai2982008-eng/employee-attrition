"""Offline checks for the generated original-data notebook."""
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil

import nbformat
import numpy as np
import pytest
from nbclient.exceptions import CellExecutionError

from attrition import _original, data

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "notebooks/employee_attrition.ipynb"
DIST = ROOT / "dist/kaggle"


@pytest.fixture(scope="module")
def edition():
    from scripts import kaggle

    return kaggle


def digest(book):
    text = "".join(o.text for c in book.cells for o in c.get("outputs", []) if o.output_type == "stream")
    found = re.findall(r"original metrics SHA-256 ([a-f0-9]{64})", text)
    assert len(found) == 1
    return found[0]


def test_kaggle_intro_stands_alone(edition):
    intro = edition.build(ROOT).cells[0].source
    assert "local measurements" not in intro.lower()
    assert "the original report" not in intro.lower()


def test_ai_disclosure_in_both_notebooks(edition):
    sentence = "AI assistance contributed to the implementation, test design, analysis, figures and writing."
    assert sentence in (ROOT / "README.md").read_text(encoding="utf8")
    for book in (nbformat.read(MAIN, 4), edition.build(ROOT)):
        prose = "\n".join(c.source for c in book.cells if c.cell_type == "markdown")
        assert prose.count(sentence) == 1


def test_kaggle_title_and_slug(edition, tmp_path):
    book = edition.build(ROOT)
    edition.write(book, tmp_path)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf8"))
    title = meta["title"]
    assert 0 < len(title) <= 50 and "Employee Attrition" in title and "10%" in title
    assert book.cells[0].source.splitlines()[0] == "# " + title
    slug = "-".join(re.findall(r"[a-z0-9]+", title.lower()))
    assert meta["id"] == f"YOUR_USERNAME/{slug}"


def test_module_cells_collapsed_in_both_viewers(edition):
    modules = [c for c in edition.build(ROOT).cells if c.source.startswith("%%writefile ")]
    assert len(modules) == len(edition.MODULES)
    for cell in modules:
        assert cell.metadata["jupyter"]["source_hidden"] is True
        assert cell.metadata["jupyter"]["outputs_hidden"] is True
        assert cell.metadata["_kg_hide-input"] is True
        assert cell.metadata["_kg_hide-output"] is True


def test_readable_self_contained_edition(edition, tmp_path):
    book = edition.build(ROOT)
    edition.write(book, tmp_path)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf8"))
    assert meta["is_private"] is True and not meta["enable_internet"] and not meta["enable_gpu"]
    assert meta["dataset_sources"] == ["uditjain13/employee-attrition-and-hr-analytics-2026"]
    assert not meta["competition_sources"] and not meta["kernel_sources"]
    assert meta["id"].startswith("YOUR_USERNAME/")
    assert (tmp_path / meta["code_file"]).is_file()
    source = "\n".join(c.source for c in book.cells)
    assert source.count("/kaggle/input") == 1 and _original.CSV in source
    for forbidden in ("../", "competition", "playground-series", "pip install", "subprocess",
                      "base64", "archive.zip", "sys.path.append('../src')"):
        assert forbidden not in source.lower()
    by_id = {cell.id: cell.source for cell in book.cells}
    for cell in nbformat.read(MAIN, 4).cells:
        if cell.cell_type == "code" and cell.id != "setup":
            assert by_id[cell.id] == cell.source
    for name in ("audit", "models", "figures", "metrics", "report", "schema"):
        code = (ROOT / f"src/attrition/{name}.py").read_text(encoding="utf8").rstrip()
        assert f"%%writefile attrition/{name}.py\n{code}" in source


@pytest.mark.parametrize("relative", ["src/attrition/models.py", "src/attrition/data.py",
                                       "notebooks/employee_attrition.ipynb"])
def test_stale_edition_is_rejected(edition, tmp_path, relative):
    shutil.copytree(ROOT / "src/attrition", tmp_path / "src/attrition", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "notebooks").mkdir()
    shutil.copyfile(MAIN, tmp_path / "notebooks" / MAIN.name)
    folder = tmp_path / "release"
    edition.write(edition.build(tmp_path), folder)
    edition.check(tmp_path, folder)
    target = tmp_path / relative
    if target.suffix == ".py":
        with target.open("a", encoding="utf8") as f:
            f.write("\n# Synthetic change for a stale export test.\n")
    else:
        main = nbformat.read(target, 4)
        main.cells[0].source += "\nUpdated question"
        nbformat.write(main, target)
    with pytest.raises(ValueError, match="out of date"):
        edition.check(tmp_path, folder)


def test_current_distribution_if_built(edition, tmp_path):
    # The source ZIP omits generated files. Exercise the same check on a fresh build there.
    folder = DIST
    if not folder.exists():
        folder = tmp_path / "release"
        edition.write(edition.build(ROOT), folder)
    edition.check(ROOT, folder)


@pytest.mark.parametrize("changed", [False, True])
def test_bad_mount_stops_in_clean_kernel(edition, tmp_path, changed):
    root = tmp_path / "input"
    root.mkdir()
    if changed:
        (root / _original.MEMBER).write_bytes(b"modified CSV fixture\n")
    with pytest.raises(CellExecutionError) as error:
        edition.execute(edition.build(ROOT), root, tmp_path / "empty")
    assert "Employee Attrition & HR Analytics 2026" in error.value.evalue
    if changed:
        assert "SHA-256" in error.value.evalue
    else:
        assert "Attach" in error.value.evalue


@pytest.mark.original
@pytest.mark.parametrize("subdir", ["dataset", "datasets/owner/dataset/versions/1"])
def test_clean_kernel_matches_original_at_two_depths(edition, tmp_path, subdir):
    data.load(ROOT)
    main = nbformat.read(MAIN, 4)
    src = ROOT / "data/raw/original-cc0/extracted" / _original.MEMBER
    mount = tmp_path / "input"
    (mount / subdir).mkdir(parents=True)
    shutil.copyfile(src, mount / subdir / src.name)
    book = nbformat.read(DIST / edition.FILENAME, 4) if DIST.exists() else edition.build(ROOT)
    before = deepcopy(book)
    work = tmp_path / "empty"
    executed = edition.execute(book, mount, work)
    assert book == before
    assert digest(executed) == digest(main)
    assert [c.source for c in executed.cells] == [c.source for c in book.cells]
    assert (work / "attrition/models.py").is_file()
    assert len(list((work / "docs/figures").glob("original-*.png"))) == 3


def test_binary_brier_across_library_versions():
    # Older scikit-learn lacks the multiclass 'labels' keyword.
    from attrition.metrics import evaluate

    assert evaluate([0, 1], [0.25, 0.75], np.array([False, True]))["Brier"] == 0.0625
