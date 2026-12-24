"""Build the offline CC0 notebook and its private Kaggle metadata."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

import nbformat

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from scripts import replay

DEST = ROOT / "dist/kaggle"
FILENAME = "employee_attrition_original.ipynb"
MOUNT = 'Path("/kaggle/input")'
MODULES = ("__init__", "schema", "audit", "models", "metrics", "figures", "report")
TITLE = "Can a 10% Review Find Most Employee Attrition?"
METADATA = {
    "id": "YOUR_USERNAME/" + re.sub(r"[^a-z0-9]+", "-", TITLE.lower()).strip("-"),
    "title": TITLE,
    "code_file": FILENAME,
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_internet": False,
    "dataset_sources": ["uditjain13/employee-attrition-and-hr-analytics-2026"],
    "competition_sources": [],
    "kernel_sources": [],
}

START = '''from pathlib import Path
import os
import sys

ROOT = Path.cwd()
os.environ["MPLCONFIGDIR"] = str(ROOT / ".matplotlib")
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
(ROOT / "attrition").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))'''


def setup(pins):
    return f'''from importlib.metadata import version
from attrition import audit, figures, metrics, models, schema
from attrition.report import Report

assert Path(schema.__file__).resolve() == ROOT / "attrition" / "schema.py"
SOURCE = "original"
INPUT = {MOUNT}
data = schema.load_mounted(
    INPUT, filename="{pins['MEMBER']}",
    csv_sha256="{pins['CSV']}",
    archive_reference="{pins['ARCHIVE']}",
)
df = data.frame
report = Report(data, ROOT)
print("matplotlib", version("matplotlib"))'''


def build(root):
    main = root / "notebooks/employee_attrition.ipynb"
    package = root / "src/attrition"
    book = nbformat.read(main, as_version=4)
    signature = sha256()
    for file in [main, *sorted(package.glob("*.py"))]:
        signature.update(file.name.encode())
        signature.update(file.read_text(encoding="utf8").encode())
    book.metadata["source_sha256"] = signature.hexdigest()
    cells = {c.id: c for c in book.cells}
    for cell in book.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
        else:
            # Drop the local navigation and the optional source instructions.
            cell.source = re.sub(
                r" (The owner has not joined|The optional competition mode|The separate competition path).*",
                "", cell.source)
            cell.source = cell.source.partition(" · [Playground Series")[0].partition("\n\n[Case study]")[0]
    intro = cells["question"]
    intro.source = f"# {TITLE}\n" + intro.source.partition("\n")[2].replace(" These are local measurements.", "")
    intro.source += """

## Run this notebook

Attach **Employee Attrition & HR Analytics 2026** by uditjain13 and run all cells in order.
The following cells write the analysis modules into the working directory. Expand them to read the code.
The loader checks the CSV against its expected SHA-256 fingerprint.
The last decimals can differ across library versions."""
    cells["setup"].source = setup(runpy.run_path(str(package / "_original.py")))
    embedded = [nbformat.v4.new_code_cell(START, id="workspace")]
    for name in MODULES:
        code = (package / f"{name}.py").read_text(encoding="utf8").rstrip()
        embedded.append(nbformat.v4.new_code_cell(
            f"%%writefile attrition/{name}.py\n{code}", id=f"module-{name}",
            metadata={"jupyter": {"source_hidden": True, "outputs_hidden": True},
                      "_kg_hide-input": True, "_kg_hide-output": True}))
    pos = book.cells.index(cells["setup"])
    book.cells[pos:pos] = embedded
    nbformat.validate(book)
    return book


def execute(book, mount, work):
    """Run in an empty working directory. Substitute only the mounted input root."""
    work.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, "-I", "-c",
                    "from importlib.util import find_spec; assert find_spec('attrition') is None"],
                   cwd=work, check=True)
    result = deepcopy(book)
    cell = next(c for c in result.cells if c.id == "setup")
    source = cell.source
    if source.count(MOUNT) != 1:
        raise ValueError("Expected exactly one input root")
    cell.source = source.replace(MOUNT, f"Path({str(mount.resolve())!r})")
    replay.run_kernel(result, work)
    cell.source = source
    result.metadata = deepcopy(book.metadata)
    for c, original in zip(result.cells, book.cells, strict=True):
        c.metadata = deepcopy(original.metadata)
    nbformat.validate(result)
    return result


def write(book, folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / FILENAME).write_text(nbformat.writes(book) + "\n", encoding="utf8", newline="\n")
    (folder / "kernel-metadata.json").write_text(
        json.dumps(METADATA, indent=2) + "\n", encoding="utf8", newline="\n")


def check(root, folder):
    """Compare regenerated cells and source fingerprints independently of execution."""
    expected = build(root)
    actual = nbformat.read(folder / FILENAME, as_version=4)
    for cell in actual.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf8"))
    if actual != expected or meta != METADATA:
        raise ValueError("Kaggle edition is out of date. Regenerate it with scripts/kaggle.py.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true", help="Check an existing edition")
    options.add_argument("--execute", type=Path, metavar="INPUT", help="Run locally on a mounted CSV tree")
    args = parser.parse_args()
    if not args.check:
        book = build(ROOT)
        if args.execute:
            replay.configure()
            with TemporaryDirectory(dir=replay.PRIVATE) as tmp:
                book = execute(book, args.execute, Path(tmp) / "work")
        write(book, DEST)
    check(ROOT, DEST)
    print("PASS - Kaggle files in dist/kaggle match the source")


if __name__ == "__main__":
    main()
