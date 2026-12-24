"""Execute twice in clean isolated kernels and compare all displayed numerical tables."""
import argparse
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "notebooks" / "employee_attrition.ipynb"
PRIVATE = ROOT / ".private"


def configure():
    for var in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[var] = "1"
    for var in ["MPLCONFIGDIR", "IPYTHONDIR", "JUPYTER_CONFIG_DIR", "JUPYTER_RUNTIME_DIR",
                "JUPYTER_DATA_DIR", "TMP", "TEMP", "TMPDIR"]:
        directory = PRIVATE / "kernel" / var.lower()
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[var] = str(directory)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"


def run_kernel(book, directory):
    """Clear saved outputs and run every cell in a fresh isolated Python process."""
    from jupyter_client import KernelManager
    from nbclient import NotebookClient

    for cell in book.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    km = KernelManager(kernel_name="python3")
    km.kernel_spec.argv = [sys.executable, "-I", "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(book, km=km, timeout=600, record_timing=False,
                            resources={"metadata": {"path": str(directory)}})
    try:
        client.execute()
    finally:
        if km.has_kernel:
            km.shutdown_kernel(now=True)
        km.cleanup_resources()


def execute():
    import nbformat

    book = nbformat.read(BOOK, as_version=4)
    source_cells = [c.source for c in book.cells if c.cell_type == "code" and "SOURCE =" in c.source]
    if len(source_cells) != 1 or 'SOURCE = "original"' not in source_cells[0]:
        raise ValueError("The release replay only accepts the original CC0 mode.")
    run_kernel(book, BOOK.parent)

    book.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.12"}}
    text = []
    images = 0
    for c in book.cells:
        c.metadata = {}
        if c.cell_type == "code":
            if c.execution_count is None:
                raise ValueError("Unexecuted cell")
            outputs, c.outputs = c.outputs, []
            for out in outputs:
                if out.output_type == "stream":
                    if out.name != "stdout":
                        raise ValueError("Unexpected kernel diagnostics: " + out.text)
                    text.append(out.text)
                    # Kernel flush timing can split a single block of printed text.
                    if c.outputs and c.outputs[-1].output_type == "stream":
                        c.outputs[-1].text += out.text
                        continue
                elif out.output_type == "display_data":
                    if "image/png" in out.data:
                        images += 1
                        out.data["text/plain"] = "Original CC0 synthetic figure"
                        out.metadata = {"image/png": {"width": 900}}
                    elif "text/html" in out.data and "ORIGINAL" in out.data["text/html"]:
                        out.data["text/plain"] = "Original CC0 synthetic table"
                        out.metadata = {}
                    else:
                        raise ValueError("Unexpected or unlabelled display")
                else:
                    raise ValueError("Unexpected output type")
                c.outputs.append(out)
    digest = re.findall(r"original metrics SHA-256 ([0-9a-f]{64})", "".join(text))
    if len(digest) != 1 or images != 3:
        raise ValueError("Missing results or figures")
    nbformat.validate(book)
    content = nbformat.writes(book)
    if re.search(r"(?i)(\b[a-z]:[\\/]|/users/|/home/|\.private/|file://|\.venv[\\/])", content):
        raise ValueError("Local path in notebook")
    return digest[0], content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh the executed original notebook")
    args = parser.parse_args()
    configure()
    first, _ = execute()
    print("original - clean kernel 1", first, flush=True)
    second, book = execute()
    print("original - clean kernel 2", second)
    if first != second:
        raise ValueError("Metrics differ across clean kernels.")
    if args.write:
        BOOK.write_text(book + "\n", encoding="utf-8", newline="\n")
    print("PASS - identical original results")


if __name__ == "__main__":
    main()
