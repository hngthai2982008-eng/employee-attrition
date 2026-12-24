"""Read a single pinned CSV in an isolated Python process. No archive paths are used."""
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile

ARCHIVE = "b17ca3312c9cb9d65dec9cc6c5e403cccd835bf38610950c0350ba53563dc11e"
CSV = "46f96a32f09160995ab8e48e990f0d4716b9a00591d8092d1eff42fa2cf7b293"
MEMBER = "employee_attrition_hr_2026.csv"


def check(stream, expected, name):
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for original {name}. Restore the pinned CC0 file.")
    stream.seek(0)


def read_original(folder):
    dest = folder / "extracted"
    csv = dest / MEMBER
    with (folder / "archive.zip").open("rb") as raw:
        check(raw, ARCHIVE, "archive.zip")
        if dest.is_symlink() or dest.is_junction() or csv.is_symlink():
            raise ValueError("Original extraction path must be local and link-free.")
        dest.mkdir(exist_ok=True)
        if not any(dest.iterdir()):
            with ZipFile(raw) as z:
                if z.namelist() != [MEMBER] or z.getinfo(MEMBER).file_size != 715918:
                    raise ValueError("Unexpected original archive contents.")
                payload = z.read(MEMBER)
            with csv.open("xb") as out:
                out.write(payload)
        if set(dest.iterdir()) != {csv}:
            raise ValueError("Use a dedicated original extraction folder for the pinned CSV.")
        with csv.open("rb") as inp:
            check(inp, CSV, MEMBER)
            return inp.read()


if __name__ == "__main__":
    if not sys.flags.isolated:
        raise SystemExit("Use python -I to read the original archive.")
    sys.stdout.buffer.write(read_original(Path(sys.argv[1])))
