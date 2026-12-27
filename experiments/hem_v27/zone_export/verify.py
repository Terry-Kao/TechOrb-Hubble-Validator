"""Compile and exercise only isolated, artificial arrays with a C11 compiler."""
import csv
import io
import subprocess
import sys
import tempfile
from pathlib import Path

HEADER = ["native_index", "source", "delta_ratio", "z", "xe"]


def check_csv(data):
    try:
        rows = list(csv.reader(io.StringIO(data.decode("ascii"), newline=""), strict=True))
    except csv.Error as error:
        raise ValueError("malformed CSV") from error
    if len(rows) != 7 or rows[0] != HEADER or any(len(row) != len(HEADER) for row in rows[1:]):
        raise ValueError("expected the exact five-column header and six complete rows")
    expected = []
    for i, (z, lo, hi) in enumerate([(4, .7, .2), (3, .6, .3), (2, .5, .4)]):
        for source, ratio, value in [("reco1", "1/10", lo), ("reco3", "8/3", hi)]:
            expected.append((str(i), source, ratio, z, value))
    actual = [(i, source, ratio, float(z), float(xe)) for i, source, ratio, z, xe in rows[1:]]
    if actual != expected:
        raise ValueError(actual)


def check_rejections(data):
    header, *rows = data.splitlines()
    cases = {
        "extra column": [line + b",extra" for line in [header, *rows]],
        "extra field": [header, rows[0] + b",extra", *rows[1:]],
        "blank record": [header, b"", *rows],
        "duplicate header": [b"native_index," + header, *[b"9," + row for row in rows]],
        "missing row": [header, *rows[:-1]],
        "swapped zones": [header, rows[1], rows[0], *rows[2:]],
    }
    for name, lines in cases.items():
        try:
            check_csv(b"\n".join(lines) + b"\n")
        except ValueError:
            continue
        raise ValueError("unexpected acceptance: " + name)


here = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "synthetic.exe"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                    "zone_export.c", "test_export.c", "-o", str(exe)], cwd=here, check=True)

    def run():
        return subprocess.check_output([str(exe)], cwd=tmp, timeout=10)

    data = run()
    if data != run():
        raise ValueError("non-repeatable output")
    check_csv(data)
    check_rejections(data)
    # Preserve the verified bytes, including native line endings.
    sys.stdout.buffer.write(data)
