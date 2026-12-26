"""Compile and exercise only isolated, artificial arrays with a C11 compiler."""
import csv
import io
import subprocess
import tempfile
from pathlib import Path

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
    rows = list(csv.DictReader(io.StringIO(data.decode("ascii"))))
    expected = []
    for i, (z, lo, hi) in enumerate([(4,.7,.2), (3,.6,.3), (2,.5,.4)]):
        for source, ratio, value in [("reco1","1/10",lo), ("reco3","8/3",hi)]:
            expected.append((i,source,ratio,z,value))
    actual = [(int(r["native_index"]),r["source"],r["delta_ratio"],float(r["z"]),float(r["xe"])) for r in rows]
    if actual != expected:
        raise ValueError(actual)
    print(data.decode("ascii"), end="")
