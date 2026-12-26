"""CPU regression replay using external V33 features and assignments."""
import csv, subprocess, sys
from pathlib import Path
from decimal import Decimal

if not __debug__:
    raise SystemExit("Run without -O")
source = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve() / "03_Data"
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=False)

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(path, rows, keys):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def run(script, *args):
    subprocess.run([sys.executable, "-B", source / script, *args], cwd=out, check=True)

reference = root / "Weight/capture_predictions.csv"
rows = read(reference)
cols = [k for k in rows[0] if k.startswith("Pred_")]
assert len(cols) == 8 and len(rows) == 520
for row in rows:
    for key in cols:
        row[key] = ""
write(out/"inputs.csv", rows, list(rows[0]))
write(out/"folds.csv", read(root/"Analysis/oof.csv"), ["goose", "fold"])
run("refit_cpu.py", root/"Analysis/refit_features.npz", out/"inputs.csv",
    out/"folds.csv", out/"predictions.csv")
assert (out/"predictions.csv").read_bytes() == reference.read_bytes(), "Capture table mismatch"
print("PASS 520 x 8 predictions, byte-identical CSV", flush=True)
run("refit_ridge.py", root, out/"ridge")
for path in sorted((out/"ridge").glob("*.csv")):
    folder = {"S14D.csv":"Audit29", "table_s_104d_features_complete.csv":"Geometry"}.get(path.name, "Analysis")
    a, b = read(path), read(root/folder/path.name)
    assert a and len(a) == len(b)
    for x,y in zip(a,b):
        assert list(x) == list(y)
        for key in x:
            if x[key] != y[key]:
                assert Decimal(x[key]) == Decimal(y[key]), (path.name,key)
    print("PASS", path.name, len(a), "rows")
assert len(list((out/"ridge").glob("*.csv"))) == 6
