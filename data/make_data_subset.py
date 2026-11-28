#!/usr/bin/env python3
"""Build a small PTB-XL data package (< 200 MB) for submission.

Usage:  python make_data_subset.py /path/to/ptb-xl-folder [output.zip] [--limit-mb 150]

Contains: ptbxl_database.csv, scp_statements.csv, LICENSE/README if present,
and the 100 Hz WFDB records (.dat/.hea) of the test fold (10), then the
validation fold (9), then folds 8, 7, ... while the zip stays under the limit.
The full dataset is public: https://physionet.org/content/ptb-xl/1.0.3/
"""
import sys, os, zipfile, csv

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args:
    sys.exit(__doc__)
root = args[0]
out = args[1] if len(args) > 1 else "PTBXL_data_subset.zip"
limit = 150
if "--limit-mb" in sys.argv:
    limit = float(sys.argv[sys.argv.index("--limit-mb") + 1])
limit_bytes = limit * 1024 * 1024

db_path = os.path.join(root, "ptbxl_database.csv")
if not os.path.exists(db_path):
    sys.exit(f"ptbxl_database.csv not found in {root}")
rows = list(csv.DictReader(open(db_path, newline="", encoding="utf-8")))
by_fold = {}
for r in rows:
    by_fold.setdefault(int(r["strat_fold"]), []).append(r["filename_lr"])

def size_of(rec):
    t = 0
    for ext in (".dat", ".hea"):
        p = os.path.join(root, rec + ext)
        if os.path.exists(p):
            t += os.path.getsize(p)
    return t

meta = [f for f in ("ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt", "README.md", "SHA256SUMS.txt", "example_physionet.py") if os.path.exists(os.path.join(root, f))]
used = sum(os.path.getsize(os.path.join(root, f)) for f in meta)
chosen_folds, files = [], []
for fold in (10, 9, 8, 7, 6, 5, 4, 3, 2, 1):
    recs = by_fold.get(fold, [])
    add = sum(size_of(r) for r in recs)
    # zip compresses ~25-30%, so count 85% of raw size as a safe estimate
    if used + 0.85 * add > limit_bytes:
        break
    used += 0.85 * add
    chosen_folds.append(fold)
    files += recs
print("folds included:", chosen_folds, "| records:", len(files))
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in meta:
        z.write(os.path.join(root, f), f"ptb-xl/{f}")
    for rec in files:
        for ext in (".dat", ".hea"):
            p = os.path.join(root, rec + ext)
            if os.path.exists(p):
                z.write(p, f"ptb-xl/{rec}{ext}")
    z.writestr("ptb-xl/SUBSET_README.txt",
        "Subset of PTB-XL v1.0.3 (CC BY 4.0), https://physionet.org/content/ptb-xl/1.0.3/ "
        "DOI 10.13026/kfzx-aw45. Contains the metadata files and the 100 Hz records of "
        f"strat_fold(s) {sorted(chosen_folds)}. Download the full dataset from PhysioNet to rerun the notebook.\n")
mb = os.path.getsize(out) / 1024 / 1024
print(f"wrote {out}: {mb:.1f} MB")
if mb > limit + 15:
    print("WARNING: larger than expected; rerun with a smaller --limit-mb")
