
#!/usr/bin/env python3

import pandas as pd
import shutil
from pathlib import Path

# ==========================================
# DIRECTORIES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

STRUCTURE_DIR = BASE_DIR / "structures"
OUTPUT_DIR = BASE_DIR / "output"

CSV_FILE = OUTPUT_DIR / "qmof_descriptors.csv"
ERROR_FILE = OUTPUT_DIR / "zeopp_errors.csv"

FAILED_DIR = BASE_DIR / "failed_structures"

FAILED_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# LOAD RESULTS
# ==========================================

print("=" * 60)
print("QMOF FAILED STRUCTURE CLEANUP")
print("=" * 60)

if not CSV_FILE.exists():
    raise FileNotFoundError(f"Missing descriptor file: {CSV_FILE}")

df = pd.read_csv(CSV_FILE)

initial_count = len(df)

print(f"Initial descriptor records: {initial_count}")

# ==========================================
# IDENTIFY FAILED MOFS
# ==========================================

failed = df[
    df["status"].astype(str).str.startswith("failed")
].copy()

# Also identify incomplete or missing calculations
successful = df[
    df["status"] == "success"
].copy()

failed_paths = set(failed["cif_path"].dropna())

print(f"Failed MOFs: {len(failed)}")
print(f"Successful MOFs: {len(successful)}")

# ==========================================
# MOVE FAILED CIF FILES
# ==========================================

moved_count = 0
missing_count = 0

for relative_path in failed_paths:

    source = STRUCTURE_DIR / relative_path

    if not source.exists():
        missing_count += 1
        print(f"Missing CIF: {relative_path}")
        continue

    destination = FAILED_DIR / relative_path

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.move(str(source), str(destination))

    moved_count += 1

# ==========================================
# CREATE CLEAN DATASET
# ==========================================

clean = successful.dropna(
    subset=["surface_area", "pore_volume"]
).copy()

clean = clean[
    (clean["surface_area"] >= 0) &
    (clean["pore_volume"] >= 0)
].copy()

clean_file = OUTPUT_DIR / "qmof_descriptors_clean.csv"

clean.to_csv(clean_file, index=False)

# ==========================================
# SAVE REMOVAL RECORD
# ==========================================

failed.to_csv(
    OUTPUT_DIR / "removed_mofs.csv",
    index=False
)

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("CLEANUP SUMMARY")
print("=" * 60)

print(f"Original descriptor records: {initial_count}")
print(f"Failed MOFs identified: {len(failed)}")
print(f"CIF files moved: {moved_count}")
print(f"CIF files already missing: {missing_count}")
print(f"Clean MOFs remaining: {len(clean)}")

print(f"\nClean dataset: {clean_file}")
print(f"Failed CIF directory: {FAILED_DIR}")
print(f"Removal record: {OUTPUT_DIR / 'removed_mofs.csv'}")

print("\nCLEANUP COMPLETE")
