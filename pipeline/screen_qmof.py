
from pathlib import Path
import math
import pandas as pd

# --------------------------------------------------
# PATHS AND SCREENING SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "output" / "qmof_descriptors_clean.csv"
OUTPUT_DIR = BASE_DIR / "output" / "screening"

SURFACE_AREA_COLUMN = "surface_area"
PORE_VOLUME_COLUMN = "pore_volume"

RETAIN_PERCENT = 0.05

# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}\n"
        "Make sure your descriptor calculations and cleanup are complete."
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    SURFACE_AREA_COLUMN,
    PORE_VOLUME_COLUMN,
    "cif_path"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Convert descriptors to numeric values
df[SURFACE_AREA_COLUMN] = pd.to_numeric(
    df[SURFACE_AREA_COLUMN], errors="coerce"
)

df[PORE_VOLUME_COLUMN] = pd.to_numeric(
    df[PORE_VOLUME_COLUMN], errors="coerce"
)

# Keep only structures with valid, nonnegative descriptors
df = df.dropna(
    subset=[
        SURFACE_AREA_COLUMN,
        PORE_VOLUME_COLUMN,
        "cif_path"
    ]
)

df = df[
    (df[SURFACE_AREA_COLUMN] >= 0) &
    (df[PORE_VOLUME_COLUMN] >= 0)
].copy()

# Remove duplicate CIF entries
df = df.drop_duplicates(subset="cif_path", keep="last")

initial_count = len(df)

if initial_count == 0:
    raise ValueError("No valid MOFs found in the input dataset.")

print("=" * 55)
print("QMOF SEQUENTIAL SCREENING")
print("=" * 55)
print(f"Starting number of valid MOFs: {initial_count}")


# --------------------------------------------------
# ROUND 1: TOP 5% BY SURFACE AREA
# --------------------------------------------------

round1_count = max(1, math.ceil(initial_count * RETAIN_PERCENT))

round1 = (
    df.sort_values(
        by=SURFACE_AREA_COLUMN,
        ascending=False
    )
    .head(round1_count)
    .copy()
)

round1.to_csv(
    OUTPUT_DIR / "round1_surface_area.csv",
    index=False
)

print("\nROUND 1: SURFACE AREA")
print(f"MOFs before screening: {initial_count}")
print(f"MOFs retained: {len(round1)}")
print(f"Highest surface area: {round1[SURFACE_AREA_COLUMN].max():.4f}")
print(f"Lowest retained surface area: {round1[SURFACE_AREA_COLUMN].min():.4f}")


# --------------------------------------------------
# ROUND 2: TOP 5% BY PORE VOLUME
# Applied ONLY to Round 1 survivors
# --------------------------------------------------

round2_count = max(1, math.ceil(len(round1) * RETAIN_PERCENT))

round2 = (
    round1.sort_values(
        by=PORE_VOLUME_COLUMN,
        ascending=False
    )
    .head(round2_count)
    .copy()
)

round2.to_csv(
    OUTPUT_DIR / "round2_pore_volume.csv",
    index=False
)

print("\nROUND 2: PORE VOLUME")
print(f"MOFs before screening: {len(round1)}")
print(f"MOFs retained: {len(round2)}")
print(f"Highest pore volume: {round2[PORE_VOLUME_COLUMN].max():.4f}")
print(f"Lowest retained pore volume: {round2[PORE_VOLUME_COLUMN].min():.4f}")


# --------------------------------------------------
# SAVE FINAL SELECTED CIF LIST
# --------------------------------------------------

final_cif_list = OUTPUT_DIR / "selected_cifs.txt"

with open(final_cif_list, "w") as f:
    for cif_path in round2["cif_path"]:
        f.write(str(cif_path) + "\n")


# --------------------------------------------------
# SAVE FINAL SUMMARY
# --------------------------------------------------

summary = pd.DataFrame({
    "screening_stage": [
        "Initial valid dataset",
        "After surface area screening",
        "After pore volume screening"
    ],
    "number_of_mofs": [
        initial_count,
        len(round1),
        len(round2)
    ]
})

summary.to_csv(
    OUTPUT_DIR / "screening_summary.csv",
    index=False
)

print("\n" + "=" * 55)
print("SCREENING COMPLETE")
print("=" * 55)
print(f"Initial MOFs: {initial_count}")
print(f"After Round 1: {len(round1)}")
print(f"After Round 2: {len(round2)}")
print(f"\nFinal selected CIF list: {final_cif_list}")
print(f"All screening results saved in: {OUTPUT_DIR}")
