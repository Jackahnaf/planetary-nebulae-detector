
import pandas as pd
import math
from pathlib import Path

# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "input" / "qmof_descriptors.csv"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# SCREENING PARAMETERS
# ==========================================

SURFACE_AREA_COLUMN = "surface_area"
PORE_VOLUME_COLUMN = "pore_volume"

RETAIN_PERCENT = 0.05

# ==========================================
# LOAD DATA
# ==========================================

print("=" * 60, flush=True)
print("QMOF SEQUENTIAL SCREENING", flush=True)
print("=" * 60, flush=True)

df = pd.read_csv(INPUT_FILE)

initial_count = len(df)

print(f"Initial QMOF structures: {initial_count}", flush=True)

# Check columns
for col in [SURFACE_AREA_COLUMN, PORE_VOLUME_COLUMN]:
    if col not in df.columns:
        raise ValueError(
            f"Missing column: {col}. "
            f"Available columns: {list(df.columns)}"
        )

# Convert descriptors to numeric values
for col in [SURFACE_AREA_COLUMN, PORE_VOLUME_COLUMN]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ==========================================
# ROUND 1: SURFACE AREA
# ==========================================

print("\nROUND 1: SURFACE AREA", flush=True)

round1_input = df.dropna(
    subset=[SURFACE_AREA_COLUMN]
).copy()

round1_count = math.ceil(
    len(round1_input) * RETAIN_PERCENT
)

round1 = round1_input.nlargest(
    round1_count,
    SURFACE_AREA_COLUMN
).copy()

round1.to_csv(
    OUTPUT_DIR / "round1_surface_area.csv",
    index=False
)

print(f"Starting structures: {initial_count}", flush=True)
print(f"Structures with surface area: {len(round1_input)}", flush=True)
print(f"Structures retained: {len(round1)}", flush=True)
print(f"Structures removed: {initial_count - len(round1)}", flush=True)
print(
    f"Minimum retained surface area: "
    f"{round1[SURFACE_AREA_COLUMN].min()}",
    flush=True
)

# ==========================================
# ROUND 2: PORE VOLUME
# ==========================================

print("\nROUND 2: PORE VOLUME", flush=True)

round2_input = round1.dropna(
    subset=[PORE_VOLUME_COLUMN]
).copy()

round2_count = math.ceil(
    len(round2_input) * RETAIN_PERCENT
)

round2 = round2_input.nlargest(
    round2_count,
    PORE_VOLUME_COLUMN
).copy()

round2.to_csv(
    OUTPUT_DIR / "round2_pore_volume.csv",
    index=False
)

print(f"Structures entering Round 2: {len(round1)}", flush=True)
print(f"Structures with pore volume: {len(round2_input)}", flush=True)
print(f"Structures retained: {len(round2)}", flush=True)
print(f"Structures removed: {len(round1) - len(round2)}", flush=True)
print(
    f"Minimum retained pore volume: "
    f"{round2[PORE_VOLUME_COLUMN].min()}",
    flush=True
)

# ==========================================
# FINAL DATASET
# ==========================================

final_file = OUTPUT_DIR / "qmof_final_screened.csv"

round2.to_csv(final_file, index=False)

print("\n" + "=" * 60, flush=True)
print("FINAL SCREENING SUMMARY", flush=True)
print("=" * 60, flush=True)

print(f"Original QMOF dataset: {initial_count}", flush=True)
print(f"After surface area screening: {len(round1)}", flush=True)
print(f"After pore volume screening: {len(round2)}", flush=True)

print(
    f"\nTOTAL MOFS IN FINAL REDUCED DATASET: {len(round2)}",
    flush=True
)

if initial_count > 0:
    print(
        f"Percentage retained: "
        f"{len(round2) / initial_count * 100:.3f}%",
        flush=True
    )

print(f"\nFinal dataset saved to: {final_file}", flush=True)
print("SCREENING COMPLETE", flush=True)
