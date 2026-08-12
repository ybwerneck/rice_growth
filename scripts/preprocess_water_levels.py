"""Build the annual flood-amplitude series from the raw Manaus gauge record.

Reads the raw daily water-level record, picks out the flagged annual maxima and
minima, and derives per-year amplitude (max - min) and its year-to-year
increment. The increment is what the random-walk model in
``amplitude_random_walk.py`` is fitted to.

    data/raw/niveis_manaus.csv  ->  data/processed/annual_amplitude.csv

Run from anywhere:

    python scripts/preprocess_water_levels.py
"""

import pandas as pd

from pathlib import Path

# Repo-root-relative data paths, so these scripts run from anywhere.
REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw" / "niveis_manaus.csv"
PROCESSED = REPO / "data" / "processed" / "annual_amplitude.csv"

# ----------------------------------------------------
# Load dataset
# ----------------------------------------------------

df = pd.read_csv(RAW)

# Parse dates
df["date"] = pd.to_datetime(df["date"])

# ----------------------------------------------------
# Extract annual maxima
# ----------------------------------------------------

annual_max = (
    df[df["max"] == 1]
    [["ano", "nivel", "date"]]
    .rename(columns={
        "nivel": "max_level",
        "date": "max_date"
    })
)

# ----------------------------------------------------
# Extract annual minima
# ----------------------------------------------------

annual_min = (
    df[df["min"] == 1]
    [["ano", "nivel", "date"]]
    .rename(columns={
        "nivel": "min_level",
        "date": "min_date"
    })
)

# ----------------------------------------------------
# Merge and compute amplitude
# ----------------------------------------------------

annual = (
    annual_max
    .merge(annual_min, on="ano")
    .sort_values("ano")
    .reset_index(drop=True)
)

annual["amplitude"] = annual["max_level"] - annual["min_level"]

# Year-to-year increment (used in the random walk model)
annual["delta_amplitude"] = annual["amplitude"].diff()

print(annual.head())

annual.to_csv(PROCESSED, index=False)