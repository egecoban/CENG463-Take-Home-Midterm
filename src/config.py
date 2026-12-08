"""Project-wide paths and constants shared by every script."""
from pathlib import Path

SEED = 463  # D-12: fixed before any modelling, never tuned
N_CV_FOLDS = 5  # D-10: stratified K-fold inside the training partition

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_SPLITS = ROOT / "data" / "splits"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

# Raw files (written by src/download_data.py, verified against data/raw/MANIFEST.json)
SUPPORT2_CSV = DATA_RAW / "support2.csv"
EPA_ZIP = DATA_RAW / "epa_vehicles.csv.zip"
MANIFEST = DATA_RAW / "MANIFEST.json"
SUPPORT2_SPLITS = DATA_SPLITS / "support2_splits.json"

for _d in (DATA_RAW, DATA_SPLITS, TABLES, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)
