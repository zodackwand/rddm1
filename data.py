from pathlib import Path

ROOT = Path(__file__).resolve().parent / "datasets"

DATASETS = ["BIDMC", "CAPNO", "DALIA", "MIMIC-AFib", "WESAD"]

# Raw files go to datasets/<DATASET_NAME>/raw/
SOURCES = {
    "WESAD": [
        ("WESAD.zip", "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download"),
    ],
    "DALIA": [
        ("ppg_dalia.zip", "https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip"),
    ],
    "CAPNO": [
        ("capnobase.zip", "https://borealisdata.ca/api/access/dataset/:persistentId/"
                          "?persistentId=doi:10.5683/SP2/NLB8IT&format=original"),
    ],
    "BIDMC": [
        ("bidmc.zip", "https://physionet.org/content/bidmc/get-zip/1.0.0/"),
    ],
    "MIMIC-AFib": [
        ("mimic_perform_af_data.mat",
         "https://zenodo.org/records/6973963/files/mimic_perform_af_data.mat?download=1"),
        ("mimic_perform_non_af_data.mat",
         "https://zenodo.org/records/6973963/files/mimic_perform_non_af_data.mat?download=1"),
    ],
}

# Unseen datasets for external evaluation only; not in DATASETS, so training and preprocessing ignore them.
# Download: python download.py WildPPG PTT-PPG
EXTERNAL_DATASETS = ["WildPPG", "PTT-PPG"]

# WildPPG (NeurIPS 2024): 16 participants, one .mat per participant (~1.1-1.4 GB each, 19.6 GB total)
_WILDPPG_URL = "https://polybox.ethz.ch/public.php/dav/files/NWTuyNojU7aya1y/data/"
_WILDPPG_IDS = ["an0", "e61", "fex", "k2s", "kjd", "l38", "n31", "ngh",
                "p5d", "p9p", "qm9", "ssx", "trh", "tz8", "u7y", "w4p"]
SOURCES["WildPPG"] = [(f"WildPPG_Part_{i}.mat", f"{_WILDPPG_URL}WildPPG_Part_{i}.mat") for i in _WILDPPG_IDS]

# PTT-PPG (PhysioNet 1.1.0): 22 subjects x {sit, walk, run}, WFDB; the csv/ copy of the same data is skipped
_PTT_URL = "https://physionet.org/files/pulse-transit-time-ppg/1.1.0/"
_PTT_RECORDS = [f"s{s}_{a}" for s in range(1, 23) for a in ["sit", "walk", "run"]]
SOURCES["PTT-PPG"] = [(f, _PTT_URL + f) for f in ["RECORDS", "README.txt", "SHA256SUMS.txt"]] + [
    (f"{r}.{ext}", f"{_PTT_URL}{r}.{ext}") for r in _PTT_RECORDS for ext in ["hea", "dat", "atr"]]


def get_raw_dir(name):
    return ROOT / name / "raw"
