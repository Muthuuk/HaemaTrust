"""Download and load the five public datasets used by HaemaTrust.

All sources are public and are fetched from GitHub so the code runs the same in
Colab and locally. Each loader returns a tidy pandas DataFrame (or arrays) and a
short provenance dictionary that the governance agent stores in the audit log.
"""
from __future__ import annotations
import os, subprocess, io
from pathlib import Path
import numpy as np
import pandas as pd
import urllib.request

DATA_DIR = Path(os.environ.get("HAEMATRUST_DATA", Path(__file__).resolve().parent.parent / "data"))
RDATA = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/{}.csv"

SOURCES = {
    "fbc": {"repo": "https://github.com/furkanaltuntabak/Anemia-Types-Classification.git",
            "file": "kodlar/proje.csv",
            "cite": "Anemia Types Classification CBC dataset (Kaggle), GitHub mirror by Altuntabak"},
    "bccd": {"repo": "https://github.com/Shenggan/BCCD_Dataset.git",
             "cite": "BCCD blood-smear dataset (Shenggan, 2017), MIT licence"},
    "golub": {"repo": "https://github.com/IsuruGunarathne/AML-ALL-Classifier.git",
              "cite": "Golub et al. (1999) ALL/AML gene-expression data"},
    "myeloid": {"url": RDATA.format("myeloid"),
                "cite": "R survival::myeloid, perturbed subset of the RATIFY FLT3 AML trial"},
    "mgus2": {"url": RDATA.format("mgus2"),
              "cite": "R survival::mgus2, Mayo Clinic MGUS natural history (Kyle et al., 2002)"},
}


def _clone(repo: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", repo, str(dest)], check=True)
    return dest


def _fetch_csv(url: str, dest: Path) -> pd.DataFrame:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            dest.write_bytes(r.read())
    return pd.read_csv(dest)


FBC_FEATURES = ["WBC", "LYMp", "NEUTp", "LYMn", "NEUTn", "RBC", "HGB", "HCT",
                "MCV", "MCH", "MCHC", "PLT", "PDW", "PCT"]


def load_fbc() -> pd.DataFrame:
    """Full blood count (FBC) records with an anaemia-type label (6 classes)."""
    root = _clone(SOURCES["fbc"]["repo"], DATA_DIR / "fbc")
    df = pd.read_csv(root / SOURCES["fbc"]["file"])
    df = df.drop_duplicates().reset_index(drop=True)   # 45 exact duplicates removed
    return df


def load_bccd():
    """Return the BCCD folder and its bounding-box table (RBC, WBC, platelets)."""
    root = _clone(SOURCES["bccd"]["repo"], DATA_DIR / "bccd")
    boxes = pd.read_csv(root / "test.csv")
    return root / "BCCD" / "JPEGImages", boxes


def load_golub():
    """Golub ALL/AML expression: returns (X_train, y_train, X_test, y_test, gene_names)."""
    root = _clone(SOURCES["golub"]["repo"], DATA_DIR / "golub") / "gene-expression"
    labels = pd.read_csv(root / "actual.csv").set_index("patient")["cancer"]

    def _read(name):
        d = pd.read_csv(root / name)
        genes = d["Gene Description"].astype(str) + " | " + d["Gene Accession Number"].astype(str)
        d = d[[c for c in d.columns if c.strip().isdigit()]]   # drop 'call' columns
        X = d.T
        X.index = X.index.astype(int)
        X.columns = genes.values
        return X.sort_index()
    Xtr, Xte = _read("data_set_ALL_AML_train.csv"), _read("data_set_ALL_AML_independent.csv")
    return Xtr, labels.loc[Xtr.index], Xte, labels.loc[Xte.index], list(Xtr.columns)


def load_myeloid() -> pd.DataFrame:
    """AML trial data: arm A (standard) vs arm B (added FLT3-targeted agent)."""
    df = _fetch_csv(SOURCES["myeloid"]["url"], DATA_DIR / "myeloid.csv")
    df["cr"] = df["crtime"].notna().astype(int)           # complete remission achieved
    df["relapse"] = df["rltime"].notna().astype(int)
    df["transplant"] = df["txtime"].notna().astype(int)
    return df.drop(columns=["rownames"])


def load_mgus2() -> pd.DataFrame:
    """MGUS cohort: progression to plasma-cell malignancy (PCM) over follow-up."""
    df = _fetch_csv(SOURCES["mgus2"]["url"], DATA_DIR / "mgus2.csv")
    return df.drop(columns=["rownames"])
