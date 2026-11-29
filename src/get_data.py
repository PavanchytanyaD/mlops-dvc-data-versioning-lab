"""Builds data/electricity.csv from the Elec2 electricity dataset on OpenML.

Each data version in this repo was made with this script:
    v1: python src/get_data.py --until 1996-12-31
    v2: python src/get_data.py --until 1997-12-31
    v3: python src/get_data.py
    v4: python src/get_data.py --drop-victoria-filler
"""
import argparse
import io
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://www.openml.org/data/download/2419/electricity-normalized.arff"
OUT = Path(__file__).resolve().parents[1] / "data" / "electricity.csv"
START = pd.Timestamp("1996-05-07")          # first row: 7 May 1996, 00:00
VICTORIA_DATA_START = "1997-05-05"          # Victoria columns are a filled-in constant before this


def read_arff(text):
    lines = text.splitlines()
    columns = [line.split()[1] for line in lines if line.lower().startswith("@attribute")]
    start = next(i for i, line in enumerate(lines) if line.lower().startswith("@data"))
    return pd.read_csv(io.StringIO("\n".join(lines[start + 1:])), header=None, names=columns)


def build(raw, until=None, drop_victoria_filler=False):
    """One row every 30 minutes in time order, so the row number gives the real time."""
    row = np.arange(len(raw))
    df = raw.copy()
    df.insert(0, "timestamp", START + pd.to_timedelta(row // 48, "D") + pd.to_timedelta(row % 48 * 30, "min"))
    df["up"] = (df["class"] == "UP").astype(int)
    df = df.drop(columns=["date", "class"])
    if until:
        df = df[df["timestamp"] < pd.Timestamp(until) + pd.Timedelta(days=1)]
    if drop_victoria_filler:
        df = df[df["timestamp"] >= VICTORIA_DATA_START]
    return df.reset_index(drop=True)


def download(source):
    """Reads the ARFF file from OpenML, or from a local copy if source is a file path.
    OpenML sometimes answers 503 for a while, so the download is retried."""
    if Path(source).exists():
        return Path(source).read_text()
    for attempt in range(5):
        try:
            return urllib.request.urlopen(source).read().decode()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", help="last day to keep, YYYY-MM-DD")
    parser.add_argument("--drop-victoria-filler", action="store_true",
                        help="drop the rows before 5 May 1997, where Victoria's columns are a constant")
    parser.add_argument("--source", default=URL, help="OpenML URL (default) or a local copy of the ARFF file")
    args = parser.parse_args()

    raw = read_arff(download(args.source))
    df = build(raw, args.until, args.drop_victoria_filler)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"{len(df)} rows, {df.timestamp.min()} to {df.timestamp.max()} -> {OUT}")
