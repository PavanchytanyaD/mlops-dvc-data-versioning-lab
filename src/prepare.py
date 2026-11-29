"""Stage 1: split the data in time order. The newest rows are the test set, so the
model is always tested on data that comes after everything it learned from."""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def split(df, test_days):
    """Everything before the last test_days days trains the model; those days test it.
    Two data versions that end on the same day get exactly the same test rows."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    start = df["timestamp"].max().normalize() - pd.Timedelta(days=test_days - 1)
    return df[df["timestamp"] < start], df[df["timestamp"] >= start]


if __name__ == "__main__":
    params = yaml.safe_load((ROOT / "params.yaml").read_text())["prepare"]
    df = pd.read_csv(ROOT / "data" / "electricity.csv", parse_dates=["timestamp"])
    train, test = split(df, params["test_days"])
    out = ROOT / "data" / "prepared"
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    print(f"train {len(train)} rows to {train.timestamp.max()}, test {len(test)} rows from {test.timestamp.min()}")
