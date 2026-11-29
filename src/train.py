"""Stage 2: train a gradient boosting model on the training rows."""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
TARGET = "up"


def train_model(df, params):
    model = HistGradientBoostingClassifier(early_stopping=True, **params)
    return model.fit(df[FEATURES], df[TARGET])


if __name__ == "__main__":
    params = yaml.safe_load((ROOT / "params.yaml").read_text())["train"]
    train = pd.read_csv(ROOT / "data" / "prepared" / "train.csv")
    model = train_model(train, params)
    (ROOT / "model").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "model" / "model.joblib")
    print(f"trained on {len(train)} rows, {model.n_iter_} boosting iterations")
