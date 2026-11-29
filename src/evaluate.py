"""Stage 3: score the model on the test rows. Writes metrics.json (dvc metrics) and
two CSV files for dvc plots: the ROC curve and the predictions."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

from train import FEATURES, TARGET

ROOT = Path(__file__).resolve().parents[1]


def evaluate(model, test):
    proba = model.predict_proba(test[FEATURES])[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "roc_auc": round(float(roc_auc_score(test[TARGET], proba)), 4),
        "accuracy": round(float(accuracy_score(test[TARGET], pred)), 4),
        "f1": round(float(f1_score(test[TARGET], pred)), 4),
        "test_rows": int(len(test)),
        "test_up_rate": round(float(test[TARGET].mean()), 4),
    }
    fpr, tpr, _ = roc_curve(test[TARGET], proba)
    roc = pd.DataFrame({"fpr": fpr.round(4), "tpr": tpr.round(4)})
    predictions = pd.DataFrame({"actual": test[TARGET].to_numpy(), "predicted": pred})
    return metrics, roc, predictions


if __name__ == "__main__":
    model = joblib.load(ROOT / "model" / "model.joblib")
    test = pd.read_csv(ROOT / "data" / "prepared" / "test.csv")
    metrics, roc, predictions = evaluate(model, test)
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (ROOT / "plots").mkdir(exist_ok=True)
    roc.to_csv(ROOT / "plots" / "roc.csv", index=False)
    predictions.to_csv(ROOT / "plots" / "predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))
