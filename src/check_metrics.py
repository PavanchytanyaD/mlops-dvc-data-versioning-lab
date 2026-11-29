"""Quality gate used in CI: fail when the model is below the minimum in params.yaml."""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    minimum = yaml.safe_load((ROOT / "params.yaml").read_text())["evaluate"]["min_roc_auc"]
    roc_auc = json.loads((ROOT / "metrics.json").read_text())["roc_auc"]
    print(f"ROC-AUC {roc_auc} (minimum {minimum})")
    sys.exit(0 if roc_auc >= minimum else 1)
