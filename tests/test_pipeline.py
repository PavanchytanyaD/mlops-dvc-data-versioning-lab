import numpy as np
import pandas as pd
import pytest

import get_data
from evaluate import evaluate
from prepare import split
from train import FEATURES, TARGET, train_model

ARFF = """@relation elec
@attribute date numeric
@attribute day numeric
@attribute period numeric
@attribute nswprice numeric
@attribute nswdemand numeric
@attribute vicprice numeric
@attribute vicdemand numeric
@attribute transfer numeric
@attribute class {UP,DOWN}
@data
"""


def fake_raw(days):
    rows = days * 48
    rng = np.random.default_rng(0)
    body = "\n".join(
        f"0,{2 + (i // 48) % 7},{(i % 48) / 47:.4f},{rng.random():.4f},{rng.random():.4f},"
        f"{rng.random():.4f},{rng.random():.4f},{rng.random():.4f},{'UP' if i % 3 else 'DOWN'}"
        for i in range(rows))
    return get_data.read_arff(ARFF + body)


def test_timestamps_are_rebuilt_from_row_order():
    df = get_data.build(fake_raw(3))
    assert df["timestamp"].iloc[0] == pd.Timestamp("1996-05-07 00:00")
    assert df["timestamp"].iloc[-1] == pd.Timestamp("1996-05-09 23:30")
    assert df["timestamp"].diff().dropna().eq(pd.Timedelta("30min")).all()
    assert set(df["up"]) == {0, 1} and "class" not in df and "date" not in df


def test_until_keeps_whole_last_day():
    df = get_data.build(fake_raw(3), until="1996-05-08")
    assert df["timestamp"].max() == pd.Timestamp("1996-05-08 23:30")


def test_drop_victoria_filler():
    df = get_data.build(fake_raw(400), drop_victoria_filler=True)
    assert df["timestamp"].min() == pd.Timestamp(get_data.VICTORIA_DATA_START)


def test_split_uses_the_last_days_and_does_not_overlap():
    df = get_data.build(fake_raw(30))
    train, test = split(df, test_days=10)
    assert len(test) == 10 * 48
    assert train["timestamp"].max() < test["timestamp"].min()
    assert len(train) + len(test) == len(df)


def test_same_end_date_gives_same_test_rows():
    full = get_data.build(fake_raw(30))
    shorter = full[full["timestamp"] >= "1996-05-15"]
    a, b = split(full, 7)[1], split(shorter, 7)[1]
    assert a.reset_index(drop=True).equals(b.reset_index(drop=True))


@pytest.fixture(scope="module")
def trained():
    df = get_data.build(fake_raw(20))
    train, test = split(df, 5)
    params = {"max_iter": 20, "learning_rate": 0.1, "max_leaf_nodes": 7, "random_state": 0}
    return train_model(train, params), test


def test_evaluate_outputs(trained):
    model, test = trained
    metrics, roc, predictions = evaluate(model, test)
    assert 0 <= metrics["roc_auc"] <= 1 and metrics["test_rows"] == len(test)
    assert list(roc.columns) == ["fpr", "tpr"] and roc["tpr"].iloc[-1] == 1
    assert len(predictions) == len(test) and set(predictions.columns) == {"actual", "predicted"}
    assert set(FEATURES) <= set(test.columns) and TARGET in test
