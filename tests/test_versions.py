"""Checks the four data versions recorded in git (tags data-v1 to data-v4).
Needs the full git history with tags (fetch-depth: 0 in CI)."""
import json
import subprocess

import pytest
import yaml

TAGS = ["data-v1", "data-v2", "data-v3", "data-v4"]


def show(tag, path):
    return subprocess.run(["git", "show", f"{tag}:{path}"], capture_output=True, text=True, check=True).stdout


@pytest.fixture(scope="module")
def versions():
    out = {}
    for tag in TAGS:
        dvc_file = yaml.safe_load(show(tag, "data/electricity.csv.dvc"))["outs"][0]
        out[tag] = {"md5": dvc_file["md5"], "size": dvc_file["size"],
                    "metrics": json.loads(show(tag, "metrics.json"))}
    return out


def test_every_version_has_its_own_data(versions):
    assert len({v["md5"] for v in versions.values()}) == 4


def test_data_grows_then_shrinks_when_filler_is_removed(versions):
    sizes = [versions[t]["size"] for t in TAGS]
    assert sizes[0] < sizes[1] < sizes[2]
    assert sizes[3] < sizes[2]


def test_more_data_gives_a_better_model(versions):
    assert versions["data-v3"]["metrics"]["roc_auc"] > versions["data-v1"]["metrics"]["roc_auc"]


def test_v3_and_v4_are_scored_on_the_same_test_rows(versions):
    for key in ["test_rows", "test_up_rate"]:
        assert versions["data-v3"]["metrics"][key] == versions["data-v4"]["metrics"][key]
