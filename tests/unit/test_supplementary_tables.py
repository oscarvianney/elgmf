"""Table S6 of the supplement (scripts/make_supplementary_tables.py): the hyperparameters chosen in each fold are read from
the file results/hyperparameters.csv kept in the repository when the log of the pipeline and the saved classifiers are
absent, and the file is read back as written."""
import importlib.util
from pathlib import Path

import pandas as pd


def _load_script():
    path = Path(__file__).resolve().parents[2] / "scripts" / "make_supplementary_tables.py"
    spec = importlib.util.spec_from_file_location("make_supplementary_tables", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _values():
    val = {"lbp_knn": [3.0] * 5, "mobilenet_svm": [1.0, 1.0, 100.0, 10.0, 0.1],
           "efficientnet_svm": [10.0, 0.1, 1.0, 0.1, 0.1], "squeezenet_svm": [10.0, 10.0, 10.0, 10.0, 1.0]}
    return val, ["256, 128"] * 5


def test_round_trip_of_the_hyperparameter_file(tmp_path):
    m = _load_script()
    val, hidden = _values()
    path = tmp_path / "hyperparameters.csv"
    m._hyperparameter_table(val, hidden).to_csv(path, index=False)
    read_val, read_hidden = m._hyperparameters_from_csv(str(path))
    assert read_val == val and read_hidden == hidden


def test_the_file_of_the_repository_holds_the_five_folds():
    m = _load_script()
    found = m._hyperparameters_from_csv()
    assert found is not None
    val, hidden = found
    assert all(len(v) == 5 for v in val.values()) and len(hidden) == 5
    assert set(val["lbp_knn"]) <= {3.0, 5.0, 7.0, 11.0, 15.0}
    for e in ("mobilenet_svm", "efficientnet_svm", "squeezenet_svm"):
        assert set(val[e]) <= {0.1, 1.0, 10.0, 100.0}


def test_a_missing_or_incomplete_file_is_refused(tmp_path):
    m = _load_script()
    assert m._hyperparameters_from_csv(str(tmp_path / "absent.csv")) is None
    val, hidden = _values()
    table = m._hyperparameter_table(val, hidden)
    table.iloc[:4].to_csv(tmp_path / "four_folds.csv", index=False)
    assert m._hyperparameters_from_csv(str(tmp_path / "four_folds.csv")) is None
    table.rename(columns={"mobilenet_C": "C"}).to_csv(tmp_path / "other_columns.csv", index=False)
    assert m._hyperparameters_from_csv(str(tmp_path / "other_columns.csv")) is None
