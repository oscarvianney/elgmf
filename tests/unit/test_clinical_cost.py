"""Clinical cost of the decisions (scripts/run_clinical_cost.py): the counts by kind of error and the cost must follow
the cost matrix of the paper (tumor classified as no tumor: 6; no tumor classified as a tumor: 3; confusion between two
tumor types: 1)."""
import importlib.util
from pathlib import Path

import numpy as np

from elgmf.config import CLASS_NAMES


def _load_script():
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_clinical_cost.py"
    spec = importlib.util.spec_from_file_location("run_clinical_cost", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _probabilities(pred, n_classes=4):
    """Probabilities whose largest entry is the predicted class."""
    P = np.full((len(pred), n_classes), 0.01)
    P[np.arange(len(pred)), pred] = 0.97
    return P


def test_cost_matrix_of_the_paper():
    m = _load_script()
    C = m.cost_matrix()
    notumor = CLASS_NAMES.index("notumor")
    tumors = [i for i in range(len(CLASS_NAMES)) if i != notumor]
    assert C.shape == (4, 4)
    assert np.all(np.diag(C) == 0)
    for t in tumors:
        assert C[t, notumor] == 6
        assert C[notumor, t] == 3
        for u in tumors:
            if u != t:
                assert C[t, u] == 1


def test_describe_counts_each_kind_of_error_and_the_cost():
    m = _load_script()
    C = m.cost_matrix()
    g, men, n, p = (CLASS_NAMES.index(c) for c in ("glioma", "meningioma", "notumor", "pituitary"))
    y = np.array([g, men, n, p, g, n])
    pred = np.array([n, men, g, p, men, n])      # glioma -> no tumor, no tumor -> glioma, glioma -> meningioma
    P = _probabilities(pred)

    d = m.describe(P, y, C)
    assert d["n"] == 6
    assert d["errors"] == 3
    assert d["tumour_to_notumor"] == 1
    assert d["notumor_to_tumour"] == 1
    assert d["between_tumours"] == 1
    assert d["cost"] == 6 + 3 + 1

    accepted = np.array([False, True, True, True, True, True])      # the tumor -> no tumor error is rejected
    d = m.describe(P, y, C, accepted)
    assert d["n"] == 5
    assert d["errors"] == 2
    assert d["tumour_to_notumor"] == 0
    assert d["cost"] == 3 + 1
    assert abs(d["cost_per_image"] - 4 / 5) < 1e-12
