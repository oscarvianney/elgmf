import numpy as np

from elgmf import config as C


def test_paper_constants():
    assert C.CLASS_NAMES == ["glioma", "meningioma", "notumor", "pituitary"]
    assert C.IMG_SIZE == 224
    assert C.N_FOLDS == 5 and C.SEED == 42
    assert C.VAL_CALIB_RATIO == 0.5
    assert C.FINETUNE_EPOCHS == 15 and C.FINETUNE_PATIENCE == 4 and C.FINETUNE_BATCH == 32
    assert C.FINETUNE_LR == 1e-4
    assert C.CNN_BACKBONES == ["mobilenet_v2", "efficientnet_b0", "squeezenet1_0"]
    assert C.LBP_BLOCK_SIZE == 32 and C.IMG_SIZE // C.LBP_BLOCK_SIZE == 7        # 7 x 7 x 10 = 490 LBP values
    assert C.ALPHA_VALUES == C.BETA_VALUES == [0.0, 0.5, 1.0, 2.0, 5.0]
    assert len(C.THETA_VALUES) == 14
    assert np.isclose(C.THETA_VALUES[0], 0.30) and np.isclose(C.THETA_VALUES[-1], 0.95)
    assert C.MIN_COVERAGE == 0.70


def test_cost_matrix():
    m = C.COST_MATRIX
    assert list(m) == C.CLASS_NAMES
    for i, name in enumerate(C.CLASS_NAMES):
        assert m[name][i] == 0                                  # no cost for the right class
    assert m["glioma"][2] == m["meningioma"][2] == m["pituitary"][2] == 6   # tumour called "notumor"
    assert m["notumor"][0] == m["notumor"][1] == m["notumor"][3] == 3        # healthy called tumour
