"""The proof-of-concept demos (src/demo) on small made-up sets: the photos carry pallor, the step check flags the planted
handling trace but not clean photos, and SMOTE before the split inflates AUROC."""
import copy

import numpy as np

from src.common.io import load_config
from src.demo import eyelid, survey
from src.eyelid.color_features import color_features

CFG = load_config("demo")
BOOT = {"n_resamples": 300, "ci": 0.95}


def test_eyelid_photo_is_paler_for_lower_hb():
    cfg = CFG["eyelid"] | {"person_sd": 0.0, "lighting_sd": 0.0, "white_balance_sd": 0.0, "pixel_noise_sd": 0.0}
    rng = np.random.default_rng(0)
    redness = {}
    for hb in (7.0, 14.0):
        img = eyelid.eyelid_photo(hb, cfg, rng)
        assert set(np.unique(img[..., 3])) == {0.0, 1.0}  # a cut-out: inside or outside, nothing in between
        redness[hb] = color_features(img[img[..., 3] == 1][:, :3].astype(np.float32))["a_mean"]
    assert redness[7.0] < redness[14.0] - 5


def test_step_check_flags_the_handled_photos_only():
    cfg = copy.deepcopy(CFG["eyelid"]) | {"n_children": 300}
    cfg["cv"] = {"n_splits": 5, "n_repeats": 1}
    out = eyelid.run(cfg, BOOT, seed=42)
    clean, handled = out["sets"]["clean"], out["sets"]["handled"]
    assert not clean["step_at_cutoff"]["flags"]
    assert handled["step_at_cutoff"]["flags"]
    assert out["handling_gain"]["lo"] > 0


def test_smote_adds_only_anemic_rows_between_real_ones():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 5, (200, 3)).astype(float)
    y = (rng.random(200) < 0.25).astype(int)
    Xs, ys = survey.smote(X, y, 5, rng)
    new = Xs[len(X):]
    assert (ys == 0).sum() == (ys == 1).sum() and (ys[len(X):] == 1).all()
    minority = X[y == 1]
    assert (new >= minority.min(0)).all() and (new <= minority.max(0)).all()


def test_smote_before_the_split_inflates_auroc():
    cfg = CFG["survey"] | {"n_villages": 80, "women_per_village": 25}
    X, y, village = survey.women(cfg, np.random.default_rng(42))
    assert 0.15 < y.mean() < 0.40
    leak = survey.smote_leak(X, y, village, cfg, BOOT, seed=42)
    assert leak["synthetic_rows_in_test"] > 0
    assert leak["smote_before_split"]["estimate"] > leak["smote_inside_training"]["estimate"] + 0.15
    assert abs(leak["smote_inside_training"]["estimate"] - leak["no_smote"]["estimate"]) < 0.05
