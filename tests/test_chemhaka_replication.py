"""Chemhaka replication (src/survey/chemhaka_replication.py), on made-up data."""
import numpy as np
import pandas as pd


def test_smote_balances_classes_and_only_interpolates_minority_rows():
    from src.survey.chemhaka_replication import smote

    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (80, 2)), rng.normal(5, 0.1, (20, 2))])
    y = np.array([0] * 80 + [1] * 20)
    Xs, ys = smote(X, y, 5, np.random.default_rng(1))
    assert (ys == 0).sum() == (ys == 1).sum() == 80
    assert np.array_equal(Xs[:100], X)                        # the real rows are kept unchanged, in order
    new = Xs[100:]
    lo, hi = X[y == 1].min(0), X[y == 1].max(0)
    assert ((new >= lo - 1e-9) & (new <= hi + 1e-9)).all()    # built only from minority rows


def test_smote_inside_training_never_sees_test_rows():
    """Pipeline B: the model is fit on training rows plus synthetic rows made from training rows only, and every
    real woman gets exactly one out-of-fold score per repeat."""
    from sklearn.linear_model import LogisticRegression

    from src.common.evaluate import oof_scores
    from src.common.splits import repeated_stratified
    from src.survey.chemhaka_replication import SmoteThen

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 3)), (rng.random(200) < 0.25).astype(int)
    seen = []

    class Spy(LogisticRegression):
        def fit(self, X, y):
            seen.append(len(X))
            return super().fit(X, y)

    folds = repeated_stratified(y, 5, 2, 0)
    s = oof_scores(lambda: SmoteThen(Spy(), 5, 0), X, y, folds)
    assert s.shape == (2, 200) and not np.isnan(s).any()
    for (_, tr, _), n in zip(folds, seen):                     # balanced copy of the training rows only
        assert n == 2 * (y[tr] == 0).sum()


def test_recode_follows_the_config_groups():
    from src.common.io import load_config
    from src.survey.chemhaka_replication import recode

    feats = load_config("chemhaka_replication")["features"]
    raw = pd.DataFrame({"v013": [1, 3, 7], "v502": [0, 1, 2], "v106": [0, 2, 3], "v190": [2, 3, 5],
                        "v717": [0, 9, 96], "v313": [3, 0, 2], "v445": [1700, 1850, 3000], "v024": [1, 6, 10]})
    X = recode(raw, feats)
    assert X.age.tolist() == [0, 1, 2]
    assert X.married.tolist() == [0, 1, 0]
    assert X.education.tolist() == [0, 1, 2]
    assert X.wealth.tolist() == [0, 1, 2]
    assert X.occupation.tolist() == [0, 1, 4]
    assert X.modern_contraception.tolist() == [1, 0, 0]
    assert X.bmi.tolist() == [0, 1, 2]                          # 18.50 is in the normal group
    assert X.province.tolist() == [1, 6, 10]
