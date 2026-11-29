"""Replication of Chemhaka et al. 2025: how much of their random forest AUC comes from SMOTE before the train/test split?

Role: supporting check (comparison with published work; Zimbabwe 2015, building villages only, cross-validation only).

Settings in configs/chemhaka_replication.yaml, written before running. The paper's 8 features, label-encoded as in the
paper, go through five pipelines:
  A   as described: SMOTE on all rows, then a stratified random 80/20 split, scored on the balanced 20%;
  A2  as described, then 5-fold StratifiedKFold on the SMOTE-balanced rows;
  B   SMOTE inside each training fold only, scored on real women (repeated stratified 5 x 5);
  C   no SMOTE (the same folds as B);
  D   SMOTE inside training folds, village split (5 x 5).
The locked test is spent and is not touched.

Run from the repo root:
  python -m src.survey.chemhaka_replication
"""
from functools import partial

import numpy as np
import pandas as pd
import pyreadstat
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from src.common.evaluate import oof_scores, paired_gain, summarize
from src.common.io import ROOT, load_config, save_results
from src.common.metrics import auroc, bootstrap_ci
from src.common.report import short_commit
from src.common.splits import repeated_stratified, repeated_stratified_grouped
from src.survey.train_baselines import survey_metrics

NAMES = {"dummy": "dummy (prior)", "province_share": "province share (rule, no model)",
         "logistic_regression": "logistic regression", "knn": "K-nearest neighbours", "decision_tree": "decision tree",
         "random_forest": "random forest"}
PAPER = {"knn": {"accuracy": 0.68, "recall": 0.74, "f1": 0.70, "precision": 0.66, "balanced_accuracy": 0.68, "mcc": 0.36},
         "decision_tree": {"accuracy": 0.73, "recall": 0.75, "f1": 0.73, "precision": 0.71, "balanced_accuracy": 0.73,
                           "mcc": 0.46},
         "random_forest": {"accuracy": 0.74, "recall": 0.78, "f1": 0.75, "precision": 0.72, "balanced_accuracy": 0.74,
                           "mcc": 0.48}}
PAPER_AUC = 0.815


def recode(raw, features):
    """The paper's grouped, label-encoded features; rows that cannot be coded become NaN."""
    out = {}
    for name, f in features.items():
        x = raw[f["code"]]
        if "groups" in f:
            lookup = {v: k for k, vs in f["groups"].items() for v in vs}
            out[name] = x.map(lookup)
        elif "cuts" in f:
            out[name] = pd.Series(np.digitize(x, f["cuts"]), index=x.index).where(x.notna())
        else:
            out[name] = x
    return pd.DataFrame(out)


def smote(X, y, k, rng):
    """Oversample class 1 to the size of class 0: each new row is a random class-1 row moved a random fraction of the
    way toward one of its k nearest class-1 neighbours."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    minority = X[y == 1]
    n_new = int((y == 0).sum() - (y == 1).sum())
    if n_new <= 0:
        return X, y
    nn = NearestNeighbors(n_neighbors=k + 1).fit(minority)
    neighbours = nn.kneighbors(minority, return_distance=False)[:, 1:]
    base = rng.integers(0, len(minority), n_new)
    other = neighbours[base, rng.integers(0, k, n_new)]
    new = minority[base] + rng.random((n_new, 1)) * (minority[other] - minority[base])
    return np.vstack([X, new]), np.concatenate([y, np.ones(n_new, dtype=y.dtype)])


class SmoteThen(BaseEstimator, ClassifierMixin):
    """Apply SMOTE to the rows given to fit (the training fold only), then fit a copy of the model."""

    def __init__(self, model, k=5, seed=0):
        self.model, self.k, self.seed = model, k, seed

    def fit(self, X, y):
        Xs, ys = smote(X, y, self.k, np.random.default_rng(self.seed))
        self.fitted_ = clone(self.model).fit(Xs, ys)
        self.classes_ = self.fitted_.classes_
        return self

    def predict_proba(self, X):
        return self.fitted_.predict_proba(X)


class ProvinceShare(BaseEstimator, ClassifierMixin):
    """Rule baseline: each woman's score is the anemic share of training women in her province."""

    def __init__(self, column):
        self.column = column

    def fit(self, X, y):
        c, y = np.round(np.asarray(X)[:, self.column]), np.asarray(y)
        self.share_ = {v: y[c == v].mean() for v in np.unique(c)}
        self.prior_, self.classes_ = y.mean(), np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.array([self.share_.get(v, self.prior_) for v in np.round(np.asarray(X)[:, self.column])])
        return np.column_stack([1 - p, p])


def make(kind, seed, province_col):
    if kind == "dummy":
        return DummyClassifier(strategy="prior")
    if kind == "province_share":
        return ProvinceShare(province_col)
    if kind == "logistic_regression":
        return make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=2000))
    if kind == "knn":
        return KNeighborsClassifier()
    if kind == "decision_tree":
        return DecisionTreeClassifier(random_state=seed)
    if kind == "random_forest":
        return RandomForestClassifier(random_state=seed)
    raise ValueError(kind)


def table4(threshold):
    """The paper's Table 4 metrics on predictions at the threshold."""
    cut = lambda f: (lambda y, s: f(y, (s >= threshold).astype(int)))
    return {"accuracy": cut(accuracy_score), "precision": cut(partial(precision_score, zero_division=0)),
            "recall": cut(recall_score), "f1": cut(partial(f1_score, zero_division=0)),
            "balanced_accuracy": cut(balanced_accuracy_score), "kappa": cut(cohen_kappa_score),
            "mcc": cut(matthews_corrcoef)}


def unpaired_gain(y1, s1, y2, s2, g2, boot, seed):
    """AUROC(s1 on y1) minus AUROC(s2 on y2) on different rows: rows of set 1 and villages of set 2 resampled
    independently."""
    rng = np.random.default_rng(seed)
    _, inv = np.unique(g2, return_inverse=True)
    by_village = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    diffs = []
    for _ in range(boot["n_resamples"]):
        i = rng.integers(0, len(y1), len(y1))
        j = np.concatenate([by_village[v] for v in rng.integers(0, len(by_village), len(by_village))])
        diffs.append(auroc(y1[i], s1[i]) - auroc(y2[j], s2[j]))
    a = (1 - boot["ci"]) / 2
    return {"estimate": auroc(y1, s1) - auroc(y2, s2), "lo": float(np.quantile(diffs, a)),
            "hi": float(np.quantile(diffs, 1 - a))}


def load(cfg):
    feats = cfg["features"]
    cols = sorted({f["code"] for f in feats.values()} | {"v457", cfg["cluster"], cfg["sample"]["require_birth"]})
    raw, _ = pyreadstat.read_dta(ROOT / cfg["file"], usecols=cols)
    locked = pd.read_parquet(ROOT / cfg["locked_villages_from"], columns=["cluster", "locked_test"])
    locked_villages = set(locked.loc[locked.locked_test, "cluster"])
    s = cfg["sample"]
    steps = {"women in the file": pd.Series(True, index=raw.index)}
    steps["with an Hb result"] = steps["women in the file"] & raw.v457.notna()
    steps["at least one birth"] = steps["with an Hb result"] & raw[s["require_birth"]].notna()
    steps["valid BMI"] = steps["at least one birth"] & raw.v445.notna() & (raw.v445 < s["bmi_invalid_from"])
    steps["known occupation"] = steps["valid BMI"] & raw.v717.notna() & ~raw.v717.isin(s["occupation_missing"])
    steps["building villages (locked test left out)"] = (steps["known occupation"]
                                                          & ~raw[cfg["cluster"]].isin(locked_villages))
    keep = steps["building villages (locked test left out)"]
    X = recode(raw[keep], feats)
    assert X.notna().all().all(), f"uncoded values: {X.isna().sum()[X.isna().sum() > 0].to_dict()}"
    y = raw.loc[keep, "v457"].isin(cfg["anemic_levels"]).astype(int).to_numpy()
    funnel = {k: int(v.sum()) for k, v in steps.items()}
    return X, y, raw.loc[keep, cfg["cluster"]].astype(int).to_numpy(), funnel


def main():
    base, cfg = load_config("default"), load_config("chemhaka_replication")
    seed, boot = base["seed"], base["bootstrap"]
    m_real = survey_metrics(load_config("survey"))
    X, y, villages, funnel = load(cfg)
    cols, Xn = list(X.columns), X.to_numpy(dtype=float)
    pc = cols.index("province")
    print(funnel, f"anemic {y.mean():.3f}", flush=True)
    k, models = cfg["smote"]["k_neighbors"], cfg["models"]
    t4 = table4(cfg["threshold"])
    rows, a_scores = [], {}

    # A: SMOTE on everything, then the 80/20 split
    Xs, ys = smote(Xn, y, k, np.random.default_rng(seed))
    tr, te = train_test_split(np.arange(len(ys)), test_size=cfg["test_fraction"], stratify=ys, random_state=seed)
    synthetic_in_test = int((te >= len(y)).sum())
    for kind in models:
        s = make(kind, seed, pc).fit(Xs[tr], ys[tr]).predict_proba(Xs[te])[:, 1]
        a_scores[kind] = s
        mets = {**m_real, **(t4 if kind not in ("dummy", "province_share") else {})}
        rows.append({"pipeline": "A", "model": kind,
                     **{n: bootstrap_ci(f, ys[te], s, boot["n_resamples"], boot["ci"], None, seed)
                        for n, f in mets.items()}})
        print(f"A  {kind}: AUROC {rows[-1]['auroc']['estimate']:.3f}", flush=True)
    # Follow-up, NOT pre-registered (added 2026-11-29 after seeing pipeline A): do the synthetic test rows give
    # themselves away? SMOTE interpolates label codes, so most synthetic rows carry values no real woman can have.
    syn = te >= len(y)
    fake = np.abs(Xs[len(y):] - np.round(Xs[len(y):])) > 1e-9
    followup = {"synthetic_rows_with_non_whole_value": float(fake.any(axis=1).mean()), "models": {}}
    for kind in ("logistic_regression", "random_forest"):
        s, yt = a_scores[kind], ys[te]
        followup["models"][kind] = {
            "auroc_all_test_rows": float(auroc(yt, s)),
            "auroc_real_test_rows_only": bootstrap_ci(auroc, yt[~syn], s[~syn], boot["n_resamples"], boot["ci"],
                                                      None, seed),
            "mean_score_synthetic": float(s[syn].mean()), "mean_score_real_anemic": float(s[~syn][yt[~syn] == 1].mean()),
            "mean_score_real_not_anemic": float(s[~syn][yt[~syn] == 0].mean())}
    spread = {}
    for kind in ("knn", "decision_tree", "random_forest"):
        per = []
        for r in range(cfg["n_repeats"]):
            Xr, yr = smote(Xn, y, k, np.random.default_rng(seed + r))
            a, b = train_test_split(np.arange(len(yr)), test_size=cfg["test_fraction"], stratify=yr,
                                    random_state=seed + r)
            per.append(auroc(yr[b], make(kind, seed + r, pc).fit(Xr[a], yr[a]).predict_proba(Xr[b])[:, 1]))
        spread[kind] = {"mean": float(np.mean(per)), "sd": float(np.std(per)), "per_seed": per}

    # A2: SMOTE on everything, then StratifiedKFold
    folds_a2 = [(0, a, b) for a, b in StratifiedKFold(cfg["n_splits"], shuffle=True, random_state=seed).split(Xs, ys)]
    for kind in ("knn", "decision_tree", "random_forest"):
        s = oof_scores(lambda: make(kind, seed, pc), Xs, ys, folds_a2)[0]
        rows.append({"pipeline": "A2", "model": kind,
                     "auroc": bootstrap_ci(auroc, ys, s, boot["n_resamples"], boot["ci"], None, seed)})

    # B, C, D: real women only in every test fold
    folds = {"B": repeated_stratified(y, cfg["n_splits"], cfg["n_repeats"], seed),
             "D": repeated_stratified_grouped(y, villages, cfg["n_splits"], cfg["n_repeats"], seed)}
    folds["C"] = folds["B"]
    real = {}
    for p in ("B", "C", "D"):
        for kind in models:
            mk = (lambda: make(kind, seed, pc)) if p == "C" else (lambda: SmoteThen(make(kind, seed, pc), k, seed))
            s = oof_scores(mk, Xn, y, folds[p])
            real[p, kind] = s.mean(0)
            mets = {**m_real, **(t4 if p == "B" and kind not in ("dummy", "province_share") else {})}
            rows.append({"pipeline": p, "model": kind,
                         **summarize(y, s, boot["n_resamples"], boot["ci"], seed, villages, mets)})
            print(f"{p}  {kind}: AUROC {rows[-1]['auroc']['estimate']:.3f}", flush=True)

    rf = "random_forest"
    gains = {"A_minus_B": unpaired_gain(ys[te], a_scores[rf], y, real["B", rf], villages, boot, seed),
             "B_minus_C": paired_gain(y, real["B", rf], real["C", rf], villages, boot, seed),
             "B_minus_D": paired_gain(y, real["B", rf], real["D", rf], villages, boot, seed)}
    info = {"funnel": funnel, "women": int(len(y)), "villages": int(len(set(villages))),
            "anemic_share": float(y.mean()), "smote_rows_added": int(len(ys) - len(y)),
            "test_rows_A": int(len(te)), "synthetic_rows_in_test_A": synthetic_in_test,
            "paper": {"women": 5412, "anemic_share": 0.241, "rf_auc": PAPER_AUC, "table4": PAPER}}
    path = save_results("chemhaka_replication", {"info": info, "rows": rows, "spread_A": spread, "gains": gains,
                                                    "followup_not_preregistered": followup},
                        {"default": base, "chemhaka_replication": cfg})
    write_report(path, info, rows, spread, gains, followup)


def write_report(path, info, rows, spread, gains, followup):
    c = lambda d: f"{d['estimate']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"
    g = lambda d: f"{d['estimate']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
    get = lambda p, m: next(r for r in rows if r["pipeline"] == p and r["model"] == m)
    lines = [
        "# Replicating Chemhaka et al. 2025: SMOTE before the split",
        "",
        f"Generated by `python -m src.survey.chemhaka_replication` at commit `{short_commit(path)}`; settings in "
        "`configs/chemhaka_replication.yaml`, written before running.",
        "",
        "- **Paper:** Chemhaka et al., *Discover Public Health* 22:142 (2025), doi:10.1186/s12982-025-00524-7. Random "
        f"forest AUC {PAPER_AUC} on Zimbabwe 2015 women; as described, SMOTE was applied to the dataset before an 80/20 "
        "split. The paper does not say SMOTE was limited to the training set.",
        f"- **Data:** Zimbabwe 2015, {info['women']:,} women in {info['villages']} building villages "
        f"({info['anemic_share']:.1%} anemic); the paper used 5,412 women (24.1% anemic, weighted). The locked test is "
        "spent and not touched. Anemia = DHS `v457` 1-3: adjusted Hb < 12.0 g/dL, or < 11.0 if pregnant.",
        "- **Features:** the paper's 8 (age, marital status, education, wealth, occupation, modern contraception, BMI, "
        "province), grouped and label-encoded as in the paper. Models with scikit-learn defaults (the paper reports no "
        "settings). SMOTE: k = 5, minority oversampled to the majority's size.",
        f"- **CIs:** bootstrap, 2000 resamples. Pipelines B-D resample villages; pipeline A resamples rows, because "
        f"{info['synthetic_rows_in_test_A']:,} of its {info['test_rows_A']:,} test rows are synthetic and belong to no "
        "village.",
        "",
        "## Sample",
        "",
        "| step | women |", "|---|---|", *[f"| {k} | {v:,} |" for k, v in info["funnel"].items()],
        "",
        "## Main result: random forest",
        "",
        "| pipeline | AUROC |", "|---|---|",
        f"| paper (reported) | {PAPER_AUC} |",
        f"| A. as described: SMOTE on all rows, then 80/20 split | {c(get('A', 'random_forest')['auroc'])} |",
        f"| A2. as described, then 5-fold StratifiedKFold | {c(get('A2', 'random_forest')['auroc'])} |",
        f"| B. SMOTE inside training folds, scored on real women | {c(get('B', 'random_forest')['auroc'])} |",
        f"| C. no SMOTE | {c(get('C', 'random_forest')['auroc'])} |",
        f"| D. SMOTE inside training folds, village split | {c(get('D', 'random_forest')['auroc'])} |",
        "",
        "**Pre-registered differences in AUROC (random forest)**",
        "",
        "| comparison | change |", "|---|---|",
        f"| A - B: SMOTE before the split vs inside training only (unpaired) | {g(gains['A_minus_B'])} |",
        f"| B - C: SMOTE inside training vs no SMOTE (paired) | {g(gains['B_minus_C'])} |",
        f"| B - D: random split vs village split (paired) | {g(gains['B_minus_D'])} |",
        "",
        "Spread of pipeline A over 5 SMOTE and split seeds (AUROC mean, SD): " + "; ".join(
            f"{NAMES[kk]} {v['mean']:.3f} ({v['sd']:.3f})" for kk, v in spread.items()) + ".",
        "",
        "## Follow-up (not pre-registered): why pipeline A scores high",
        "",
        "Added on 2026-11-29 after seeing pipeline A, so it explains the result rather than testing it. SMOTE "
        "interpolates between label codes, so a synthetic woman can have, say, education 1.4, which no real woman has. "
        f"{followup['synthetic_rows_with_non_whole_value']:.0%} of the synthetic rows have at least one such value, and "
        "every synthetic row is anemic, so in pipeline A a model can score well by spotting synthetic rows.",
        "",
        "| model (pipeline A) | AUROC, all test rows | AUROC, real test women only | mean score: synthetic | "
        "real anemic | real not anemic |", "|---|---|---|---|---|---|",
        *[f"| {NAMES[kk]} | {v['auroc_all_test_rows']:.3f} | {c(v['auroc_real_test_rows_only'])} | "
          f"{v['mean_score_synthetic']:.2f} | {v['mean_score_real_anemic']:.2f} | {v['mean_score_real_not_anemic']:.2f} |"
          for kk, v in followup["models"].items()],
        "",
        "## The paper's Table 4, side by side (threshold 0.5)",
        "",
        "Pipeline A scores a SMOTE-balanced test set, as the paper appears to; pipeline B scores real women at the real "
        "prevalence.",
        "",
        "| model | metric | paper | A (as described) | B (fixed) |", "|---|---|---|---|---|",
    ]
    for m in ("knn", "decision_tree", "random_forest"):
        for met in ("accuracy", "precision", "recall", "f1", "balanced_accuracy", "mcc"):
            lines.append(f"| {NAMES[m]} | {met} | {PAPER[m][met]:.2f} | {c(get('A', m)[met])} | {c(get('B', m)[met])} |")
    for p, title in (("A", "Pipeline A (as described), all models"), ("B", "Pipeline B (fixed), all models"),
                     ("C", "Pipeline C (no SMOTE), all models"), ("D", "Pipeline D (village split), all models")):
        lines += ["", f"## {title}", "",
                  "| model | AUROC | PR-AUC | Sens @ 90% spec | recall, top 30% | Brier |", "|---|---|---|---|---|---|",
                  *[f"| {NAMES[r['model']]} | {c(r['auroc'])} | {c(r['pr_auc'])} | {c(r['sens_at_90_spec'])} | "
                    f"{c(r['recall_top'])} | {c(r['brier'])} |" for r in rows if r["pipeline"] == p]]
    (ROOT / "reports" / "chemhaka_replication.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
