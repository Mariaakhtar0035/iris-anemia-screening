"""Proof of concept, survey side: six routine answers -> risk score -> who gets a blood test, and what happens when
synthetic patients are made before the train/test split. Runs on made-up women, so it needs no DHS data.

Made-up women live in villages. Their answers to six questions (age, pregnancy, wealth, education, contraception,
urban/rural) shift their risk a little, and each village has a shared risk the questions don't see. That gives a weak
signal like the real one.

Part 1, the screen: logistic regression on the six answers, split by village (no village on both sides), next to a
dummy and the "pregnant women first" rule.

Part 2, the leak in Chemhaka et al. 2025: a random forest with SMOTE (synthetic anemic women made by mixing real ones).
As the paper describes it, SMOTE runs on every row before an 80/20 split, so synthetic women whose answers sit between
two real women's (education 1.4, say) end up in the test set, and every one of them is anemic. Done correctly, SMOTE
runs on the training villages only and the test holds real women only. A forest with no SMOTE on the same split is
the reference.

Run from the repo root: python -m src.demo.survey
"""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.cluster_split import assert_no_cluster_overlap, cluster_folds
from src.common.evaluate import oof_scores, summarize
from src.common.io import load_config, save_results
from src.common.metrics import auroc, bootstrap_ci, recall_at_top_fraction
from src.eyelid.report import fmt

QUESTIONS = ["age", "pregnant", "wealth_quintile", "education_level", "modern_contraception",
             "traditional_contraception", "urban"]


def women(cfg, rng):
    """Answers X (columns QUESTIONS), anemia y and village id for every made-up woman."""
    v, k = cfg["n_villages"], cfg["women_per_village"]
    village = np.repeat(np.arange(v), k)
    n = v * k
    method = rng.choice(3, n, p=[0.50, 0.45, 0.05])  # none, modern, traditional
    X = np.column_stack([rng.integers(15, 50, n), rng.random(n) < 0.06, rng.integers(1, 6, n),
                         rng.choice(4, n, p=[0.10, 0.30, 0.45, 0.15]), method == 1, method == 2,
                         np.repeat(rng.random(v) < 0.30, k)]).astype(float)
    b = cfg["log_odds"]
    logit = (np.log(cfg["base_rate"] / (1 - cfg["base_rate"])) + rng.normal(0, cfg["village_sd"], v)[village]
             + b["pregnant"] * X[:, 1] + b["modern_contraception"] * X[:, 4]
             + b["wealth_per_quintile"] * (X[:, 2] - 3) + b["education_per_level"] * (X[:, 3] - 1.5)
             + b["urban"] * X[:, 6] + b["age_per_10_years"] * (X[:, 0] - 30) / 10)
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), village


def smote(X, y, k, rng):
    """Oversample class 1 to the size of class 0: each new row is a random class-1 row moved a random fraction of the
    way toward one of its k nearest class-1 neighbours."""
    # shortcut: copy of smote() in src/survey/chemhaka_replication.py (branch maria-chemhaka-replication); import it
    # from there once that branch is on main.
    minority = X[y == 1]
    n_new = int((y == 0).sum() - (y == 1).sum())
    if n_new <= 0:
        return X, y
    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(minority).kneighbors(minority, return_distance=False)[:, 1:]
    base = rng.integers(0, len(minority), n_new)
    other = neighbours[base, rng.integers(0, k, n_new)]
    new = minority[base] + rng.random((n_new, 1)) * (minority[other] - minority[base])
    return np.vstack([X, new]), np.concatenate([y, np.ones(n_new, dtype=y.dtype)])


def screen(X, y, village, cfg, boot, seed):
    """Part 1: out-of-fold scores, folds split by village, CIs from resampling whole villages."""
    folds = cluster_folds(y, village, cfg["cv"]["n_splits"], cfg["cv"]["n_repeats"], seed)
    logreg = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))  # noqa: E731
    scores = {"dummy": oof_scores(lambda: DummyClassifier(strategy="prior"), X, y, folds),
              "rule: pregnant women first": X[:, QUESTIONS.index("pregnant")],
              "logistic regression, 6 questions": oof_scores(logreg, X, y, folds)}
    out = {m: summarize(y, s, boot["n_resamples"], boot["ci"], seed, groups=village) for m, s in scores.items()}
    found = recall_at_top_fraction(y, scores["logistic regression, 6 questions"].mean(0), cfg["tests_per_100"] / 100)
    return {"models": out, "found_with_tests": found}


def smote_leak(X, y, village, cfg, boot, seed):
    """Part 2: the same random forest, SMOTE before the split (as described) vs inside the training villages only."""
    rng = np.random.default_rng(seed)
    forest = lambda: RandomForestClassifier(random_state=seed, n_jobs=-1)  # noqa: E731, paper's model, defaults

    ci = lambda yy, s, g=None: bootstrap_ci(auroc, yy, s, boot["n_resamples"], boot["ci"], g, seed)  # noqa: E731

    Xs, ys = smote(X, y, cfg["smote_k"], rng)
    tr, te = train_test_split(np.arange(len(ys)), test_size=cfg["test_share"], stratify=ys, random_state=seed)
    before = forest().fit(Xs[tr], ys[tr]).predict_proba(Xs[te])[:, 1]
    out = {"smote_before_split": ci(ys[te], before), "synthetic_rows_in_test": int((te >= len(y)).sum()),
           "test_rows": len(te)}

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=cfg["test_share"], random_state=seed).split(X, y, village))
    assert_no_cluster_overlap(village[tr], village[te])
    Xt, yt = smote(X[tr], y[tr], cfg["smote_k"], rng)
    inside = forest().fit(Xt, yt).predict_proba(X[te])[:, 1]
    plain = forest().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out | {"smote_inside_training": ci(y[te], inside, village[te]), "no_smote": ci(y[te], plain, village[te])}


def report(out, cfg):
    n, anemic = out["n"], out["anemic"]
    per100, tests = 100 * anemic / n, cfg["tests_per_100"]
    s, leak = out["screen"], out["smote"]
    lines = [f"Made-up survey: {n} women in {cfg['n_villages']} villages, {anemic} anemic ({per100:.0f}%). "
             "AUROC [95% CI], 0.5 = coin flip.", "", "Part 1: who to test (split by village)"]
    for m, r in s["models"].items():
        lines.append(f"  {m:34s} AUROC {fmt(r['auroc'])}   PR-AUC {fmt(r['pr_auc'])}   "
                     f"sens at 90% spec {fmt(r['sens_at_90_spec'])}")
    lines += [f"  {tests} tests per 100 women: the model finds {s['found_with_tests'] * per100:.1f} of {per100:.0f} "
              f"anemic, random testing finds {tests / 100 * per100:.1f}", "",
              "Part 2: the same random forest, with synthetic patients (SMOTE)",
              f"  made before the split, as in the paper   AUROC {fmt(leak['smote_before_split'])}   "
              f"({leak['synthetic_rows_in_test']} of {leak['test_rows']} test rows are synthetic, all anemic)",
              f"  made from training villages only         AUROC {fmt(leak['smote_inside_training'])}   (real women only)",
              f"  no SMOTE at all, same split              AUROC {fmt(leak['no_smote'])}",
              "", "Same data, same model. Only the order of two steps changed. Done in the right order, SMOTE changes",
              "nothing, and an untuned forest on six answers does worse on new villages than logistic regression in Part 1."]
    return "\n".join(lines)


def run(cfg, boot, seed):
    X, y, village = women(cfg, np.random.default_rng(seed))
    return {"n": len(y), "anemic": int(y.sum()), "screen": screen(X, y, village, cfg, boot, seed),
            "smote": smote_leak(X, y, village, cfg, boot, seed)}


def main():
    cfg = load_config("demo")
    out = run(cfg["survey"], cfg["bootstrap"], cfg["seed"])
    print(report(out, cfg["survey"]))
    save_results("demo_survey", out, {"demo": cfg})


if __name__ == "__main__":
    main()
