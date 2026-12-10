"""Hb ranking on the 10 questions chosen by importance ranking (fills the empty cell of the features x models grid).

Role: supporting check. Settings in configs/hb_top10.yaml, written before running. Same folds, per-fold top-10 lists
and model settings as src/survey/repeated_cv.py; building villages only, the locked test is not touched.

Run from the repo root, after python -m src.survey.repeated_cv:
  python -m src.survey.hb_top10
"""
from src.common.evaluate import paired_gain, summarize
from src.common.io import load_config, save_results
from src.survey.repeated_cv import Setup, model_scores
from src.survey.train_baselines import survey_metrics


def main():
    base, cfg = load_config("default"), load_config("hb_top10")
    S = Setup(base["seed"])
    boot = base["bootstrap"]
    s = model_scores(cfg["model"], S)
    row = summarize(S.y, s, boot["n_resamples"], boot["ci"], base["seed"], S.groups,
                    survey_metrics(load_config("survey"), probabilities=False))
    gains = {ref: paired_gain(S.y, s.mean(0), model_scores(ref, S).mean(0), S.groups, boot, base["seed"])
             for ref in cfg["compare_with"]}
    save_results("zimbabwe_hb_top10", {"model": cfg["model"], "metrics": row, "minus": gains},
                 {"default": base, "hb_top10": cfg})
    a = row["auroc"]
    print(f"Hb ranking, top 10: AUROC {a['estimate']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]")
    for ref, g in gains.items():
        print(f"  minus {ref}: {g['estimate']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]")


if __name__ == "__main__":
    main()
