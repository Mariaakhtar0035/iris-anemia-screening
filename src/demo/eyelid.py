"""Proof of concept, image side: eyelid photo -> 29 color numbers -> risk score -> who gets a blood test, and the check
that catches a photo-handling trace. Runs on made-up photos, so it needs no data.

The same made-up children appear twice:
- clean: every photo taken and stored the same way. Lower Hb gives a paler eyelid, plus lighting and pixel noise.
- handled: the same photos, but the anemic ones got a mild brightening, as if each label folder had been processed
  differently. This is the kind of trace we found in the Ghana photos (docs/paper_section_trace.md).

Each set goes through the real pipeline: the photos are written as PNG cut-outs, read back with the project's reader,
and turned into the same 29 color numbers. A logistic regression is scored next to a dummy and the untrained
"less red = anemic" rule. Then the step-at-the-cutoff check (Stages 33, 41, 42) looks for a jump in the score at the
Hb cutoff: a score that reads paleness rises smoothly as Hb falls; a score that reads the handling jumps.

Run from the repo root: python -m src.demo.eyelid
"""
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.evaluate import auroc_change, oof_scores, summarize
from src.common.io import load_config, save_results
from src.common.metrics import recall_at_top_fraction
from src.common.splits import repeated_stratified
from src.eyelid.color_features import feature_table
from src.eyelid.report import fmt
from src.eyelid.step_power import step_check

RED, PALE = np.array([0.72, 0.30, 0.33]), np.array([0.82, 0.58, 0.58])  # inner-eyelid color at Hb 13+ and Hb 7-


def children(cfg, rng):
    hb = np.clip(rng.normal(cfg["hb_mean_g_dl"], cfg["hb_sd_g_dl"], cfg["n_children"]), 5.0, 16.0)
    return hb, (hb < cfg["anemia_cutoff_g_dl"]).astype(int)


def eyelid_photo(hb, cfg, rng):
    """RGBA cut-out in [0, 1]: an ellipse of eyelid on a transparent background, paler as Hb falls, with
    child-to-child differences, lighting and color cast that have nothing to do with Hb."""
    w, h = cfg["image_size_px"]
    yy, xx = np.mgrid[0:h, 0:w]
    inside = ((xx - w / 2 + 0.5) / (w / 2)) ** 2 + ((yy - h / 2 + 0.5) / (h / 2)) ** 2 < 1
    pallor = np.clip((13.0 - hb) / 6.0 + rng.normal(0, cfg["person_sd"]), 0.0, 1.0)
    light = rng.normal(1.0, cfg["lighting_sd"]) * rng.normal(1.0, cfg["white_balance_sd"], 3)
    rgb = np.clip(((1 - pallor) * RED + pallor * PALE) * light + rng.normal(0, cfg["pixel_noise_sd"], (h, w, 3)), 0, 1)
    return np.dstack([rgb, inside])


def handled(photo, gamma):
    """The made-up handling trace: a gamma change on the color, the cut-out shape untouched."""
    return np.dstack([photo[..., :3] ** gamma, photo[..., 3]])


def color_numbers(photos):
    """Write each photo as a PNG cut-out and read it back through the project's pipeline: 29 numbers per photo."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / f"{i}.png" for i in range(len(photos))]
        for p, img in zip(paths, photos):
            Image.fromarray(np.round(img * 255).astype(np.uint8), "RGBA").save(p)
        return feature_table(paths, range(len(photos)))


def run(cfg, boot, seed):
    rng = np.random.default_rng(seed)
    hb, y = children(cfg, rng)
    clean = [eyelid_photo(h, cfg, rng) for h in hb]
    sets = {"clean": clean, "handled": [handled(p, cfg["handling_gamma"]) if a else p for p, a in zip(clean, y)]}
    folds = repeated_stratified(y, cfg["cv"]["n_splits"], cfg["cv"]["n_repeats"], seed)
    logreg = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))  # noqa: E731
    z, k = hb - cfg["anemia_cutoff_g_dl"], cfg["tests_per_100"] / 100
    out = {"n": len(y), "anemic": int(y.sum()), "sets": {}}
    lr = {}
    for name, photos in sets.items():
        X = color_numbers(photos)
        scores = {"dummy": oof_scores(lambda: DummyClassifier(strategy="prior"), X.values, y, folds),
                  "rule: less red = anemic": -X["a_mean"].values,
                  "logistic regression, 29 numbers": oof_scores(logreg, X.values, y, folds)}
        lr[name] = scores["logistic regression, 29 numbers"].mean(0)
        out["sets"][name] = {
            "models": {m: summarize(y, s, boot["n_resamples"], boot["ci"], seed) for m, s in scores.items()},
            "found_with_tests": recall_at_top_fraction(y, lr[name], k),
            "step_at_cutoff": step_check(z, lr[name], cfg["step_window_g_dl"], boot["n_resamples"], boot["ci"], seed),
        }
    out["handling_gain"] = auroc_change(y, lr["handled"], lr["clean"], boot["n_resamples"], boot["ci"], seed)
    return out


def report(out, cfg):
    per100 = 100 * out["anemic"] / out["n"]
    tests = cfg["tests_per_100"]
    lines = [f"Made-up eyelid photos: {out['n']} children, {out['anemic']} anemic "
             f"(Hb < {cfg['anemia_cutoff_g_dl']} g/dL). AUROC [95% CI], 0.5 = coin flip.", ""]
    for name, r in out["sets"].items():
        lines.append(f"{name} photos")
        for m, s in r["models"].items():
            lines.append(f"  {m:34s} AUROC {fmt(s['auroc'])}   PR-AUC {fmt(s['pr_auc'])}   "
                         f"sens at 90% spec {fmt(s['sens_at_90_spec'])}")
        st = r["step_at_cutoff"]
        lines += [f"  {tests} tests per 100 children: logistic regression finds {r['found_with_tests'] * per100:.1f} of "
                  f"{per100:.0f} anemic, random testing finds {tests / 100 * per100:.1f}",
                  f"  step at the cutoff: {fmt(st)} -> {'FLAGGED: the score jumps at the cutoff' if st['flags'] else 'no flag'}",
                  ""]
    lines.append(f"The handling trace added {fmt(out['handling_gain'])} AUROC, with the eyelids no paler than before. "
                 "With real data you only see one of these two sets, and the step check tells you which one you have.")
    return "\n".join(lines)


def main():
    cfg = load_config("demo")
    out = run(cfg["eyelid"], cfg["bootstrap"], cfg["seed"])
    print(report(out, cfg["eyelid"]))
    save_results("demo_eyelid", out, {"demo": cfg})


if __name__ == "__main__":
    main()
