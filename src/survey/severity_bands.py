"""Severity by Hb band, and the "extremes" AUROC: is the survey model better at the sickest women, group by group?

Role: supporting figure for docs/survey_analysis.md 3.4. Uses saved predictions only; no model is fit.

Settings in configs/countries.yaml (`severity_bands`), written before running. The cumulative severity curve
(severity_curve.py) scores "below each cutoff", so each point mixes the sickest women with milder ones. Here:
  - bands: AUROC for women IN each non-overlapping Hb band vs women not anemic (Hb >= reference);
  - extremes: AUROC for the lowest X% of Hb vs the highest X% in each country, the middle dropped.
Scores: the Hb ranking on all questions (three-country analysis, village split, out-of-fold on the building villages,
averaged over 5 repeats), with base 6 logistic regression and the region share rule next to it. Village-bootstrap 95%
CIs (2000 resamples).

Run from the repo root, after python -m src.survey.countries:
  python -m src.survey.severity_bands
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common.io import ROOT, load_config, save_results
from src.common.metrics import auroc, bootstrap_ci
from src.common.report import short_commit
from src.survey.countries import CACHE, Country

FIGURE = ROOT / "reports" / "figures" / "severity_bands.png"
COLORS = {"zimbabwe": "#1f77b4", "malawi": "#ff7f0e", "zambia": "#2ca02c"}
MARKERS = {"zimbabwe": "o", "malawi": "s", "zambia": "^"}


def band_masks(hb, edges, reference):
    """One boolean mask per band [lo, hi), plus the reference group (Hb >= reference). Women between the last band
    edge and the reference (none, when they are equal) are in neither."""
    hb = np.asarray(hb, dtype=float)
    bands = [(lo, hi, (hb >= lo) & (hb < hi)) for lo, hi in zip(edges[:-1], edges[1:])]
    return bands, hb >= reference


def extreme_masks(hb, fraction):
    """Lowest and highest `fraction` of Hb (ties at the cut go in)."""
    hb = np.asarray(hb, dtype=float)
    return hb <= np.quantile(hb, fraction), hb >= np.quantile(hb, 1 - fraction)


def score_pair(case, control, score, groups, boot, seed):
    """AUROC of score for case (1) vs control (0) women, with a village-bootstrap CI."""
    keep = case | control
    return bootstrap_ci(auroc, case[keep].astype(int), score[keep], boot["n_resamples"], boot["ci"], groups[keep], seed)


def country_rows(hb, scores, groups, sb, boot, seed):
    bands, ref = band_masks(hb, sb["band_edges_g_dl"], sb["reference_g_dl"])
    out = {"bands": [], "extremes": [], "reference_women": int(ref.sum())}
    for lo, hi, m in bands:
        row = {"lo": lo, "hi": hi, "women": int(m.sum()), "auroc": {}}
        if m.sum() >= sb["min_cases"]:
            row["auroc"] = {mid: score_pair(m, ref, s, groups, boot, seed) for mid, s in scores.items()}
        out["bands"].append(row)
    for f in sb["extreme_fractions"]:
        low, high = extreme_masks(hb, f)
        out["extremes"].append({"fraction": f, "low_women": int(low.sum()), "high_women": int(high.sum()),
                                "low_max_hb": float(hb[low].max()), "high_min_hb": float(hb[high].min()),
                                "auroc": {mid: score_pair(low, high, s, groups, boot, seed)
                                          for mid, s in scores.items()}})
    out["overall_any_lt12"] = {mid: bootstrap_ci(auroc, (hb < sb["reference_g_dl"]).astype(int), s,
                                                 boot["n_resamples"], boot["ci"], groups, seed)
                               for mid, s in scores.items()}
    return out


def plot(res, sb, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    labels = [f"< {hi:g}" if lo == 0 else f"{lo:g}-{hi:g}" for lo, hi in
              zip(sb["band_edges_g_dl"][:-1], sb["band_edges_g_dl"][1:])]
    for k, (name, r) in enumerate(res.items()):
        pts = [(i, b["auroc"]["hb_all"]) for i, b in enumerate(r["bands"]) if b["auroc"]]
        xi = np.array([i for i, _ in pts]) + (k - 1) * 0.1
        est = np.array([m["estimate"] for _, m in pts])
        ax.errorbar(xi, est, yerr=[est - [m["lo"] for _, m in pts], [m["hi"] for _, m in pts] - est],
                    color=COLORS[name], marker=MARKERS[name], ms=6, lw=2, capsize=0, label=name.title())
    ax.axhline(0.5, color="grey", lw=0.8, ls=":")
    ax.set_xticks(range(len(labels)), labels)
    ax.invert_xaxis()                                         # left to right: mildest to most severe
    ax.set_xlabel("Hb band, g/dL  →  more severe")
    ax.set_ylabel("AUROC vs not-anemic women (0.5 = coin flip), 95% CI")
    ax.set_title(f"Each Hb band vs women not anemic (Hb ≥ {sb['reference_g_dl']:g})", fontsize=10, loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    fr = sb["extreme_fractions"]
    w = 0.25
    for k, (name, r) in enumerate(res.items()):
        est = np.array([e["auroc"]["hb_all"]["estimate"] for e in r["extremes"]] + [r["overall_any_lt12"]["hb_all"]["estimate"]])
        lo = np.array([e["auroc"]["hb_all"]["lo"] for e in r["extremes"]] + [r["overall_any_lt12"]["hb_all"]["lo"]])
        hi = np.array([e["auroc"]["hb_all"]["hi"] for e in r["extremes"]] + [r["overall_any_lt12"]["hb_all"]["hi"]])
        x = np.arange(len(est)) + (k - 1) * w
        ax.bar(x, est - 0.5, w * 0.9, bottom=0.5, color=COLORS[name], label=name.title())
        ax.errorbar(x, est, yerr=[est - lo, hi - est], fmt="none", ecolor="#333333", lw=1)
    ax.axhline(0.5, color="grey", lw=0.8, ls=":")
    ax.set_xticks(range(len(fr) + 1), [f"lowest vs\nhighest {f:.0%}" for f in fr] + ["everyone\n(Hb < 12 vs rest)"])
    ax.set_title("Extremes of Hb vs everyone", fontsize=10, loc="left")
    for a in axes:
        a.set_ylim(0.45, 0.95)
        a.grid(axis="y", color="#e4e3df")
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Survey model (Hb ranking, all questions): cross-validated, building villages, village split",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    base, fs, cc = load_config("default"), load_config("feature_selection"), load_config("countries")
    sb, seed, boot = cc["severity_bands"], base["seed"], base["bootstrap"]
    res = {}
    for name in cc["countries"]:
        C = Country(name, cc, fs, seed)
        groups, scores = np.asarray(C.groups), {}
        for mid, m in sb["models"].items():
            p = np.load(CACHE / f"{name}__{sb['split']}__{m['file']}.npy").mean(0)
            assert len(p) == len(C.hb), f"{name} {mid}: cached predictions don't match the building women"
            scores[mid] = -p if m["score"] == "minus_predicted_hb" else p
        res[name] = country_rows(np.asarray(C.hb, dtype=float), scores, groups, sb, boot, seed)
        print(name, [(b["lo"], b["women"], b["auroc"] and round(b["auroc"]["hb_all"]["estimate"], 3))
                     for b in res[name]["bands"]],
              [round(e["auroc"]["hb_all"]["estimate"], 3) for e in res[name]["extremes"]], flush=True)
    plot(res, sb, FIGURE)
    path = save_results("severity_bands", {"countries": res}, {"default": base, "countries": cc})
    write_report(path, res, sb)


def write_report(path, res, sb):
    f = lambda m: "-" if not m else f"{m['estimate']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}]"
    mids = list(sb["models"])
    head = " | ".join(sb["models"][m]["label"] for m in mids)
    lines = [
        "# Severity by Hb band, and the extremes AUROC",
        "",
        f"Generated by `python -m src.survey.severity_bands` at commit `{short_commit(path)}`; settings in "
        "`configs/countries.yaml` (`severity_bands`), written before running.",
        "",
        "- **Why:** the [severity curve](severity_curve.md) scores women *below* each cutoff, so every point mixes the "
        "sickest women with milder ones. Here each Hb band is its own group.",
        "- **Scores:** saved out-of-fold predictions (three-country analysis, village split, building villages, averaged "
        "over 5 repeats). The Hb ranking on all questions scores minus its predicted Hb; base 6 logistic regression and "
        "the region share rule score their 'any anemia' probability. A dummy scores 0.5 everywhere. No model was refit "
        "and no locked test was used.",
        f"- **Hb:** adjusted for altitude and smoking, one cutoff for every woman, pregnant or not. Not anemic = Hb >= "
        f"{sb['reference_g_dl']:g} g/dL.",
        "- **Bands:** women in the band vs not-anemic women. **Extremes:** the lowest X% of Hb vs the highest X% in "
        f"that country. **Everyone:** Hb < {sb['reference_g_dl']:g} vs everyone else, for reference.",
        f"- Village-bootstrap 95% CIs, 2000 resamples. A band needs at least {sb['min_cases']} women.",
        "",
        "![Severity by band](figures/severity_bands.png)",
        "",
    ]
    for name, r in res.items():
        lines += [f"## {name.title()}", "", f"Not-anemic reference group: {r['reference_women']:,} women.", "",
                  f"| Hb band (g/dL) | women | {head} |", "|---|---|" + "---|" * len(mids),
                  *[f"| {'< ' + format(b['hi'], 'g') if b['lo'] == 0 else format(b['lo'], 'g') + '-' + format(b['hi'], 'g')}"
                    f" | {b['women']:,} | " + " | ".join(f(b["auroc"].get(m)) for m in mids) + " |" for b in r["bands"]],
                  "", f"| comparison | women | {head} |", "|---|---|" + "---|" * len(mids),
                  *[f"| lowest {e['fraction']:.0%} (Hb <= {e['low_max_hb']:g}) vs highest {e['fraction']:.0%} "
                    f"(Hb >= {e['high_min_hb']:g}) | {e['low_women']:,} + {e['high_women']:,} | "
                    + " | ".join(f(e["auroc"][m]) for m in mids) + " |" for e in r["extremes"]],
                  f"| everyone: Hb < {sb['reference_g_dl']:g} vs the rest | all | "
                  + " | ".join(f(r["overall_any_lt12"][m]) for m in mids) + " |", ""]
    (ROOT / "reports" / "severity_bands.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
