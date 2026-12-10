# Can routine survey answers flag anemia in women?

*Student research project for RBC Borealis's Let's SOLVE it mentorship program: the DHS survey half. The eyelid-photo
half is in [image_analysis.md](image_analysis.md). Research code only. This is not a medical device and must not be used to diagnose
anyone.*

> **Key findings at a glance** (AUROC: 0.5 = coin flip, 1.0 = perfect; 95% CIs from 2000 village-bootstrap resamples)
>
> | Question | Answer |
> |---|---|
> | Do 6 routine questions (age, pregnancy, wealth, education, contraception, urban/rural) predict anemia in Zimbabwe? | weakly: **0.58** [0.57, 0.59]. Testing the top 30% finds 38% of anemic women instead of 29% |
> | Does that model work unchanged in Malawi and Zambia, surveyed 9 years later? | yes, with little loss: **0.57** and 0.57, calibration stays close |
> | Can choosing from all ~500 questions do better? | a little. Every method stops at about **0.60-0.63**; the best (predicting the Hb number with gradient boosting) scores **0.614** [0.585, 0.643] on Zimbabwe's locked test |
> | Is it better at moderate or severe anemia (Hb < 10.0 g/dL)? | somewhat: **0.684** [0.639, 0.726] on Zimbabwe's locked test |
> | Is our village split too harsh? | **no.** Holding out women at random instead of whole villages changes AUROC by at most +0.017, in all three countries |
> | Does each country, trained on its own data, do better? | no: Zimbabwe 0.62, Malawi 0.63, Zambia 0.61 (cross-validation, best model). Base 6 trained on Zimbabwe does as well on Malawi's and Zambia's locked tests as base 6 trained at home |
> | What would it save a clinic? | little. To still catch 90% of anemic women it saves **8** [2, 11] blood tests per 100 women (17 [11, 28] for moderate or severe) |
> | Does it pick out the sickest women first? | partly. Testing the top 20% by risk finds **0.38** [0.34, 0.41] of moderate or severe women in Zimbabwe (Malawi 0.42, Zambia 0.37), about twice random (0.20), but about 6 in 10 women below Hb 8 are still missed |
> | Does the published survey model (Chemhaka et al. [1], AUC 0.815) hold up? | no. Their pipeline as described reproduces **0.813**, but it applies SMOTE before the train/test split; scored on real women the same random forest gets **0.546** [0.528, 0.565], below a province-only rule |
>
> **In one line:** the survey answers carry a real but weak signal, it is the same strength in all three countries, and
> neither the model, the split nor the country is what limits it. The limit is the information in the questions.

## Contents

1. [Question and data](#1-question-and-data)
2. [How we kept the numbers honest](#2-how-we-kept-the-numbers-honest)
3. [Results](#3-results)
4. [What it means](#4-what-it-means)
5. [Ethics and data use](#5-ethics-and-data-use)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Reports and files](#8-reports-and-files)
9. [Glossary](#9-glossary)
10. [Next steps](#10-next-steps)

## 1. Question and data

Anemia is confirmed with a blood test, which many clinics can't run for everyone. Routine intake details (age,
pregnancy, wealth) shift a woman's risk. **We ask whether survey answers can tell health workers whom to test first, and
whether a model built in one country works in another.** Our starting point is Chemhaka et al. [1], a machine-learning
model on the Zimbabwe DHS.

| | Zimbabwe 2015 | Malawi 2024 | Zambia 2024 |
|---|---|---|---|
| File (DHS Individual Recode [2]) | ZWIR72FL | MWIR81FL | ZMIR81FL |
| Women 15-49 interviewed | 9,955 | 21,587 | 13,951 |
| Women 15-49 with an Hb test | 9,265 (93%) | 10,000 (46%) | 6,829 (49%) |
| Villages (DHS clusters) with a tested woman | 400 | 793 | 545 |
| Any anemia | 27.3% | 26.1% | 31.1% |
| Moderate or severe (Hb < 10.0) | 7.0% | 5.8% | 6.9% |

### Anemia definitions (the same in all three countries)

- **Any anemia (main target):** DHS's own label `v457` codes 1-3, which is WHO's cutoff for women on Hb **adjusted for
  altitude and smoking** (`v456`): **< 12.0 g/dL, or < 11.0 g/dL if pregnant.** We checked that `v457` equals this rule
  for every tested woman in all three files.
- **Moderate or severe (second target):** adjusted Hb **< 10.0 g/dL for every woman, pregnant or not.**
  - This equals Zimbabwe 2015's `v457` codes 1-2. It does **not** equal Malawi's and Zambia's 2024 `v457` 1-2. Those
    use WHO 2011 (< 11.0 g/dL, or < 10.0 if pregnant).
  - We chose one rule for all three countries on 2026-11-23, before running, so the countries are comparable.
- Cutoffs are set in `configs/survey.yaml` (six-question pipeline), `configs/feature_selection.yaml` (Zimbabwe analysis) and
  `configs/countries.yaml` (three-country analysis).

### What the audit found (`src/survey/audit.py`)

- Every variable of the 6-question baseline exists in all three surveys with the same codes.
- Zimbabwe's survey is **9 years older** than the other two, so transfer mixes country with time.
- Half of the 2024 households were never selected for the Hb test, so only 46-49% of the women interviewed in 2024
  have an Hb result (93% in Zimbabwe). Only tested women are used. Counts from Trisha's data funnel
  (`src/survey/funnel.py`, [figure](../reports/figures/funnel.png)).
- Malawi's wealth index is missing for 408 tested women, all in the Central region.
- The DHS wealth index is built separately for each survey, so "richest fifth" doesn't mean the same wealth in each
  country.

## 2. How we kept the numbers honest

- **Split by village.** Neighbours are alike, so whole villages (DHS clusters, `v001`) go to one side of every split.
  The three-country analysis also reports a random split over women.
- **A locked test, used once.** In the Zimbabwe and three-country analyses, 20% of each country's villages were set aside before anything else
  and scored once at the end.
  - Zimbabwe's locked test was used in the Zimbabwe analysis and is now spent.
  - Malawi's and Zambia's were used once, in the three-country analysis.
- **Choices written down first.** Every new model, target and success rule was written into the config before it was
  run ("pre-registration"), and every variant is reported, whether it helped or not.
- **Baselines next to every model:**
  - a dummy (everyone gets the same risk);
  - a simple rule (pregnant women first, or the region's anemia share);
  - the 6-question logistic regression ("base 6").
- **Every number gets a 95% CI** from 2000 bootstrap resamples of whole villages. Differences between two models are
  *paired*: both are scored on the same women.
- **Not accuracy alone.** We report:
  - AUROC, PR-AUC and sensitivity at 90% specificity;
  - recall when only the top 30% by risk get tested;
  - Brier score and calibration;
  - tests saved per 100 women to still catch 90% of cases.
- **Seed 42 everywhere.** Every run saves its metrics, the config used and the git commit to `results/*.json`.

## 3. Results

The results are ordered by the question each part answers. The work was first done in numbered stages (7, 8, 29, 30,
31; the missing numbers were the eyelid work); [CHANGELOG.md](../CHANGELOG.md) maps each stage to the part where it now
appears.

### 3.1 Data and cleaning: what we kept

We started from every column of each survey file. Columns were dropped only for written reasons that never look at
anemia:

- the anemia label and anything from the blood test (leakage);
- questions not asked in that country;
- bookkeeping (IDs, sample weights, interviewer, dates);
- repeated copies for older children (only the most recent birth is kept);
- free text, and times stored as codes;
- constant columns, and columns more than 70% blank.

Then a question was dropped when another kept question already predicts its answer almost perfectly (Goodman-Kruskal
lambda ≥ 0.95). Blank answers are kept as an answer of their own, because in DHS a blank usually means "skipped, did not
apply".

| | Zimbabwe 2015 | Malawi 2024 | Zambia 2024 |
|---|---|---|---|
| Columns in the file | 4,944 | 5,879 | 6,140 |
| After the drop rules | 552 | 586 | 635 |
| After removing repeats | 482 | 500 | 554 |
| Used in the main models (without `v861`, see 3.5) | 482 | 499 | 553 |
| Locked test: villages / women | 79 / 1,849 | 157 / 2,001 | 109 / 1,368 |

- **Did the 70%-blank rule throw away anything useful?** No. Putting back every mostly-blank question changed AUROC by
  at most +0.005 [+0.000, +0.009].
- **One older pipeline remains.** Sections 3.2 and 3.5a (the six-question pipeline) came first and use a simpler pipeline that builds only
  the 6 basic questions (`src/survey/build_dataset.py`). Everything else uses the from-scratch cleaning above. The 6
  questions score about the same either way.
- Reports: [zimbabwe_data_cleaning.md](../reports/zimbabwe_data_cleaning.md) (plain language),
  [malawi_cleaning.md](../reports/malawi_cleaning.md), [zambia_cleaning.md](../reports/zambia_cleaning.md).

### 3.2 How far do six routine questions get?

The 6 basic questions ("base 6"): age, pregnancy, wealth quintile, education, contraceptive method, urban/rural.
Zimbabwe, 9,265 women, 5 x 5 cross-validation by village.

| Model | AUROC | PR-AUC | Recall, top 30% tested | Brier |
|---|---|---|---|---|
| Random testing | 0.493 [0.480, 0.507] | 0.270 [0.256, 0.285] | 0.294 [0.279, 0.309] | - |
| Pregnant women first, then random | 0.504 [0.490, 0.517] | 0.280 [0.266, 0.296] | 0.303 [0.289, 0.319] | - |
| Dummy | 0.490 [0.474, 0.507] | 0.273 [0.259, 0.289] | 0.292 [0.275, 0.314] | 0.199 [0.193, 0.204] |
| **Logistic regression** | **0.580 [0.566, 0.593]** | 0.323 [0.307, 0.341] | **0.379 [0.363, 0.394]** | 0.196 [0.190, 0.201] |
| Gradient boosting | 0.570 [0.556, 0.583] | 0.320 [0.303, 0.338] | 0.358 [0.341, 0.375] | 0.197 [0.192, 0.203] |

![Recall vs testing budget](../reports/figures/six_question_budget.png)

- A **weak but real** signal: testing the 30% ranked highest finds 38% of anemic women instead of 29%.
- Pregnant women are more often anemic (32% vs 27%) but are only 6% of women, so testing them first barely helps.
- Survey weights change nothing.
- Report: [six_question_baseline.md](../reports/six_question_baseline.md).

### 3.3 Can more questions, or better models, do better?

Zimbabwe only, choosing from all 482 questions. Three selection methods were tried: L1 logistic regression, top-k by
importance, and forward selection by survey section. Questions were always chosen inside the training villages. The
winner was then scored once on the locked test (79 villages, 1,849 women).

| Locked test, any anemia | AUROC | Tests saved per 100 women, still catching 90% |
|---|---|---|
| Region share (no model) | 0.538 [0.505, 0.572] | none |
| Base 6 questions | 0.590 [0.555, 0.623] | 3 [0, 7] |
| Selection winner: top 10 questions | 0.596 [0.563, 0.626] | - |
| **Hb ranking, 482 questions** | **0.614 [0.585, 0.643]** | **8 [2, 11]** |

*Hb ranking:* gradient boosting predicts each woman's Hb, and women are ranked by how far below her cutoff the prediction
falls. Random testing needs 90 tests per 100 women to catch 90% of cases.

- **Every method reaches the same ceiling, about 0.60-0.63.**
  - This holds from 6 to 713 questions, for all three selection methods, and for gradient boosting and TabPFN 3.5.
  - The selection winner does not beat base 6 on the locked test: +0.006 [-0.022, +0.036].
  - Predicting Hb only helps with many questions. On the same 10 questions, the Hb ranking scores 0.598
    [0.582, 0.613] in cross-validation, slightly below logistic regression on those 10 (-0.012 [-0.022, -0.001]).
    Report: [zimbabwe_hb_top10.md](../reports/zimbabwe_hb_top10.md).
- **The Hb ranking is the best survey model.**
  - It gains +0.037 [+0.022, +0.054] over base 6 in 5 x 5 cross-validation.
  - About half of the gain is region. The rest comes from the other questions in a flexible model.
- **A short version keeps most of it.** Base 6 + region (7 questions) reaches 0.606 (cross-validation).
- **What the models lean on:** contraception, region, pregnancy and postpartum stage, and body measures. This is
  consistent with proxies for known causes, but it doesn't show mechanism. Region may also carry differences between
  survey teams or Hb devices.
- **It ranks villages better than region alone:** Spearman 0.42 vs 0.30. Because of sampling noise, even a perfect model
  could reach only 0.62.
- **What didn't help:**
  - putting back the mostly-blank questions;
  - village averages;
  - combining the Hb ranking with TabPFN;
  - predicting Hb with its uncertainty.
- Reports: [zimbabwe_feature_selection_methods.md](../reports/zimbabwe_feature_selection_methods.md) (plain language),
  [zimbabwe_summary.md](../reports/zimbabwe_summary.md) (every step).

![Calibration, Zimbabwe locked test](../reports/figures/zimbabwe_calibration.png)

### 3.4 Is it better for the sickest women?

Moderate or severe anemia: adjusted Hb **< 10.0 g/dL for every woman** (Section 1). This target was pre-registered
before any model was run on it.

| Locked test, moderate or severe | Zimbabwe AUROC | Tests saved per 100 women, still catching 90% |
|---|---|---|
| Region share (no model) | 0.550 [0.495, 0.607] | none |
| Base 6 questions | 0.634 [0.580, 0.688] | 10 [-1, 17] |
| **Hb ranking, 482 questions** | **0.684 [0.639, 0.726]** | **17 [11, 28]** |

- **Yes, somewhat.** At small budgets it finds about twice the random share: testing 20% finds 38% [34, 41] of cases.
- **The same in the other countries** (cross-validation, Hb ranking): Zimbabwe 0.666, Malawi 0.677, Zambia 0.665.
- On Malawi's and Zambia's locked tests it scores 0.60-0.66, with wide CIs (about 100 cases each).

**The severity curve**: the same Hb-ranking predictions, scored against stricter and stricter Hb
cutoffs. One cutoff for every woman, pregnant or not; cross-validated, building villages, village split; no model
refit. Settings were written in `configs/countries.yaml` before running.

![Severity curve](../reports/figures/severity_curve.png)

| AUROC, below the cutoff vs everyone else | < 12 | < 10 | < 8 | < 7 |
|---|---|---|---|---|
| Zimbabwe | 0.640 [0.625, 0.656] | 0.666 [0.643, 0.688] | 0.679 [0.636, 0.721] | 0.725 [0.662, 0.787] |
| Malawi | 0.660 [0.645, 0.674] | 0.677 [0.653, 0.702] | 0.698 [0.651, 0.745] | 0.635 [0.562, 0.707] |
| Zambia | 0.637 [0.621, 0.653] | 0.665 [0.638, 0.693] | 0.661 [0.606, 0.711] | 0.702 [0.618, 0.781] |

- **A slow rise, the same in all three countries:** from about 0.64 to about 0.66-0.70 as cases get more severe.
  The survey answers lean toward the sickest women, but only modestly; it is not a severe-anemia detector.
- **The < 7 point is too uncertain to read:** 35-50 cases per country (under 1% of women).
- Against women who are not anemic at all (right panel, mild cases left out) the scores are about 0.03-0.04 higher.
  That is an easier question, so it is not the headline.
- The < 12 point (0.640 in Zimbabwe) is above the 0.617 for any anemia because here pregnant women with Hb 11-12
  also count as cases, and pregnancy is easy to predict from the survey.
- Reports: [zimbabwe_severity.md](../reports/zimbabwe_severity.md), [three_country_comparison.md](../reports/three_country_comparison.md),
  [severity_curve.md](../reports/severity_curve.md).

**By separate Hb band, and at the extremes.** The cutoffs above overlap: "below 10" also contains every woman below 8.
So here each Hb band is its own group, scored against women who are not anemic (Hb ≥ 12.0), and the lowest 10% or 20%
of Hb are scored against the highest 10% or 20%. Same saved predictions, no model refit, settings written in
`configs/countries.yaml` before running.

![Severity by band](../reports/figures/severity_bands.png)

| AUROC, Hb ranking (all questions) | 11-12 | 10-11 | 9-10 | 8-9 | < 8 | lowest vs highest 10% | everyone (Hb < 12 vs rest) |
|---|---|---|---|---|---|---|---|
| Zimbabwe | 0.603 [0.583, 0.622] | 0.661 [0.634, 0.688] | 0.672 [0.639, 0.704] | 0.725 [0.685, 0.764] | 0.718 [0.674, 0.760] | 0.740 [0.714, 0.767] | 0.640 [0.625, 0.656] |
| Malawi | 0.623 [0.605, 0.642] | 0.699 [0.672, 0.724] | 0.715 [0.682, 0.749] | 0.675 [0.621, 0.725] | 0.742 [0.696, 0.786] | 0.782 [0.758, 0.804] | 0.660 [0.645, 0.674] |
| Zambia | 0.608 [0.587, 0.628] | 0.646 [0.620, 0.672] | 0.705 [0.667, 0.743] | 0.673 [0.624, 0.719] | 0.704 [0.650, 0.754] | 0.763 [0.735, 0.788] | 0.637 [0.621, 0.653] |

- **The sickest women are easier to tell apart from healthy ones:** about 0.70-0.74 below Hb 8 vs about 0.60-0.62 for
  mild anemia (11-12), in all three countries. The rise is mostly between 11-12 and 9-10; below that the CIs overlap.
- **At the extremes it is clearly better than overall:** the lowest vs highest 10% of Hb scores 0.74-0.78, against
  0.64-0.66 for everyone. The survey answers separate very low from very high Hb; what they cannot do is sort the many
  women near the cutoff, which is where most of them are.
- **Baselines** (same comparisons, in [severity_bands.md](../reports/severity_bands.md)): base 6 logistic regression is
  lower in every band (for example 0.659 below Hb 8 in Zimbabwe; extremes 0.672-0.728); the region share rule stays
  near 0.5-0.6.

**Who gets picked first?** AUROC says severe women score higher than healthy ones, but not whether they fall inside a
limited testing budget. So here the top 20% of women in each country by risk score are tested, and each cell is the
share of that group who are in the tested 20% (random testing finds 0.20 of every group). Same saved predictions, no
model refit, settings written in `configs/countries.yaml` before running; full tables, the 30% budget and the baselines
are in [severity_topk.md](../reports/severity_topk.md).

| Share of the group inside the tested top 20%, Hb ranking (all questions) | moderate or severe (Hb < 10) | severe (Hb < 8) | mild (Hb 11-12) | anyone anemic (Hb < 12) |
|---|---|---|---|---|
| Zimbabwe | 0.38 [0.34, 0.41] | 0.40 [0.32, 0.48] | 0.28 [0.26, 0.30] | 0.33 [0.31, 0.34] |
| Malawi | 0.42 [0.37, 0.46] | 0.43 [0.32, 0.52] | 0.29 [0.27, 0.32] | 0.34 [0.32, 0.36] |
| Zambia | 0.37 [0.32, 0.42] | 0.38 [0.27, 0.48] | 0.25 [0.23, 0.28] | 0.29 [0.28, 0.31] |

- **Sicker women are picked more often, but not first:** moderate and severe women land in the tested 20% about 37-42%
  of the time, about twice random. Mild cases land there 25-29%. Still, about 6 in 10 women below Hb 8 are not in the
  tested group.
- **Not a clean ranking by severity:** between Hb 8 and 11 the shares do not rise steadily (for example Zambia 8-9 is
  0.27 and 9-10 is 0.42), and with 82-118 women below Hb 8 per country the CIs are about ±0.10. The reliable
  pattern is moderate or severe vs mild.
- **The baselines pick fewer:** base 6 logistic regression finds 0.33 of moderate or severe women in Zimbabwe, the
  region rule 0.25.
- **Definition note:** "anyone anemic" here is Hb < 12 for every woman, as in the other severity analyses. The 29%
  quoted for any anemia in the Zimbabwe-only budget curve ([zimbabwe_hb_vs_class.md](../reports/zimbabwe_hb_vs_class.md))
  uses DHS's own label (12.0, or 11.0 if pregnant), so the two differ slightly (0.33 vs 0.29 in Zimbabwe). The
  moderate-or-severe figure is 0.38 in both.

### 3.5 Does it work in other countries?

#### a) The Zimbabwe model, unchanged, in Malawi and Zambia

Base 6 logistic regression fit on all of Zimbabwe 2015 and applied **unchanged** to the 2024 surveys:

| Country | Anemic | AUROC | Recall, top 30% tested | Brier | Calibration slope (ideal 1) | Calibration intercept (ideal 0) |
|---|---|---|---|---|---|---|
| Zimbabwe (cross-validated) | 27.3% | 0.580 [0.566, 0.593] | 0.379 [0.363, 0.394] | 0.196 | 0.93 [0.77, 1.10] | -0.07 [-0.23, 0.10] |
| Malawi | 26.1% | 0.568 [0.555, 0.581] | 0.351 [0.335, 0.367] | 0.192 | 0.90 [0.74, 1.07] | -0.24 [-0.40, -0.08] |
| Zambia | 31.1% | 0.565 [0.549, 0.580] | 0.349 [0.331, 0.365] | 0.212 | 1.00 [0.78, 1.22] | 0.09 [-0.11, 0.29] |

![Transfer calibration](../reports/figures/zimbabwe_transfer_calibration.png)

- The model keeps most of its small signal across countries and 9 years, and stays reasonably calibrated.
- It overestimates Malawi's anemia by about 3 points (29.0% predicted vs 26.1%).
  - Recalibrating on 200 local women fixes that average (26.2%).
  - But with a signal this weak the fitted slope is noisy, so the Brier score doesn't improve.
- Report: [zimbabwe_transfer.md](../reports/zimbabwe_transfer.md).

#### b) Each country trained on its own

Fixed models, no feature selection (3.3 showed it doesn't help), 5 x 5 cross-validation by village. `v861`, a woman's
self-reported result of her last HIV test, is asked only in 2024. It is left out of the main models and added back in
one extra column.

| | Base 6 | Base 6 + place | Hb ranking, all questions | + HIV self-report |
|---|---|---|---|---|
| Zimbabwe, any anemia | 0.580 | 0.606 (region) | 0.617 | not asked |
| Malawi, any anemia | 0.592 | 0.624 (district) | 0.630 | 0.630 |
| Zambia, any anemia | 0.579 | 0.599 (province) | 0.610 | 0.616 |
| Zimbabwe, moderate or severe | 0.630 | 0.646 | 0.666 | not asked |
| Malawi, moderate or severe | 0.630 | 0.651 | 0.677 | 0.680 |
| Zambia, moderate or severe | 0.626 | 0.660 | 0.665 | 0.666 |

- **The three countries land in the same range.** The ceiling is not a Zimbabwe quirk.
- **Place helps when it is fine enough.** Malawi's 3 regions add nothing. Its districts (`sdistrict`) add +0.033
  [+0.020, +0.045].
- **A known HIV status adds almost nothing** (+0.000 to +0.006).
- **On the locked tests, scored once (any anemia):**
  - **Malawi:** the Hb ranking scores 0.625 [0.595, 0.653], beating base 6 (0.581) by +0.043 [+0.011, +0.078].
    Base 6 + district scores 0.619.
  - **Zambia:** lower than in cross-validation, and no model beats base 6. Base 6 scores 0.562 and the Hb ranking 0.566
    (+0.004 [-0.031, +0.040]). The test holds 109 villages, so the big models' small edge is not dependable.

#### c) Trained at home vs trained on Zimbabwe

Base 6 trained on Zimbabwe 2015, or on the country's own women, both scored on that country's locked test. Home minus
Zimbabwe-trained AUROC:

| | Any anemia | Moderate or severe |
|---|---|---|
| Malawi | -0.003 [-0.031, +0.028] | -0.013 [-0.051, +0.023] |
| Zambia | +0.010 [-0.025, +0.044] | -0.014 [-0.065, +0.037] |

**Training at home doesn't help.** Transfer is limited by weak questions, not by Zimbabwe's model failing to fit other
countries.

![Calibration on the Malawi and Zambia locked tests](../reports/figures/three_country_calibration.png)

- **Calibration:** logistic regression stays close to the diagonal in both countries and for both targets, whether
  trained at home or on Zimbabwe. Gradient boosting is a little too extreme: it predicts too low at the bottom and too
  high at the top.
- Reports: [three_country_comparison.md](../reports/three_country_comparison.md) (every table),
  [three_country_summary.md](../reports/three_country_summary.md) (plain language).

#### d) Do simple rules travel as well as the model?

*Trisha's analysis (`src/survey/rules_transfer.py`, 2026-10-27), rerun here with identical results.* Rules need no
training. "Older first" and "richer first" take their direction from Zimbabwe, where older and richer women were slightly
more often anemic; the models are fit on all of Zimbabwe and applied unchanged. Zimbabwe is cross-validated by village.

| | Zimbabwe (cross-validated) | Malawi (untouched) | Zambia (untouched) |
|---|---|---|---|
| Random order (rule) | 0.493 [0.480, 0.507] | 0.502 [0.489, 0.515] | 0.502 [0.487, 0.516] |
| Pregnant women first (rule) | 0.504 [0.490, 0.517] | 0.515 [0.503, 0.528] | 0.512 [0.497, 0.527] |
| Older women first (rule, direction from Zimbabwe) | 0.517 [0.503, 0.530] | 0.484 [0.471, 0.497] | 0.483 [0.466, 0.499] |
| Richer women first (rule, direction from Zimbabwe) | 0.506 [0.490, 0.522] | 0.488 [0.475, 0.503] | 0.483 [0.466, 0.499] |
| **Base 6, logistic regression (trained on Zimbabwe)** | **0.580 [0.566, 0.593]** | **0.568 [0.555, 0.581]** | **0.565 [0.549, 0.580]** |
| Base 6, gradient boosting (trained on Zimbabwe) | 0.570 [0.556, 0.583] | 0.548 [0.534, 0.561] | 0.545 [0.529, 0.559] |

- **The one-question rules don't travel.** In Zimbabwe "older first" helps a little (0.517) and "richer first" barely
  (0.506, CI includes 0.5). In Malawi and Zambia both **flip** to at or below a coin flip (0.48-0.49): there, younger and
  poorer women are, if anything, the slightly riskier ones.
- **The model does travel:** 0.57 in both countries, ahead of every rule.
- So a model on several questions is the safer choice across countries, even though each question alone is weak.

![Rules vs models across countries](../reports/figures/rules_transfer.png)

### 3.6 Is the village split too harsh?

We hold out whole villages, so the test measures new villages. A random split over women instead measures new women
from villages already surveyed. Best model (Hb ranking), 5 x 5 cross-validation, with the paired difference:

| | Any anemia: village → random | Moderate or severe: village → random |
|---|---|---|
| Zimbabwe | 0.617 → 0.617 (-0.000 [-0.005, +0.004]) | 0.666 → 0.666 (+0.001 [-0.007, +0.009]) |
| Malawi | 0.630 → 0.637 (+0.007 [+0.002, +0.011]) | 0.677 → 0.679 (+0.001 [-0.006, +0.009]) |
| Zambia | 0.610 → 0.615 (+0.004 [-0.001, +0.010]) | 0.665 → 0.677 (+0.012 [+0.003, +0.021]) |

- **No.** The random split gains at most +0.017, for any model other than the dummy, in any country. The largest gains
  are for the models on all questions in Zambia.
- **The village split is not what holds the scores down.** The model sees each woman's own answers, not her village, so
  having her neighbours in training gives it little to use.
- Report: [three_country_comparison.md](../reports/three_country_comparison.md).

### 3.7 Supporting checks and exploratory variants

These back up the parts above. None of them changes a headline.

| Check | Answer | Report |
|---|---|---|
| Does TabPFN, a pretrained model for tables, do better? | it matches the Hb ranking: 0.617 in cross-validation, 0.607 [0.577, 0.634] on the locked test | [zimbabwe_tabpfn.md](../reports/zimbabwe_tabpfn.md) |
| Does the model rank villages, or only repeat region? | it ranks villages: Spearman 0.42 vs 0.30 for region | [zimbabwe_area_check.md](../reports/zimbabwe_area_check.md) |
| Did the 70%-blank rule throw away signal? | no: at most +0.005 | [zimbabwe_blank_sensitivity.md](../reports/zimbabwe_blank_sensitivity.md) |
| Where does the Hb ranking's gain come from? | about half region, half the other questions | [zimbabwe_hb_sources.md](../reports/zimbabwe_hb_sources.md) |
| Is it predicting Hb, or just many questions in a flexible model? | both: predicting Hb beats yes/no for gradient boosting (+0.022 [+0.014, +0.030]), but a TabPFN yes/no classifier matches it; also what the model leans on, and budget curves | [zimbabwe_hb_vs_class.md](../reports/zimbabwe_hb_vs_class.md) |
| Four pre-registered exploratory variants | TabPFN predicting Hb scores 0.628 (cross-validation only); the others don't help | [zimbabwe_exploratory.md](../reports/zimbabwe_exploratory.md) |
| Does a bigger model help on the 6 base questions, or just memorise? (Trisha; each country on its own, any anemia, village split) | it memorises: an unrestricted gradient boosting fits the training women at 0.83-0.87 AUROC but scores lower on new villages than logistic regression: Zimbabwe 0.532 [0.518, 0.545] vs 0.580 [0.566, 0.593], Malawi 0.535 [0.521, 0.548] vs 0.585 [0.572, 0.598], Zambia 0.518 [0.504, 0.533] vs 0.576 [0.561, 0.592]. The dashed "ceiling" in the figure (0.83-0.87) is what memorising every answer combination reaches on the training women. It is not the best score possible on new women | [within_country.png](../reports/figures/within_country.png) |
| Do village map data (malaria, bed nets, rainfall, travel time, night lights) add to the questions? (covariates, all three countries, cross-validation only; the same six covariates chosen before running, 2020 values for Malawi and Zambia) | barely. Of 12 pre-registered gains in AUROC only one excludes zero: Zimbabwe base 6, any anemia, +0.011 [+0.001, +0.022]. Malawi: base 6 +0.001 [-0.004, +0.005], all questions +0.001 [-0.002, +0.003]. Zambia: base 6 +0.006 [-0.002, +0.015], all questions +0.003 [-0.001, +0.008]. Place still beats covariates: Malawi district alone is 0.064 [0.042, 0.086] above them for any anemia. Where malaria is common it points the expected way (prevalence alone, any anemia: Malawi 0.525 [0.508, 0.543], Zambia 0.528 [0.509, 0.548]), but weakly; in Zimbabwe more malaria went with *less* anemia (0.448 [0.428, 0.467]), most likely geography | [covariates.md](../reports/covariates.md) |

### 3.8 History

What was done when, and the old stage numbers ("Stage 29" and so on) with their old file names, are in
[CHANGELOG.md](../CHANGELOG.md).

### 3.9 Comparison with Chemhaka et al. [1]

Chemhaka et al. [1] report a random forest AUC of 0.815 on the same Zimbabwe 2015 survey. As described in their paper,
SMOTE balancing was applied to the dataset before an 80/20 split of women, so synthetic anemic women end up in the test
set. The paper does not discuss this. We ran their pipeline as described and then the same model evaluated on real
women only (`src/survey/chemhaka_replication.py`; building villages only, comparisons written down before running).

| Random forest, their 8 features | AUROC |
|---|---|
| Paper (reported) | 0.815 |
| Their pipeline as described: SMOTE on all rows, then the 80/20 split | 0.813 [0.791, 0.834] |
| SMOTE inside training folds only, scored on real women | 0.546 [0.528, 0.565] |
| No SMOTE | 0.549 [0.530, 0.568] |
| SMOTE inside training folds, village split | 0.545 [0.527, 0.563] |
| *Baselines on real women:* province share (rule) | 0.567 [0.545, 0.588] |
| *Baselines on real women:* logistic regression, same 8 features | 0.609 [0.590, 0.628] |

- **Their pipeline reproduces their numbers:** AUROC 0.813 vs 0.815, and their Table 4 too (random forest accuracy
  0.738 vs 0.74, MCC 0.478 vs 0.48).
- **SMOTE before the split adds +0.267 [+0.240, +0.294]** to the AUROC. Done inside the training folds, SMOTE changes
  nothing (-0.002 [-0.006, +0.001]).
- **On real women their random forest scores 0.546,** below the province rule (0.567) and below a logistic regression
  on the same 8 features (0.609, in line with our own models).
- **Why (a follow-up, not decided in advance):** SMOTE averages label codes, so 84% of synthetic women have values no
  real woman has (education 1.4, say), and all of them are anemic. The model learns to spot them. Scored on the real
  women in the same test set, the as-described random forest drops to 0.596 [0.558, 0.634].
- **Caveats:** our sample (5,363 women, 26.5% anemic) is close to theirs (5,412, 24.1% weighted) but not identical;
  SMOTE is our own implementation of the standard method and the models use default settings (the paper reports none).
  We can say their pipeline *as described* reproduces their numbers, not that it is exactly what they ran.

Full tables: [reports/chemhaka_replication.md](../reports/chemhaka_replication.md).

## 4. What it means

- **The survey answers are a weak but portable screen.** It is the same strength in three countries and across 9 years.
- **The ceiling is the information in the questions,** not the model (6 questions vs 482, logistic regression vs gradient
  boosting vs TabPFN), the split (village vs random) or the country.
- **On its own it is not a good individual screen.** To catch 90% of anemic women a clinic would still test 82 of every
  100, instead of 90.
- **It is more useful in two narrower roles:**
  1. **Finding areas.** It ranks villages better than region alone.
  2. **Finding the sickest women.** It is stronger for moderate or severe anemia (0.68), where testing the top 20% finds
     about 38% of cases.
  It could serve as the first step of a two-step screen, followed by a better signal such as the eyelid photo.
- **Practical lessons:**
  1. Split by village.
  2. Lock a test away before looking.
  3. Write choices down before running.
  4. Put a region baseline next to any model, because region alone carries part of the signal.

## 5. Ethics and data use

- **No individual data in this repository.** Survey records and per-woman results stay on our machines: `data/` and
  `results/` are gitignored. Only code, configs and aggregate reports are committed.
  - The `*_inventory.csv` and `*_univariate.csv` reports hold column labels and summary statistics only.
- **DHS data is used under the DHS Program's registration terms and cannot be shared.** Anyone reproducing this must
  register and download the files themselves.
- **Not a diagnostic tool.** Nothing here is clinically validated.

## 6. Limitations

- **Survey rounds differ.** Zimbabwe is 2015; Malawi and Zambia are 2024. Transfer mixes country with time.
- **Hb is measured once per woman,** from a drop of blood, and adjusted for altitude and smoking. Measurement noise caps
  how well anything can predict it.
- **Region may stand for survey logistics** (teams, devices) as well as for real differences in risk.
- **Zimbabwe's locked test is spent.** Confirming any new Zimbabwe model needs a new survey round, such as an untouched
  older DHS wave.
- **Cross-sectional data.** These are associations, not causes.
- **Moderate or severe uses one cutoff (< 10.0 g/dL) for everyone.** It is stricter than WHO 2011 for non-pregnant women.
- **Malawi's missing wealth index** (408 women) is filled in inside the models.

## 7. Reproducing

```bash
python3.12 -m venv .venv          # Python 3.11 or newer
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q               # unit tests on made-up data, no real data needed
```

**Data (never committed).** Register with the DHS Program, download the Individual Recode Stata files, and unpack them:

| Survey | Folder |
|---|---|
| Zimbabwe 2015 | `data/raw/dhs/zimbabwe/` (the `ZWIR72DT` folder) |
| Malawi 2024 | `data/raw/dhs/malawi/` (the `MWIR81DT` folder) |
| Zambia 2024 | `data/raw/dhs/zambia/` (the `ZMIR81DT` folder) |

See [DATA.md](../DATA.md) for what to request and where to put it. See [CONTRIBUTING.md](../CONTRIBUTING.md) for the working rules.

TabPFN (used in the Zimbabwe analysis: `tabpfn_cv`, `repeated_cv`, `exploratory`) also needs a `TABPFN_TOKEN` in a `.env` file at the repo root (gitignored) and its
licence accepted on the Prior Labs website.

**The easy way: `make`.** It runs the scripts below in order and skips any step whose results file already exists. It
never reruns a step just because an earlier file changed, so it can't start hours of work, or score a locked test again,
by accident. To redo a step, delete its `results/*.json` file.

```bash
make test        # unit tests
make baseline      # about 2 minutes        make transfer    # about 1 minute
make zimbabwe     # several hours           make countries   # about 1.5 hours
make severity     # about 4 minutes         make covariates  # a few minutes
make trisha       # Trisha's checks         make chemhaka    # about 3 minutes
make all         # everything
make -n countries  # show what would run, without running it
```

The same tests run automatically on GitHub for every push and pull request (`.github/workflows/tests.yml`), without
TabPFN or PyTorch and never with data. That check also fails if anything under `data/` or `results/` is committed.

**Or by hand,** in this order (later scripts read what earlier ones save):

```bash
# Six-question pipeline
python -m src.survey.build_dataset         # DHS -> data/processed/{country}.parquet
python -m src.survey.audit                 # coding checks
python -m src.survey.train_baselines       # baselines, ~2 min
python -m src.survey.transfer              # transfer to Malawi and Zambia, ~2 min

# Zimbabwe analysis (in this order)
python -m src.survey.select_features       # cleaning and the locked village split
python -m src.survey.screen_features       # single-question screen, repeat rule
python -m src.survey.select_models         # model comparison
python -m src.survey.final_test            # locked test (already used; never score new models on it)
python -m src.survey.tabpfn_cv             # TabPFN
python -m src.survey.repeated_cv           # repeated cross-validation: several hours, cached in data/processed/zimbabwe_oof/
python -m src.survey.severity              # moderate or severe target
python -m src.survey.area_check            # does it rank villages beyond region?
python -m src.survey.blank_sensitivity     # the 70%-blank rule check
python -m src.survey.hb_sources            # where the Hb ranking gain comes from
python -m src.survey.hb_vs_class           # Hb ranking vs classifier
python -m src.survey.exploratory           # exploratory variants (cross-validation only)
python -m src.survey.hb_top10              # Hb ranking on the top 10 questions (reads repeated_cv's cache)

# Three-country analysis (each country on its own)
python -m src.survey.select_features malawi && python -m src.survey.screen_features malawi
python -m src.survey.select_features zambia && python -m src.survey.screen_features zambia
python -m src.survey.countries             # about 1.5 hours, cached in data/processed/three_country_oof/
python -m src.survey.countries calibration # only the calibration figure, a few minutes
python -m src.survey.severity_curve        # AUROC below stricter Hb cutoffs (reads countries' saved predictions)
python -m src.survey.severity_bands        # AUROC by Hb band and at the extremes
python -m src.survey.severity_topk         # share of each severity group inside the tested top 20% / 30%

# Trisha's checks (six-question pipeline; after build_dataset)
python -m src.survey.funnel                # women left at each cleaning step
python -m src.survey.within_country        # bigger models on the 6 questions: overfit test
python -m src.survey.rules_transfer        # simple rules vs the Zimbabwe model across countries

# Covariates analysis (village map data, three countries; needs ZWGC72FL, MWGC81FL and ZMGC81FL in data/raw/dhs/<country>/)
python -m src.survey.covariates            # reads the three-country saved predictions; a few minutes

# Comparison with Chemhaka et al. (needs the Zimbabwe locked split from select_features)
python -m src.survey.chemhaka_replication  # SMOTE before vs after the split; about 3 minutes
```

Every script writes `results/<name>.json` (metrics, config, git commit) and a report in `reports/`.

## 8. Reports and files

**Suggested reading order:** [reports/README.md](../reports/README.md) lists every survey report by part, in the same order
as Section 3.

| File | What it does |
|---|---|
| `src/survey/__init__.py` | the run order and the role of every script |
| `src/survey/build_dataset.py`, `audit.py` | six-question pipeline: verified variables → one clean table per country; coding checks |
| `src/survey/train_baselines.py`, `transfer.py` | six-question baselines; transfer and recalibration |
| `src/survey/select_features.py`, `screen_features.py` | Zimbabwe and three-country analyses: cleaning, locked split, repeat rule (any country) |
| `src/survey/select_models.py` to `exploratory.py` | Zimbabwe analysis (each file's first lines say what it does and its role) |
| `src/survey/hb_top10.py` | Zimbabwe: the Hb ranking on the top 10 questions |
| `src/survey/countries.py` | three-country analysis |
| `src/survey/severity_curve.py`, `severity_bands.py`, `severity_topk.py` | is it better for the sickest women? (three countries, saved predictions) |
| `src/survey/funnel.py`, `within_country.py`, `rules_transfer.py` | Trisha's checks: data funnel, overfit test, rules vs models across countries |
| `src/survey/covariates.py` | covariates analysis: village map data, three countries |
| `src/survey/chemhaka_replication.py` | comparison with Chemhaka et al. 2025 |
| `src/common/` | metrics with bootstrap CIs, village and random splits, config loading and results saving, report tables |
| `configs/default.yaml` | seed and bootstrap settings |
| `configs/survey.yaml`, `feature_selection.yaml`, `countries.yaml`, `covariates.yaml`, `hb_top10.yaml`, `chemhaka_replication.yaml` | every other setting, cutoff and pre-registered rule |
| `tests/` | unit tests on made-up data: metrics, paired differences, splits, cleaning rules, labels, and that locked-test labels never reach training |

## 9. Glossary

- **AUROC:** the chance that a model scores a random anemic woman higher than a random non-anemic one. 0.5 is a coin
  flip, 1.0 is perfect.
- **PR-AUC:** like AUROC but focused on the anemic group. Chance level equals the share who are anemic.
- **Sensitivity at 90% specificity:** the share of anemic women caught when only 10% of non-anemic women are flagged.
- **Recall at a 30% testing budget:** the share of anemic women found if only the 30% with the highest predicted risk
  get a blood test. Random testing finds 30%.
- **Tests saved per 100 women:** rank everyone, test from the top, and stop once 90% of cases are found. Random order
  needs 90 tests per 100 women. The number saved is 90 minus what the model needs.
- **Calibration:** whether predicted risks match reality: of women given 30%, are about 30% anemic? Brier score is the
  average squared error of the predicted chance; lower is better.
- **Village (cluster):** a DHS sampling area, a village or a city neighbourhood. About 12-23 tested women each, depending
  on the survey.
- **Village split / random split:** hold out whole villages (new villages) / hold out women at random (new women from
  villages already surveyed).
- **Locked test:** villages set aside before any analysis and scored once at the end.
- **Pre-registration:** writing the model, target and success rule into the config before running it.
- **Bootstrap 95% CI:** resample whole villages 2000 times and report the range holding the middle 95% of scores.
- **Paired difference:** two models scored on the same women and resampled together, so their difference has its own
  CI.

## 10. Next steps

These need files we don't have yet:

1. **A new, untouched test.** An older Zimbabwe DHS wave, since Zimbabwe's locked test is spent.
2. **Paired data.** An eyelid photo and survey answers from the same women, to test the two-step screen for real.

## References

1. Chemhaka et al. Socioeconomic and demographic factors associated with anaemia among women of reproductive age in
   Zimbabwe: a supervised machine learning approach. 2025. doi:10.1186/s12982-025-00524-7
2. The DHS Program. Demographic and Health Surveys: Zimbabwe 2015 (ZWIR72), Malawi 2024 (MWIR81), Zambia 2024 (ZMIR81),
   Individual Recode. ICF.
