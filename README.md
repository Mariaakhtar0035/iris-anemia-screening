# IRIS: non-invasive anemia risk screening

**Can a phone photo of the eyelid, or a few routine survey questions, tell health workers who to test for anemia
first? And does a model built in one place still work in another?**

Student research project by team IRIS in RBC Borealis's *Let's SOLVE it* mentorship program (fall 2026).

> **Research code only.** Nothing here is clinically validated. It is not a medical device and must not be used to
> diagnose anyone.

## Overview

About a quarter of the world's population is anemic, and confirming it needs a blood test that many clinics can't run
for everyone. We studied two cheaper signals and, above all, whether the numbers hold up under an honest evaluation:

| Part | Signal | Data | Long write-up |
|---|---|---|---|
| **Image side** | how pale the inside of the lower eyelid is (also nails and palms) | CP-AnemiC (Ghana children), Eyes-Defy-Anemia (India and Italy adults), Moscow fingernails, Ghana palms and nails | [docs/image_analysis.md](docs/image_analysis.md) |
| **Survey side** | routine answers: age, pregnancy, wealth, education, contraception, urban/rural | DHS Individual Recode: Zimbabwe 2015, Malawi 2024, Zambia 2024 | [docs/survey_analysis.md](docs/survey_analysis.md) |

## Key findings

AUROC: 0.5 = coin flip, 1.0 = perfect. Brackets are bootstrap 95% confidence intervals (2000 resamples).

### Image side

**1. The published eyelid results are inflated.** Both papers test on photos the model has already seen.

| Dataset and model | Published | Our rerun | No photo in both training and test |
|---|---|---|---|
| CP-AnemiC, ResNet50 [1] | 84.79% accuracy | 85.1% | **77.5%**: 212 of the 710 rows are exact copies of other photos |
| Eyes-Defy, ViT [2] | 98.47% accuracy | 95.6% (5 splits) | **88.5%**, the same as "every Indian photo is anemic" (88.6%) |

**2. On Ghana eyelids, 29 color numbers beat whole-image models.** 388 photos with no copy, Hb < 11.0 g/dL,
5-fold cross-validation x 5 repeats, split by photo.

| Model | Input | AUROC | PR-AUC | Sensitivity at 90% specificity |
|---|---|---|---|---|
| Dummy | - | 0.493 [0.435, 0.549] | 0.426 [0.367, 0.491] | 0.109 [0.000, 0.155] |
| Rule: less red = anemic (no training) | eyelid redness | 0.650 [0.597, 0.705] | 0.555 [0.483, 0.645] | 0.273 [0.135, 0.354] |
| DINOv2 probe (frozen) | whole cut-out | 0.672 [0.616, 0.723] | 0.583 [0.507, 0.665] | 0.273 [0.156, 0.389] |
| ViT-B/16 (fine-tuned, 1 seed) | whole cut-out | 0.715 [0.661, 0.765] | 0.637 [0.559, 0.707] | 0.261 [0.169, 0.344] |
| VisionFM (eye-pretrained, fine-tuned, 1 seed) | whole cut-out | 0.785 [0.739, 0.829] | 0.729 [0.658, 0.802] | 0.430 [0.312, 0.560] |
| Logistic regression | 29 color numbers | 0.680 [0.627, 0.730] | 0.580 [0.503, 0.663] | 0.267 [0.130, 0.345] |
| MLP | 29 color numbers | 0.870 [0.832, 0.904] | 0.807 [0.735, 0.875] | 0.685 [0.552, 0.800] |
| **TabPFN** (pretrained for small tables) | 29 color numbers | **0.919 [0.893, 0.945]** | 0.874 [0.822, 0.923] | 0.758 [0.656, 0.855] |

Adding age and sex helps no model. TabPFN adds 0.049 [0.023, 0.078] over the MLP, so most of the gain is in the
numbers, not the model.

**3. But the Ghana score is not all anemia.**

- **It doesn't travel.** Trained on Ghana and tested on Eyes-Defy adults, TabPFN gets 0.602 [0.528, 0.676]; the
  untrained rule gets 0.835 [0.779, 0.884].
- **It is fragile.** Making the same Ghana photos 15% darker drops TabPFN to 0.708 [0.655, 0.756].
- **It carries a trace of how the photos were handled.** Every model's Ghana score jumps at the Hb 11.0 cutoff instead
  of following Hb, and no score is better for the sickest children (TabPFN 0.749 [0.683, 0.810] at Hb < 8). India,
  Italy and Moscow show no such jump.

**4. Under fixed lighting, color works.** Fingernails of 250 Moscow adults photographed in one light box: logistic
regression 0.818 [0.755, 0.872] against the rule's 0.703 [0.632, 0.770], with no shortcut found.

**Lesson:** the photos matter more than the model. The next step is data taken the same way everywhere: the same
light, the same camera and a color card in every photo.

### Survey side

| Question | Answer |
|---|---|
| Do 6 routine questions predict anemia in Zimbabwe? | weakly: logistic regression **0.580 [0.566, 0.593]**, PR-AUC 0.323 [0.307, 0.341], sensitivity at 90% specificity 0.146 [0.123, 0.163]. Testing the top 30% finds 38% of anemic women instead of 29% |
| Does that model work unchanged in Malawi and Zambia, surveyed 9 years later? | yes, with little loss: 0.568 [0.555, 0.581] and 0.565 [0.549, 0.580] |
| Can choosing from all 482 questions do better? | a little: the best model scores 0.614 [0.585, 0.643] on Zimbabwe's locked test |
| Is it better for moderate or severe anemia (Hb < 10.0 g/dL)? | somewhat: 0.684 [0.639, 0.726] on the locked test |
| What would it save a clinic? | little: 8 [2, 11] blood tests per 100 women while still catching 90% of anemic women |

**Lesson:** the survey signal is real but weak, and the same strength in all three countries. What limits it is the
information in the questions, not the model, the split or the country.

## How we kept the numbers honest

- **Leakage-free splits.** Images are split by photo or patient, with copies removed or kept on one side, and by
  hospital or photo session where the data allows. Survey data is split by village (DHS cluster).
- **Baselines next to every model:** a dummy and a simple rule (less red = anemic; pregnant women first; the region's
  anemia share).
- **More than accuracy.** Every result reports AUROC, PR-AUC and sensitivity at 90% specificity. Survey results also
  report recall when the top 30% are tested, Brier score and calibration.
- **Confidence intervals everywhere:** 2000 bootstrap resamples of whole photos, patients or villages. Differences
  between two models are paired: both are scored on the same people.
- **Decisions written down first.** Later analyses fix their success rule in the config before they run, and every
  result is reported, whether it helped or not.
- **Reproducible runs.** The seed is 42 everywhere and all settings live in `configs/*.yaml`. Every run saves its
  metrics, config and git commit to `results/*.json`.

## Anemia definitions

Cutoffs differ between datasets by design: children vs adults, and each dataset's own labels. Every report states the
one it uses.

| Dataset | People | Anemic if | Set in |
|---|---|---|---|
| CP-AnemiC (Ghana) | children 6-59 months | Hb < 11.0 g/dL | `configs/default.yaml` |
| Eyes-Defy-Anemia (India, Italy) | adults | WHO by sex: women < 12.0, men < 13.0 g/dL (pregnancy not recorded; assumed not pregnant). The ViT replication uses that paper's own cutoffs | `configs/cross_dataset.yaml` |
| Moscow fingernails (Yakimov et al.) | adults | Hb < 12.0 g/dL for everyone (the file has no sex column) | `configs/nails.yaml` |
| Ghana palms and nails (Asare et al.) | children under 6 | the dataset's own label (no Hb, cutoff not stated); when linked to a child's eyelid record, Hb < 11.0 g/dL | `configs/ghana_sites.yaml`, `configs/ghana_link.yaml` |
| DHS | women 15-49 | any anemia: DHS `v457`, Hb adjusted for altitude and smoking < 12.0 g/dL (< 11.0 if pregnant). Moderate or severe: adjusted Hb < 10.0 g/dL for everyone | `configs/survey.yaml`, `configs/feature_selection.yaml`, `configs/countries.yaml` |

## Repository layout

```
configs/      one YAML per analysis: seeds, cutoffs, hyperparameters, pre-registered success rules
src/common/   metrics, bootstrap CIs, grouped splits, results I/O (shared by both sides)
src/eyelid/   image side: audits, eyelid cut-outs, color numbers, models, checks
src/*.py      image side: fingernails, Ghana palms and nails, fusion simulation, summary and figures
src/survey/   survey side: DHS cleaning, models, transfer (src/survey/__init__.py lists the run order)
tests/        unit tests on made-up data (no real data needed)
reports/      generated reports and figures, aggregate numbers only (reports/README.md is the index)
docs/         long write-ups: image side, survey side, the paper section on the photo-handling trace
data/         raw and processed data (never committed)
results/      one JSON per run (never committed)
```

## Proof of concept

Two demos show each side's pipeline and its main pitfall on made-up data. They need no dataset, so anyone can run
them after `pip install -r requirements.txt`. Settings are in `configs/demo.yaml`.

```bash
python -m src.demo.eyelid   # about 30 s
python -m src.demo.survey   # about 20 s
```

- **Eyelid.** 400 made-up children (anemic = Hb < 11.0 g/dL). Each eyelid photo is paler for lower Hb, with lighting
  and child-to-child noise. The photos go through the real pipeline: cut-out, 29 color numbers, logistic regression.
  On clean photos the model scores 0.79 and the "less red" rule 0.74; with 20 tests per 100 children it finds 16 of
  42 anemic children, where random testing finds 8. Then the anemic photos alone get a mild brightening, the kind of
  handling trace we found in Ghana. AUROC rises to 0.99, and the step-at-the-cutoff check flags it. On the clean
  photos it doesn't.
- **Survey.** 6,000 made-up women in 200 villages, with six answers that shift risk a little (labels drawn to stand in
  for DHS `v457`). Logistic regression split by village scores 0.57, close to the real 0.58. Then the leak in the
  published survey model: synthetic patients (SMOTE) made before the train/test split give a random forest 0.81, the
  paper's number. Made from the training villages only, the same forest gets 0.46, the same as with no SMOTE at all.

## Getting started

Requires Python 3.11 or newer.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q        # unit tests, no data needed
ruff check .               # lint
```

**Data.** No data is in this repository. Each dataset has to be downloaded from its source and placed under
`data/raw/`:

- DHS survey files need registration with the DHS Program. See [DATA.md](DATA.md).
- The image datasets (CP-AnemiC, Eyes-Defy-Anemia, fingernails, palms) are listed with their sources, licenses and
  folders in [docs/image_analysis.md, Section 10](docs/image_analysis.md#10-reproducing).

TabPFN needs a `TABPFN_TOKEN` in a git-ignored `.env` file at the repo root.

**Running.**

- **Survey side:** `make all` runs every survey analysis in order and skips steps whose results already exist
  (`make -n all` shows what would run).
- **Image side:** each analysis is a module run from the repo root, for example:

  ```bash
  python -m src.eyelid.audit               # CP-AnemiC audit: duplicates and labels
  python -m src.eyelid.ceiling             # Ghana model ladder, from the rule to TabPFN
  python -m src.eyelid.model_vs_features   # MLP vs TabPFN on the 29 numbers, age and sex
  ```

  The full order is in [docs/image_analysis.md, Section 10](docs/image_analysis.md#10-reproducing).

Every report in `reports/` names the script that wrote it.

## Documentation

| Document | What's in it |
|---|---|
| [docs/image_analysis.md](docs/image_analysis.md) | the image side as a paper: data, methods, every result, discussion, limitations |
| [docs/survey_analysis.md](docs/survey_analysis.md) | the survey side as a paper, in the same shape |
| [PROGRESS.md](PROGRESS.md) | every image-side strategy we tried, why, and whether it worked, in plain language |
| [docs/paper_section_trace.md](docs/paper_section_trace.md) | the photo-handling trace and the checks that detect it, written as a paper section |
| [docs/hb_experiments_explained.md](docs/hb_experiments_explained.md) | predicting the Hb number and moving models between sites, for readers new to machine learning |
| [reports/README.md](reports/README.md) | index of every report, by question |
| [docs/materials/](docs/materials/README.md) | final deliverables: the one-page summary, the final presentation (PDF), every write-up and key figure |
| [CHANGELOG.md](CHANGELOG.md) | survey stage numbers and the old file names |
| [CONTRIBUTING.md](CONTRIBUTING.md) | working rules for changes |

## Ethics and data use

- **No individual data is committed.** Photos, survey records and per-person results stay on our machines; only code,
  configs and aggregate reports are in git. CI fails if anything under `data/` or `results/` is tracked.
- **Each dataset's terms are followed.** CP-AnemiC is for academic use. Eyes-Defy asks users to cite its papers. DHS
  data is used under the DHS Program's terms and cannot be shared.
- **Fairness.** Eyelid color varies with skin tone, camera and light. Our results show how easily models latch onto
  site and camera differences, which could make a deployed tool fail unevenly across populations.

## Main limitations

- No dataset links a photo to survey answers for the same person, so combining the two signals is only simulated.
- The populations differ: young children (CP-AnemiC), adults including men (Eyes-Defy), women 15-49 (DHS).
- The image test sets are small, and Italy's anemic patients were nearly all photographed in one early batch.
- Zimbabwe's survey is from 2015 and Malawi's and Zambia's from 2024, so survey transfer mixes country with time.

Full lists: [image side](docs/image_analysis.md#9-limitations), [survey side](docs/survey_analysis.md#6-limitations).

## References

1. P. Appiahene et al. CP-AnemiC: A conjunctival pallor dataset and benchmark for anemia detection in children.
   *Medicine in Novel Technology and Devices*, 2023. doi:10.1016/j.medntd.2023.100244
2. O. Ramos-Soto et al. Non-invasive anemia detection from conjunctiva and sclera images using vision transformer with
   attention map explainability. *Scientific Reports* 15, 44142, 2025. doi:10.1038/s41598-025-32343-w
3. R. Maglietta, M. E. Griseta, F. Clemente, A. Guarini, G. Dimauro. Eyes-defy-anemia dataset, described in: Advances
   in the automated diagnosis of anemia: a shared Eyes-defy-anemia dataset and a novel non-invasive system with
   machine learning.
4. Chemhaka et al. Socioeconomic and demographic factors associated with anaemia among women of reproductive age in
   Zimbabwe: a supervised machine learning approach. 2025. doi:10.1186/s12982-025-00524-7
5. The DHS Program. Demographic and Health Surveys: Zimbabwe 2015 (ZWIR72), Malawi 2024 (MWIR81), Zambia 2024
   (ZMIR81), Individual Recode. ICF.

## License

[MIT](LICENSE) for the code. The datasets keep their own licenses and are not included.
