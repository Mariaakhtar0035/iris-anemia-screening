# Can eyelid photos and survey answers flag anemia across populations?

*Student research project for RBC Borealis's Let's SOLVE it mentorship program. Working branch: `jaineel`.
Every strategy we tried, why, and whether it worked, in plain English: [`PROGRESS.md`](../PROGRESS.md).*

> **Key findings at a glance**
>
> **Part I: the published eyelid results**
>
> | | Published | We reproduce it? | Photos kept out of training |
> |---|---|---|---|
> | CP-AnemiC, ResNet50 [1] | 84.79% | **yes**, 85.1% | 77.5% |
> | Eyes-Defy, ViT [2] | 98.47% | **close**, 95.6% (5 splits) | 88.5%, same as "Indian photo = anemic" (88.6%) |
>
> - Both papers test on photos the model has already seen (copies, or flipped versions). Removing that costs 7-8 accuracy points.
> - On Eyes-Defy the published model mostly learns *which country* a photo is from. Within India it is at chance (AUROC 0.53).
>
> **Part II: does anything carry over to new populations?**
>
> | Question | Answer (AUROC; 0.5 = coin flip) |
> |---|---|
> | Eyelid model trained on Ghana children, tested on Italian/Indian adults | learned models break (0.32-0.62); the untrained "less red = anemic" rule holds up best (**0.84**), but only 0.67 within India, and Italy's score is mostly a photo-batch effect (Part III) |
> | Survey answers (age, pregnancy, wealth, education, contraception, urban/rural) in Zimbabwe | weak signal, **0.58**; testing the top 30% finds 38% of anemic women vs 29% at random |
> | Same survey model, unchanged, in Malawi and Zambia | keeps its small signal (**0.57**, 0.57), calibration stays close |
> | Survey + eyelid score together (**simulation**, no paired data exists) | the eyelid score would do most of the work; the survey adds about 0.01-0.02 |
>
> **Part III: following up the mentors' eyelid advice**
>
> | Question | Answer |
> |---|---|
> | How far can each eyelid dataset be pushed on its own? | Ghana children: TabPFN (a model pretrained for small tables) on 29 color numbers reaches **0.92**, gradient boosting 0.85, both still rising with more photos; a fine-tuned ViT scores 0.72 and the eye-pretrained VisionFM 0.79 fine-tuned. India: nothing beats the untrained rule (0.67) |
> | Why do populations differ? | the dataset is obvious from the pixels (AUROC 0.99-1.00); Italy's anemic photos sit almost all in one early batch, which alone predicts anemia at 0.91 |
> | Does debiasing help? | it closes the country gaps (rank gap 0.39 -> 0.10) but doesn't raise AUROC inside any country |
> | What would it save a clinic? | to catch 90% of anemic children, test 50% (TabPFN) instead of 90%; to catch all, test 83-98% |
> | Does color work without camera and batch differences? | on fingernails photographed in one light box (250 Moscow adults), logistic regression reaches **0.82**, the same on held-out photo sessions, and the no-color control sits at chance |
> | Do other body sites work in Ghana children? | palm photos: **0.91** (TabPFN), as good as the eyelid, no shortcut found; fingernail cut-outs: 0.80. Linked per child by file number (Section 6.9): adding nail and palm helps the weaker models (+0.06 to +0.09), TabPFN only +0.02 (CI crosses 0) |
> | Does DINOv2 help if we fine-tune it, or feed its features to TabPFN? | no: fine-tuned DINOv2 **0.69** (frozen 0.67); next to the 29 color numbers its features cost TabPFN 0.02 (0.92 -> 0.90) (Section 6.11) |
> | Does the Ghana eyelid model catch the sickest children? | **no more than the mild ones**: severe 81%, moderate 73%, mild 79% caught; inside the anemic group the score doesn't follow Hb (Section 6.12) |
> | Is the TabPFN eyelid result cheating? | **no**: shuffled labels at chance, redness alone 0.88, no model-choice optimism; but on 61 differently processed Ghana photos it drops to 0.59, below the plain rule (0.67) (Section 6.14) |
> | Does the score read anemia, or how the photos were handled? | **Ghana: partly the handling.** Every model's Ghana score jumps at the Hb 11 cutoff instead of following Hb (TabPFN near the cutoff 0.94, a steady signal would give 0.72); India, Italy and Moscow pass. A 15% brightness change costs TabPFN 0.21. So the Ghana 0.92 is not a clean anemia number (Section 6.15) |
> | Can the trace be taken out, and does it reach the Hb number? | **No clean Ghana number with this data**: a model trained only on differences inside each folder also loses 0.15-0.41 on the clean datasets. No Ghana Hb model follows Hb inside the anemic group and the best one jumps at the cutoff, so the Ghana Hb error (1.38 vs 1.71 g/dL) is mostly the folder (Section 6.16) |
> | Is TabPFN fragile everywhere? | **Only on the Ghana sets**: small color edits break it on 4-7 of 7 edits there and on none of 7 in India, Italy and Moscow. Training on color-edited copies cuts the Ghana eyelid cost from 0.21 to 0.05, but the jump stays (Section 6.17) |
> | Can the trace be measured, and would our checks catch one? | the score's step at the cutoff is clear on all three Ghana sets and absent elsewhere, but taking it out removes too much, so still **no clean Ghana number**. A mild edit of one folder in clean data adds **0.06-0.27** AUROC, and the jump test catches only 10 of 24 such plants (Section 6.18) |
> | Where in the photo is the Ghana trace? | **all through the cut-out**, not its edge: the inner half alone (0.90) and the outer ring alone (0.89) both still jump (Section 6.19) |
> | Is there a Ghana TabPFN number without the trace? | **no**: redness-only TabPFN still carries it, and a model that can only say "less red = more anemic" just matches the rule (about 0.60); Ghana cutoff Hb < 11.0 g/dL (Section 6.20) |
> | Is the combined Ghana result fair and free of shortcuts? | fair: no gap between girls and boys or younger and older children widens. But the eyelid cut-outs' size and shape alone score **0.69**, a shortcut; the color models don't use it (Section 6.10) |
>
> *Research code only. This is not a medical device and must not be used to diagnose anyone.*

## Abstract

Anemia can be screened without a blood test by looking at how pale the inside of the lower eyelid (the conjunctiva) is, or by asking a few routine questions. Our goal is a tool that tells health workers who to test first, and an honest test of whether it works outside the place it was built. **Part I** re-implements the two published eyelid-photo results our proposal starts from: a ResNet50 on CP-AnemiC (Ghanaian children, 84.79% accuracy) and a Vision Transformer on Eyes-Defy-Anemia (Italian and Indian adults, 98.47%). We reproduce both protocols (85.1%, and 95.6% over 5 splits), but both let the same photo appear in training and test; with a clean split accuracy falls to 77.5% and 88.5%, and on Eyes-Defy 88.5% equals predicting "anemic" for every Indian photo. **Part II** tests transfer. Eyelid models trained on one dataset collapse on the other (AUROC 0.32-0.62), while the untrained rule "less red = anemic" holds up best (0.84 on Eyes-Defy, 0.67 within India). A survey model trained on Zimbabwe DHS data carries a weak but real signal (AUROC 0.58) and keeps it, with close calibration, in Malawi and Zambia (0.57). A clearly labelled simulation suggests that if an eyelid score worked on these women as it does on Eyes-Defy, it would add far more than the survey. **Part III** follows the mentors' eyelid advice. On Ghana children, 29 color statistics reach AUROC 0.85 with gradient boosting and 0.92 with TabPFN, a model pretrained for small tables, and both still improve with more photos, while a fine-tuned ViT scores 0.72; inside India nothing beats the untrained rule. Italy's anemic patients were almost all photographed in one early batch, so Italy's high scores are mostly a batch effect. On the three Ghana sets every model's score, TabPFN's included, jumps exactly at the Hb cutoff instead of following Hb, while India, Italy and Moscow do not: part of what the Ghana models read is how the anemic and healthy photos were handled, so their numbers are not clean anemia numbers. Debiasing closes the gaps between countries without improving accuracy inside any country, and to catch 90% of anemic children the best model still sends half of the children for a blood test. The headline numbers in this field overstate what a model does on new people; leakage, site confounding and camera differences matter more than model choice.

## 1. Introduction

About a quarter of the world's population is anemic, and confirming it needs a blood test that many clinics cannot run. Two cheaper signals exist: the conjunctiva turns pale when hemoglobin (Hb) is low, and routine intake details (age, pregnancy, wealth) shift a woman's risk. Our proposal asks whether models built on either signal **generalize**: to a new dataset, a new country, a new survey round.

Our starting point is three published results:

| | Paper | Dataset | Reported result |
|---|---|---|---|
| **A** | Appiahene et al., 2023 [1] | CP-AnemiC: 710 eyelid images of children in Ghana | joint ResNet50, 84.79% accuracy, Hb error 1.54 g/dL |
| **B** | Ramos-Soto et al., 2025 [2] | Eyes-Defy-Anemia: 218 eye photos of adults in Italy and India [3] | ViT-B/16, **98.47% accuracy** |
| **C** | Chemhaka et al., 2025 [4] | DHS survey, women in Zimbabwe | machine-learning model on socioeconomic and demographic factors |

We ask, in order:

1. **Do the published eyelid numbers reproduce, and how much of each is real?** (Part I)
2. **Does an eyelid model trained on one dataset work on the other?** (Part II, Section 5.1)
3. **How well do survey answers predict anemia, and does a Zimbabwe model work unchanged in Malawi and Zambia?** (Sections 5.2-5.3)
4. **What could combining both signals add?** (Section 5.4, simulation)
5. **After the mentor meeting: how far can each eyelid dataset be pushed, why do the populations differ, does debiasing help, and what would a model save a clinic?** (Part III, Section 6)

### How the pipeline fits together

```
 data/raw/ (never committed)
     │
     ▼
 1. AUDIT      eyelid/audit*.py, survey/audit.py     duplicates, labels, variable codes, missing data
     │         -> data/processed/ (one row per photo or per woman)
     ▼
 2. SPLIT      common/splits.py                      by photo / by cluster; never the same photo or cluster on both sides
     │
     ▼
 3. TRAIN      eyelid/replicate_*.py, train_color.py, train_probe.py, cross_dataset.py
     │         survey/train_baselines.py, transfer.py, fusion_sim.py
     │         every model next to a dummy and a simple rule
     ▼
 4. EVALUATE   common/metrics.py                     AUROC, PR-AUC, sensitivity, recall at a testing budget,
     │                                               calibration, 2000-resample bootstrap CIs
     │         -> results/*.json (metrics + config + git commit)
     ▼
 5. REPORT     summary.py, figures.py                -> reports/*.md, reports/figures/*.png
```

## 2. Data

| | CP-AnemiC [1] | Eyes-Defy-Anemia [3] | DHS Individual Recode [5] |
|---|---|---|---|
| People | children 6-60 months, 4 hospitals in Ghana | adults: Bari, Italy and Chennai, India | women 15-49: Zimbabwe 2015, Malawi 2024, Zambia 2024 |
| Size | 710 rows, only 477 distinct photos | 218 eye photos + hand-drawn masks | 9,265 / 10,000 / 6,829 women with an Hb test |
| Anemia label | Hb < 11.0 g/dL (WHO, children) | replication: the ViT paper's cutoffs; Part II: WHO by sex (women < 12, men < 13 g/dL) | DHS `v457`: WHO for women (< 12, < 11 if pregnant), Hb adjusted for altitude and smoking |
| Anemic | 424 / 710 rows | paper's cutoffs 91 / 217; WHO 91 / 217 (India 72%, Italy 19%) | 27.3% / 26.1% / 31.1% |

**Anemia cutoffs differ between datasets by design** (children vs adults, and the ViT paper's own choice); every table says which one it uses, and the settings live in `configs/*.yaml`.

We audited every dataset before training (`src/eyelid/audit.py`, `src/eyelid/audit_eyes_defy.py`, `src/survey/audit.py`). The findings that shape everything else:

- **CP-AnemiC repeats photos.** The 710 rows hold only **477 distinct photos**: 212 rows are byte-identical copies under a different ID, and 29 more are the same photo re-saved or slightly re-cropped. The copies usually carry a *different* Hb, hospital, age and sex. Only 388 photos have no copy at all.
- **In Eyes-Defy, country almost decides the label.** Under the ViT paper's cutoffs 83% of Indian photos are anemic and 10% of Italian ones. The paper's counts (126/91) only come out with Italy Hb <= 10.5, although it writes "< 10.5". Eyes-Defy has no duplicate photos, but 187 of its mask files carry a corrupt color-profile block that common image libraries reject (we read them with OpenCV).
- **DHS.** Every variable the analysis uses exists in all three surveys with the same codes, but Zimbabwe's survey is 9 years older than the other two. Half the 2024 households were never selected for the Hb test; Malawi's wealth index is missing for 408 tested women, all in the Central region; two contraception codes appear only in 2024. The DHS wealth index is built separately for each country and survey, so "richest" does not mean the same wealth across the three.

## 3. Methods

**Replications (Part I).** *A* (`src/eyelid/replicate_cnn.py`): ResNet50 with an anemia head and an Hb head, the paper's loss, optimizer, learning rate, batch size, augmentation and 5-fold CV; ImageNet weights and 30 epochs instead of 150 from scratch (the scores matched). *B* (`src/eyelid/replicate_vit.py`): ViT-B/16 (ImageNet-21k), NAdam, learning rate 1e-5, weight decay 1e-4, batch size 8, 30 epochs, 224x224; each photo flipped twice, then the 651 images split 80/20 at random, 5 seeds. Each is rerun with **one change**: no photo (or copy, or flipped twin) on both sides. A best-epoch check records test accuracy after every epoch, since the ViT paper's only held-out data is its test set.

**Cross-dataset (Part II, `src/eyelid/cross_dataset.py`).** The same input on both sides: the hand-segmented palpebral conjunctiva. Color statistics (mean, median, spread of RGB, HSV and Lab channels) with logistic regression or a random forest, and a linear probe on frozen DINOv2 features, fit on all of one dataset and applied unchanged to the other.

**Survey model (`src/survey/`).** Inputs: age, pregnancy, wealth quintile (ordered), education (ordered), contraceptive method and urban/rural (one-hot). Logistic regression and gradient boosting, with all preprocessing inside the training folds. Zimbabwe is evaluated with cross-validation **by cluster** (whole villages or neighborhoods held out), 5 folds x 5 seeds, with and without survey weights. For transfer, models are fit on all of Zimbabwe and scored unchanged on Malawi and Zambia; then Platt scaling on 200 random local women (20 repeats) tests whether a little local data fixes calibration.

**Fusion simulation (`src/fusion_sim.py`).** No dataset has a photo and survey answers for the same woman, so nothing is trained jointly. Each Malawi and Zambia woman keeps her real survey score and gets an eyelid redness score drawn from Eyes-Defy photos with her anemia status; the two are added on the log-odds scale, assuming they are independent given anemia. Two scenarios: scores from Indian photos (weak signal) and from Italian photos (strong).

**Baselines and metrics.** Every model sits next to a dummy (most common class) and a simple rule: "less red = anemic", "Indian photo = anemic", "test pregnant women first", or random testing. The main metric is **AUROC**; we also report PR-AUC, sensitivity at 90% specificity, and for the survey model **recall when only the top 30% by risk get tested**, Brier score and calibration. Every number has a 95% bootstrap CI (2000 resamples of whole photos or whole clusters).

## 4. Results, Part I: the published eyelid results

### 4.1 Both protocols reproduce; much of each score does not survive a clean split

![Published vs replicated accuracy](../reports/figures/replication.png)

*Figure 1. Test accuracy as published, as replicated with the paper's split, and with no photo in both training and test. Eyes-Defy values are the mean of 5 random splits.*

| | Published | Ours, paper's split | Ours, no photo in both | Simple rule |
|---|---|---|---|---|
| **A. CP-AnemiC, joint ResNet50** | 84.79% | **85.1%** | 77.5% | - |
| AUROC | 0.835* | 0.921 [0.896, 0.944] | 0.852 [0.809, 0.889] | 0.650 (less red = anemic)** |
| Hb error (MAE, g/dL) | 1.54 | 1.46 | 1.61 | |
| **B. Eyes-Defy, ViT-B/16** | 98.47% | **95.6%** (93.9-97.0%) | 88.5% (85.6-90.2%) | 88.6% (India = anemic) |
| AUROC | not reported | 0.991 | 0.932 | 0.885 |

\* CP-AnemiC's reported AUC tracks its accuracy for all five of its models, which is what AUC computed from yes/no predictions gives, so it is not comparable with ours. \*\* On the 388 photos with no copy, Section 4.4.

- **Replication A matches**: 85.1% vs 84.79%, Hb error 1.46 vs 1.54.
- **Replication B lands 1.5-4.5 points under 98.47%.** Choosing the best epoch on the test set adds about 1 point (96.5% mean, best run 96.9%; Figure 2), and no run reaches 98.47%. With 131 test images, 98.47% means 2 errors and our best run makes 4, so a favourable split or an unreported detail is the likeliest explanation. We call this replication *close, not exact*.
- **Removing photo overlap costs 7-8 points** in both, with every other setting unchanged.

### 4.2 The Eyes-Defy model mostly detects country

![ViT test accuracy by epoch](../reports/figures/vit_epochs.png)

*Figure 2. ViT test accuracy after each training epoch, 5 seeds per split (thin) and their mean (thick). Dashed: the published 98.47%. With no photo in both sets (green), accuracy sits near 88%, the country rule's level, from the first epoch. Only the paper's split (orange) keeps climbing, as the model learns the photos it will be tested on.*

| Country (no photo in both, 5 seeds pooled) | ViT AUROC [95% CI] | Anemic test photos |
|---|---|---|
| India | **0.53 [0.29, 0.80]**, chance | 53 of 64 |
| Italy | 0.93 [0.86, 0.98] | 7 of 86 |

Among Indian patients, where nearly all of the anemia is, the model cannot tell anemic from non-anemic. The Italian result rests on 7 anemic test photos with fairly severe anemia, so it is a hint, not a finding. Part III adds a second reason for caution: Italy's anemic patients were almost all photographed in one early batch.

### 4.3 Duplicate photos inflate CP-AnemiC scores

| Model (all 710 rows) | AUROC, copies may leak | AUROC, no photo in both |
|---|---|---|
| Color random forest | 0.937 [0.915, 0.954] | 0.885 [0.847, 0.916] |
| DINOv2 probe | 0.857 [0.820, 0.888] | 0.769 [0.715, 0.815] |
| Joint ResNet50 (Replication A) | 0.921 [0.896, 0.944] | 0.852 [0.809, 0.889] |
| **Control: random forest that never sees color** | **0.827 [0.780, 0.864]** | 0.681 [0.620, 0.738] |

The control only sees image size, sharpness and similar properties, so it cannot see pallor; it scores 0.83 by recognizing photos it trained on. It stays above chance even after grouping (0.68), so some re-cropped copies escape our detector, which is why our own baselines use only the 388 photos with no detected copy.

### 4.4 Our own baselines on CP-AnemiC (388 photos with no copy)

| Model | AUROC, 5x5 cross-validation | AUROC, leave one hospital out |
|---|---|---|
| Dummy | 0.493 [0.435, 0.549] | 0.381 [0.326, 0.436] |
| Rule: less red = anemic | 0.650 [0.597, 0.705] | 0.650 [0.597, 0.705] |
| Control: no color | 0.537 [0.474, 0.595] | 0.517 [0.456, 0.575] |
| Color logistic regression | 0.680 [0.627, 0.730] | 0.672 [0.619, 0.723] |
| **Color random forest** | **0.796 [0.752, 0.839]** | **0.786 [0.740, 0.830]** |
| DINOv2 probe | 0.672 [0.616, 0.723] | 0.652 [0.595, 0.708] |

On clean data the control drops to chance, simple color statistics (0.80) beat a large pretrained image model (0.67), and the color model holds up on hospitals it never saw (0.79). Normalizing each image's color balance (gray-world) lowers every model by 0.06-0.08, because it removes the redness signal itself.

## 5. Results, Part II: does anything carry over?

### 5.1 Eyelid models across datasets

Input is the palpebral conjunctiva on both sides. CP-AnemiC: 388 photos with no copy, Hb < 11.0. Eyes-Defy: 217 photos, WHO cutoffs by sex. AUROC [95% CI]:

| Model | CP-AnemiC, within (CV) | CP-AnemiC -> Eyes-Defy | -> India only | -> Italy only | Eyes-Defy -> CP-AnemiC |
|---|---|---|---|---|---|
| Color logistic regression | 0.680 [0.627, 0.730] | **0.315** [0.245, 0.389] | 0.491 [0.359, 0.625] | 0.441 [0.313, 0.567] | 0.506 [0.451, 0.562] |
| Color random forest | 0.796 [0.752, 0.839] | 0.587 [0.511, 0.662] | 0.706 [0.573, 0.826] | 0.790 [0.692, 0.876] | 0.580 [0.521, 0.635] |
| DINOv2 probe | 0.672 [0.616, 0.723] | 0.624 [0.546, 0.697] | 0.568 [0.443, 0.692] | 0.715 [0.598, 0.827] | 0.561 [0.502, 0.618] |
| **Rule: less red = anemic (no training)** | 0.650 [0.597, 0.705] | **0.835** [0.779, 0.884] | 0.671 [0.552, 0.787] | 0.924 [0.856, 0.977] | **0.650** [0.597, 0.705] |
| Rule: Indian photo = anemic | | 0.766 [0.709, 0.823] | | | |

Every learned model loses most of its signal on the other dataset, and the color logistic regression ranks Eyes-Defy patients *worse than chance*: the color patterns it learned are tied to CP-AnemiC's camera and lighting, and they reverse under Eyes-Defy's. The untrained redness rule keeps working in both directions and even beats the country rule on Eyes-Defy. Redness carries over; the learned details of it do not.

*Corrected after the mentor meeting (Part III, 2026-10-20).* 31 Italian mask files (folders 1-31) put the conjunctiva on a white background instead of a transparent one, so those photos were measured on a mostly white frame. With that fixed, the numbers above changed little (redness rule 0.808 -> 0.835). The bigger problem is that Italy's anemic photos sit almost all in that same early batch (21/31 anemic vs 2/91 later), which was photographed differently. The batch alone predicts Italian anemia at AUROC 0.91, and inside the early batch the redness rule scores 0.75 [0.52, 0.94]. So the "-> Italy only" column mostly measures the batch, not pallor.

### 5.2 Survey answers in Zimbabwe

9,265 women, cross-validated by cluster; bootstrap over clusters.

| Model | AUROC | PR-AUC | Recall, top 30% tested | Brier |
|---|---|---|---|---|
| Random testing | 0.493 [0.480, 0.507] | 0.270 [0.256, 0.285] | 0.294 [0.279, 0.309] | - |
| Pregnant women first, then random | 0.504 [0.490, 0.517] | 0.280 [0.266, 0.296] | 0.303 [0.289, 0.319] | - |
| Dummy | 0.490 [0.474, 0.507] | 0.273 [0.259, 0.289] | 0.292 [0.275, 0.314] | 0.199 [0.193, 0.204] |
| **Logistic regression** | **0.580 [0.566, 0.593]** | 0.323 [0.307, 0.341] | **0.379 [0.363, 0.394]** | 0.196 [0.190, 0.201] |
| Gradient boosting | 0.570 [0.556, 0.583] | 0.320 [0.303, 0.338] | 0.358 [0.341, 0.375] | 0.197 [0.192, 0.203] |

![Recall vs testing budget](../reports/figures/six_question_budget.png)

*Figure 3. Share of anemic women found as more women are tested, highest predicted risk first (Zimbabwe, out-of-fold).*

The survey answers carry a **weak but real** signal: testing the 30% of women the model ranks highest finds 38% of anemic women instead of 29%. Pregnant women are more often anemic (32% vs 27%) but are only 6% of women, so testing them first barely helps. Survey weights change nothing; the simpler logistic regression beats gradient boosting, which also turns out overconfident. Sensitivity at 90% specificity and the weighted runs are in [reports/six_question_baseline.md](../reports/six_question_baseline.md).

### 5.3 The same survey model in Malawi and Zambia

Fit on all of Zimbabwe 2015 and applied **unchanged** to the 2024 surveys. Logistic regression:

| Country | Anemic | AUROC | Recall, top 30% tested | Brier | Calibration slope (ideal 1) | Calibration intercept (ideal 0) |
|---|---|---|---|---|---|---|
| Zimbabwe (cross-validated) | 27.3% | 0.580 [0.566, 0.593] | 0.379 [0.363, 0.394] | 0.196 | 0.93 [0.77, 1.10] | -0.07 [-0.23, 0.10] |
| Malawi | 26.1% | 0.568 [0.555, 0.581] | 0.351 [0.335, 0.367] | 0.192 | 0.90 [0.74, 1.07] | -0.24 [-0.40, -0.08] |
| Zambia | 31.1% | 0.565 [0.549, 0.580] | 0.349 [0.331, 0.365] | 0.212 | 1.00 [0.78, 1.22] | 0.09 [-0.11, 0.29] |

![Transfer calibration](../reports/figures/zimbabwe_transfer_calibration.png)

*Figure 4. Predicted vs observed anemia, model trained on Zimbabwe. Left: logistic regression stays near the diagonal in all three countries. Right: gradient boosting is overconfident.*

The model keeps most of its small signal across countries and 9 years, and stays reasonably calibrated; it overestimates Malawi's anemia by about 3 points (29.0% predicted vs 26.1%). Recalibrating on 200 local women fixes that average (26.2%), but with a signal this weak its fitted slope is noisy, so the Brier score does not improve. A model that barely separates women has little to lose in transfer.

### 5.4 Combining both signals (simulation)

**This is a simulation, not a trained model.**

| Malawi | AUROC | Recall, top 30% tested |
|---|---|---|
| Survey only | 0.568 [0.555, 0.581] | 0.351 [0.335, 0.367] |
| Eyelid only, weak (Indian photos) | 0.674 [0.662, 0.687] | 0.512 [0.483, 0.524] |
| Survey + eyelid, weak | 0.687 [0.676, 0.700] | 0.487 [0.471, 0.504] |
| Eyelid only, strong (Italian photos) | 0.927 [0.921, 0.932] | 0.818 [0.803, 0.833] |
| Survey + eyelid, strong | 0.929 [0.924, 0.935] | 0.821 [0.807, 0.836] |

![Fusion simulation](../reports/figures/fusion_simulation.png)

*Figure 5. Simulated share of anemic women found by testing budget. Zambia (right) looks the same; full table in [reports/fusion_simulation.md](../reports/fusion_simulation.md).*

The "strong" scenario borrows Italy's redness scores, which Part III shows are mostly a photo-batch effect, so treat it as an upper bound on what an eyelid score could add. If an eyelid score worked on these women as well as the redness rule does on Eyes-Defy, it would carry most of the signal; the survey adds about 0.01-0.02 AUROC on top of a weak eyelid score and nothing on top of a strong one. Whether an eyelid score works on African women photographed in the field is exactly what Section 5.1 leaves open, so this is a reason to collect paired data, not evidence that fusion works.

## 6. Results, Part III: following up the mentors' eyelid advice

After the mentor meeting we followed up the advice for the eyelid side. Survey advice is left to the survey work. The
suggestions and a log of every step are in [`docs/eyelid_followup.md`](../docs/eyelid_followup.md), and the answers we
are bringing back to the mentors are in [`reports/mentor_followup_eyelid.md`](../reports/mentor_followup_eyelid.md).

**Setup.**
- Anemia cutoffs as in Part II:
  - CP-AnemiC: Hb < 11.0, using the 388 photos that have no copy.
  - Eyes-Defy: WHO by sex, women < 12.0 and men < 13.0.
- Scores: 5-fold CV repeated 5 times, split by photo.
- Every population gets a **no-color control**: a random forest on image size and cut-out shape only. If it scores
  well above 0.5, the photos carry a shortcut.

### 6.1 How far can each population be fit on its own?

| Population | Redness rule | Best color model | DINOv2 probe | Fine-tuned ViT-B/16 | VisionFM probe (eye-pretrained) | TabPFN on color numbers | No-color control |
|---|---|---|---|---|---|---|---|
| CP-AnemiC (Ghana children, 388) | 0.650 [0.597, 0.705] | **gradient boosting 0.846 [0.807, 0.882]** | 0.672 [0.616, 0.723] | 0.715 [0.661, 0.765] | 0.765 [0.716, 0.815] | **0.919 [0.893, 0.945]** | 0.537 [0.474, 0.595] |
| India (95) | **0.671 [0.552, 0.787]** | random forest 0.673 [0.542, 0.791] | 0.658 [0.543, 0.778] | 0.654 [0.522, 0.783] | 0.585 [0.452, 0.722] | 0.648 [0.514, 0.766] | 0.548 [0.410, 0.677] |
| Italy (122) | 0.924 [0.856, 0.977] | logistic regression 0.920 [0.822, 0.983] | 0.879 [0.765, 0.963] | 0.919 [0.830, 0.980] | 0.927 [0.838, 0.986] | 0.909 [0.811, 0.975] | **0.751 [0.646, 0.837]** |

- **The models are big enough.** Gradient boosting and the ViT fit every training set perfectly (training AUROC 1.00).
- **Pretraining on eye photos helps, but not enough.** VisionFM's external-eye encoder (frozen, same probe as DINOv2)
  scores 0.765 in Ghana children, above DINOv2 (0.672) and the fine-tuned ViT (0.715) but below gradient boosting on
  color numbers (0.846). In India it scores 0.585. Fine-tuning all of VisionFM on Ghana photos (same settings as
  our ViT, 1 seed) reaches 0.785 [0.739, 0.829].
- **TabPFN, the tabular model named at the mentor meeting, is the best eyelid model so far.** TabPFN v2 is pretrained
  on millions of synthetic small tables and classifies a new one with no tuning. On the same 29 color numbers it
  reaches 0.919 in Ghana children (gradient boosting 0.846), and still rises with more photos (0.72 with 78, 0.92 with
  310). It doesn't help in India (0.648) or Italy (0.909). **It passes the shortcut checks:** trained on 9 hospitals and
  scored on the 10th it still reaches 0.913 [0.885, 0.940] (gradient boosting 0.819), and on image size and shape
  alone, no color, it scores 0.565 [0.507, 0.622]; the hospital alone predicts anemia at 0.549. Report:
  [`reports/tabpfn_checks.md`](../reports/tabpfn_checks.md). **But it doesn't carry over to a new dataset:** trained on
  Ghana and applied unchanged to the Eyes-Defy adults it scores 0.602 [0.528, 0.676] (untrained rule 0.835), and
  0.595 [0.538, 0.649] in the reverse direction (rule 0.650). Report:
  [`reports/tabpfn_transfer.md`](../reports/tabpfn_transfer.md).
- **One model for Ghana, India and Italy together is as good as one per country, and can be made fair.** Trained on
  all 605 photos (cutoffs mixed by design: Ghana children Hb < 11.0 g/dL, adults WHO by sex) and scored inside each
  country, TabPFN reaches Ghana 0.903 [0.874, 0.931], India 0.644 and Italy 0.906 (its per-country models: 0.919,
  0.660, 0.917). Standardizing each country's color numbers on its own mean and SD halves how far apart the
  countries' healthy people are scored (rank spread 0.52 -> 0.27) at no cost inside a country. It still doesn't beat
  the untrained rule in India (0.671) or Italy (0.924), and trained on two countries it is no better than the rule
  on the third. Report: [`reports/stage14_three_countries.md`](../reports/stage14_three_countries.md).
- **A few labelled photos from a new country don't fix it.** Same 605 photos and mixed cutoffs (Ghana children Hb
  < 11.0 g/dL, adults WHO by sex). Given 10, 20 or 40 labelled photos from the new country, with or without the other
  two countries' photos, no model beats the untrained rule anywhere (best at 40: Ghana 0.680 [0.629, 0.731] vs rule
  0.650, India 0.682 vs 0.671, Italy 0.929 vs 0.924). Ghana needs about 80 photos to pass the rule (TabPFN 0.72 at 78
  in the Stage 9 learning curve) and 0.92 takes all 310; India (76) and Italy (98) never pass it. The other two
  countries only keep a small-k model near the rule's level. Report:
  [`reports/stage15_few_local.md`](../reports/stage15_few_local.md).
- **Ghana children carry a real color signal.** Gradient boosting climbs from 0.72 to 0.85 as its training photos go
  from 78 to 310, so more photos would likely help. The ViT does worse than 29 color numbers.
- **India is at the level of the untrained rule.** The deeper fold of the eyelid (the forniceal mask) does better than
  the palpebral one we used: rule 0.755 vs 0.671 (paired change +0.084 [+0.001, +0.175]), logistic regression 0.739
  vs 0.612 (+0.127 [+0.029, +0.228]); random forest doesn't change. With 95 photos and many comparisons this is a
  lead to confirm on new data, not a result.
- **Italy's score is mostly a shortcut**, since the no-color control alone reaches 0.75 (Section 6.2).
- Keeping CP-AnemiC's duplicate copies in training changes nothing (random forest 0.824 -> 0.831), as long as no copy
  of a test photo is in training.

Report: [`reports/stage9_ceiling.md`](../reports/stage9_ceiling.md).

### 6.2 Why the populations differ, and a batch effect in Italy

- **The dataset is obvious from the pixels.** The same color numbers tell India from Italy at AUROC 0.998, and Ghana
  children from Eyes-Defy adults at 0.989. Anemia inside a population is only 0.61-0.68.
- **Population gaps are bigger than anemia gaps.** Redness (a*), anemic minus non-anemic, is -3.5 in Ghana and -2.8 in
  India, while non-anemic Ghana children are 12.0 lower than non-anemic Italians.
- **Italy is two photo batches.**
  - Folders 1-31 are 21/31 anemic, while folders 32-123 are 2/91.
  - Healthy people in the early batch already look paler (a* 32.9 vs 40.1).
  - The batch alone predicts Italian anemia at 0.91, and inside the early batch the redness rule is 0.752 [0.517,
    0.937].
  - The same 31 early masks put the conjunctiva on a white background instead of a transparent one. We fixed that in
    `src/eyelid/roi.py` and reran Part II (Section 5.1).

Report: [`reports/stage10_populations.md`](../reports/stage10_populations.md).

### 6.3 Debiasing the country shortcut

On pooled Eyes-Defy we tried:
- gray-world;
- brightness scaling;
- per-country standardization;
- brightness and contrast jitter;
- reweighing (Kamiran and Calders);
- a logistic regression penalized for score gaps between countries;
- one model per country.

The fairness metrics were fixed beforehand: AUROC inside each country and in the Italy early batch, the rank gap
between countries at the same anemia status, and the TPR and FPR gaps at 90% sensitivity.

| Method | Pooled | Inside India | Italy early batch | Rank gap, non-anemic | FPR gap |
|---|---|---|---|---|---|
| Random forest | 0.890 [0.845, 0.932] | 0.687 [0.565, 0.799] | 0.752 [0.556, 0.923] | 0.39 | 0.75 |
| Random forest, brightness scaled | 0.897 [0.854, 0.938] | 0.739 [0.631, 0.838] | 0.771 [0.561, 0.948] | 0.37 | 0.74 |
| Fairness penalty, lambda=100 | 0.756 [0.683, 0.821] | 0.675 [0.557, 0.788] | 0.667 [0.429, 0.891] | 0.10 | 0.11 |
| One model per country | 0.883 [0.836, 0.928] | 0.676 [0.552, 0.787] | 0.710 [0.486, 0.913] | 0.41 | 0.91 |

The penalty and per-country standardization close the gaps, but no method improves AUROC inside a country beyond its
CI. Across datasets, the untrained rule still beats every debiased model (Eyes-Defy -> CP-AnemiC: rule 0.650, best
debiased model 0.606). Report: [`reports/stage11_debias.md`](../reports/stage11_debias.md).

### 6.4 What it would mean in a clinic

The mentors pointed out that AUROC alone doesn't say what a clinic gains. We ranked people by score and asked what
share of everyone has to get a blood test to catch 90% (or 100%) of the anemic ones. Testing at random needs 90% to
catch 90%.

| Population (anemic) | Model | Tested to catch 90% | Anemic among those tested | Tested to catch 100% |
|---|---|---|---|---|
| CP-AnemiC (42.5%) | redness rule | 0.807 [0.760, 0.897] | 0.476 [0.406, 0.534] | 1.000 [0.985, 1.000] |
| | gradient boosting | **0.644 [0.552, 0.711]** | 0.596 [0.525, 0.704] | 0.979 [0.851, 0.990] |
| | VisionFM probe | 0.742 [0.662, 0.843] | 0.517 [0.436, 0.589] | 0.982 [0.923, 0.992] |
| | VisionFM fine-tuned | 0.729 [0.639, 0.796] | 0.530 [0.464, 0.615] | 0.982 [0.956, 0.992] |
| | **TabPFN** | **0.500 [0.443, 0.570]** | **0.768 [0.673, 0.847]** | 0.827 [0.649, 0.861] |
| India (71.6%) | random forest | 0.832 [0.758, 0.916] | 0.797 [0.678, 0.877] | 1.000 [0.947, 1.000] |
| Italy early batch (67.7%, n = 31) | redness rule | 0.871 [0.677, 0.968] | 0.778 [0.615, 0.929] | 0.871 [0.742, 0.968] |

- In Ghana children gradient boosting saves about a quarter of blood tests at 90% sensitivity, and TabPFN about 40%.
- To catch every anemic person, most models test 96-100% of people; TabPFN tests 83%.
- So an eyelid photo can rank who to test first, but it can't rule anyone out.
- Which sensitivity a clinic needs is a question for clinicians.

Report: [`reports/clinical_eyelid.md`](../reports/clinical_eyelid.md).

### 6.5 Pretrained eyelid models and more data

- **Pretrained eyelid models.** No public model is pretrained on conjunctiva photos without having seen ours. The one
  Hugging Face anemia model was trained on CP-AnemiC and Eyes-Defy themselves. The closest real candidate, VisionFM's
  external-eye encoder, has not seen our data; we ran it in Section 6.1 (0.765 in Ghana children, below color
  numbers).
- **More data.** The best candidates are:
  - an open Russian fingernail set (250 adults);
  - a large Indian conjunctiva, palm and nail set (1,485 people), which needs a paid IEEE DataPort subscription, so
    we skipped it;
  - Ghana palm and nail sets (Mendeley, CC BY 4.0) from the CP-AnemiC group.

  We used the Russian fingernail set (Section 6.6) and the Ghana palm and nail sets (Section 6.7). The table and the download log are in
  [`docs/eyelid_followup.md`](../docs/eyelid_followup.md) (Steps 7-9).

### 6.6 Fingernails under fixed lighting

Our eyelid photos mix cameras, lighting and batches, and models keep learning those instead of pallor. So we tested a
set photographed in one fixed LED box: Yakimov et al. 2024, *Scientific Data* (figshare
10.6084/m9.figshare.c.6760179), 250 adults in Moscow, one photo each with three nail boxes.

- **Cutoff: Hb < 12.0 g/dL (120 g/L) for everyone** (69 of 250 anemic). The file has no sex column, so we use one adult
  cutoff, the WHO cutoff for women; anemic men between 12.0 and 13.0 count as not anemic.
- Same 29 color numbers from the nail boxes, the same models, a no-color control on nail box sizes, and a model that
  sees only the photo session (20 sessions), to catch a batch shortcut like Italy's.

| Model | 5x5 CV by patient | Leave one session out | Share tested to catch 90% |
|---|---|---|---|
| Rule: less red = anemic | 0.703 [0.632, 0.770] | 0.703 [0.632, 0.770] | 0.732 [0.572, 0.876] |
| **Logistic regression** | **0.818 [0.755, 0.872]** | **0.815 [0.752, 0.871]** | 0.608 [0.484, 0.760] |
| Random forest | 0.809 [0.746, 0.865] | 0.802 [0.740, 0.858] | 0.576 [0.484, 0.684] |
| Gradient boosting | 0.791 [0.730, 0.848] | 0.795 [0.736, 0.848] | 0.612 [0.476, 0.736] |
| No-color control | 0.492 [0.406, 0.574] | 0.491 [0.413, 0.572] | 0.948 [0.908, 0.976] |
| Session only | 0.438 [0.350, 0.528] | - | 0.968 [0.920, 0.992] |

- **A clean color signal:** no shortcut shows up, and the scores hold on photo sessions the model never saw.
- **Simple is enough, and the learning curve is flat** (0.811 with 50 training photos, 0.818 with 200), so with fixed
  lighting these color numbers reach their limit fast.
- The untrained rule does better than on eyelids (0.70 vs 0.65-0.67), consistent with controlled lighting helping
  the raw color.

**Correcting the colors (Stage 12b).** Each photo has a white board behind the hand, and the data marks a patch of
skin just behind each nail. Changes below are paired (both inputs scored on the same resampled people).

- **White board as a color reference:** dividing each photo by its own white board raises the untrained rule from
  0.703 to 0.727 (change +0.025 [0.002, 0.049]) and the models by 0.00-0.03, within noise (random forest 0.825; 0.834
  on held-out sessions). The light box already keeps the lighting steady, so there is little to correct.
- **Nail minus skin hurts** (-0.11 to -0.31): the skin pales too (skin alone scores 0.73-0.76), so subtracting it
  removes the signal along with the lighting. A color reference helps only if it doesn't share the signal.

Report: [`reports/stage12_nails.md`](../reports/stage12_nails.md).

### 6.7 Palm and fingernail photos of Ghanaian children

The CP-AnemiC group also published palm and fingernail photos of Ghanaian children (Asare et al. 2022, Mendeley, CC BY
4.0). Each photo is stored 6 or 12 times (exact copies and rotations), so the 4,260 files per set are **514 palm and 526
nail photos** once merged (one palm photo filed under both labels is dropped). The only label is Anemic / Non-anemic in
the file name: no Hb, age, sex or hospital, and nothing in this set links a photo to an eyelid photo (Section 6.9 found a
probable link through a third set). **Anemia here is the dataset's own label; its cutoff isn't stated** (the group's eyelid set uses
Hb < 11.0 g/dL). Same 29 color numbers and models, 5x5 CV by photo, plus a model that sees only the file-naming style
(`AnemicP-`, `Anemic-Pa-`, ...) in case styles mark batches.

| Model | Palm (514, 57.8% anemic) | Fingernails (526, 58.4%) | Eyelid (CP-AnemiC, 388, 42.5%) |
|---|---|---|---|
| Redness rule | 0.620 [0.569, 0.666] | 0.497 [0.448, 0.546] | 0.650 [0.597, 0.705] |
| Gradient boosting | 0.855 [0.820, 0.887] | 0.682 [0.635, 0.727] | 0.846 [0.807, 0.882] |
| **TabPFN** | **0.912 [0.886, 0.935]** | **0.798 [0.757, 0.836]** | **0.919 [0.893, 0.945]** |
| No-color control | 0.454 [0.405, 0.503] | 0.566 [0.517, 0.618] | 0.537 [0.474, 0.595] |
| Naming style only | 0.497 [0.448, 0.547] | 0.431 [0.382, 0.480] | - |

- **The palm carries as much signal as the eyelid**, with no sign of a shortcut: the no-color control and the naming
  style are at chance, and inside the main naming style TabPFN still scores 0.900. Gradient boosting is still rising
  with more photos (0.73 with 103 training photos, 0.86 with 411).
- **Fingernail cut-outs are weaker** and the untrained rule is at chance; cut-out size alone reaches 0.57.
- **TabPFN is the best model on all three Ghana sets.** To catch 90% of anemic children it tests 62.5% (palm) and
  74.9% (nails), vs 50.0% for the eyelid.

Report: [`reports/stage13_ghana_sites.md`](../reports/stage13_ghana_sites.md).

### 6.8 Age and sex, photo quality, TabPFN for Hb, and automatic cropping (per location)

After the 2026-11-03 meeting the mentors asked us to focus on per-location models, not transfer. They also asked
where the metadata goes in. Until now it went nowhere: every model saw only the eyelid. All four stages below stay
inside one dataset and one cutoff: **Ghana children Hb < 11.0 g/dL**; **India and Italy adults WHO by sex (women < 12.0, men
< 13.0 g/dL)**; Ghana palms and nails use the dataset's own label (no Hb). Splits are 5x5 CV by photo, plus leave one
hospital out in Ghana for Stage 20. The hospital is never an input.

**Age and sex (Stage 20).** Inputs: photo only, age + sex only, or both. Models: the color models, TabPFN and the
DINOv2 probe. For the Hb number we reuse Stage 16's regressors.

| | Ghana | India | Italy |
|---|---|---|---|
| Best yes/no AUROC, photo | 0.919 (TabPFN) | 0.673 | 0.920 |
| Best yes/no AUROC, photo + age + sex | 0.918 | 0.666 | 0.914 |
| Age + sex alone | 0.591 | 0.603 | 0.813 |
| Hb error (MAE, g/dL), photo -> photo + age + sex, ridge | 1.60 -> 1.58 | **1.45 -> 1.29** | **1.14 -> 1.06** |

- **The yes/no answer doesn't improve anywhere.** For the same model, no paired change has its CI above 0, apart
  from the weak DINOv2 probe with a hospital held out (0.652 -> 0.674).
- **The Hb number improves in the adults.** India ridge changes by -0.157 [-0.310, -0.005] g/dL and Italy ridge by
  -0.082 [-0.154, -0.008]. The cutoff plays no part here, so this gain is biology: men's Hb runs higher.
- **In India the photo adds nothing to the Hb number:** age + sex alone (1.28) do as well as photo + age + sex (1.29).
- **Italy's 0.81 from age + sex alone is mostly who was anemic.** Anemic patients are older (median 65 vs 46) and
  more often women (32% vs 12% of men). There, sex also sets the cutoff, so part of that number is the definition.

**Photo quality and glare (Stage 21).** From the pixels inside each cut-out we measured:
- glare: bright, nearly colorless pixels;
- dark and blown-out shares;
- blur: Laplacian variance;
- size.

All thresholds were fixed before running.
- **A quality filter doesn't help.** Dropping the worst 10% or 20% of photos at test time changes the best model's
  AUROC by -0.003 to +0.017, with no CI above 0. A few weaker models gain about +0.03 on Ghana nails.
- **Removing glare doesn't help.** Glare is rare: the median share is 0% everywhere except Italy's early batch (2%).
- **The quality numbers are a shortcut check.**
  - In Italy, glare alone separates anemic from healthy photos at 0.889 [0.787, 0.970]. Inside the early batch it
    drops to 0.53. So glare marks the photo batch that holds the anemic patients (Section 6.2), not anemia.
  - In Ghana the quality numbers are only mildly different (0.40-0.45).
  - The filter isn't neutral. In Italy it rejects anemic photos more often than healthy ones: 31-40% of the
    rejected are anemic, vs 19% overall. India and Ghana palms show the same at 10% rejected.

**TabPFN for the Hb number (Stage 22).** Same locations and cutoffs, plus the Moscow fingernails (Hb < 12.0 g/dL for
everyone, no sex column). TabPFN's regressor is compared with Stage 16's regressors and a mean-Hb dummy.
- **Only the Moscow nails get closer:** error 1.65 -> 1.59 g/dL, a change of -0.065 [-0.125, -0.004].
- **Elsewhere it ties the best Stage 16 regressor.** In Ghana it is 1.44 vs 1.38 for gradient boosting, but it ranks
  a little better (0.821 vs 0.802). That is still well below TabPFN's yes/no model (0.919).
- So for Ghana the yes/no model stays the better screen; the Hb number is the portable output.
- **Later caveat (Section 6.16):** the Ghana Hb estimates don't follow Hb inside the anemic group, and those of
  gradient boosting and TabPFN jump at the cutoff, so the Ghana Hb errors are mostly the folder trace.

**A vision model that crops the eyelid (Stage 23).** The datasets come with the eyelid already cut out by hand. Only
Eyes-Defy also has the full photos (India 94, Italy 121; 2 broken masks left out).
- **How it works:** a frozen DINOv2 learns from the hand masks which 14 px patches are eyelid. It then crops each
  held-out photo itself (5-fold CV by photo, no anemia labels). Its confidence is the mean probability inside its crop.
- **How close the crop is:** median Dice against the hand mask is 0.75 in Italy and 0.66 in India (1 = same pixels). It
  always found an eyelid.
- **Anemia on its crop:** close to the hand mask in Italy (rule 0.910 vs 0.925, TabPFN 0.902 vs 0.909). Looser in India
  (TabPFN 0.603 vs 0.680, CI crosses 0). Only gradient boosting in Italy is clearly worse (-0.046).
- **Confidence as a retake flag:**
  - In Italy confidence tracks crop quality a little (Spearman 0.26 [0.08, 0.43]); in India it doesn't (0.07).
  - Dropping the least confident 10-20% helps the learned models in India (+0.05). But all 10 photos it drops at 10%
    belong to anemic patients, so it isn't neutral.

Reports: [`reports/stage20_metadata.md`](../reports/stage20_metadata.md),
[`reports/stage21_quality.md`](../reports/stage21_quality.md), [`reports/stage22_hb_tabpfn.md`](../reports/stage22_hb_tabpfn.md),
[`reports/stage23_auto_crop.md`](../reports/stage23_auto_crop.md). Within-site and across-site stages are indexed in
[`reports/README.md`](../reports/README.md).

### 6.9 One child's eyelid, nail and palm together (Stage 24)

At the 2026-11-03 meeting the mentors suggested putting each child's nail and eyelid photos together, as if from the
same person. Section 6.7 couldn't. A third set from the same group made it possible: **Ghana conjunctiva photos**
(Appiahene, Asare, Donkoh 2022, Mendeley 10.17632/nt7r8hv2pz.1, CC BY 4.0). It has no spreadsheet, but:
- 414 of its 514 distinct photos are CP-AnemiC eyelid photos, pixel for pixel (up to rotation or flip). So they get
  CP-AnemiC's Hb, and its hospital where only one CP-AnemiC row matches.
- Its files are named like the nail and palm sets: `Anemic-105`, `Anemic-FN-105`, `AnemicP-105`. If the number is the
  child, the three photos belong together.

**Anemia: Hb < 11.0 g/dL from the CP-AnemiC sheet (children 6-59 months), one label per child for all three body
sites.** Section 6.7 used the nail and palm file-name labels instead; here those agree with Hb < 11.0 for 98.0% of the
children.

**Does the number link the photos?** The authors don't say, so we tested it. Photos of one child should agree in color
more than photos taken next to each other in the same session. Agreement = the correlation of color ranks (mean L*, a*,
b*) inside each label and batch, against 2000 shuffles. The rule was fixed before any model ran: p < 0.01 against both
whole-batch and neighbour shuffles.

| Sites | Same number | Shuffled among 5 neighbours | Linked? |
|---|---|---|---|
| nail - palm | 0.383 | 0.268 (p = 0.0005) | yes |
| eyelid - palm | 0.177 | 0.116 (p = 0.003) | yes |
| eyelid - nail | 0.089 | 0.055 (p = 0.07) | not shown |

Eyelid and nail colors agree too little to test directly, but both agree with the palm. So the three photos are
**probably** one child. That isn't proven; the authors' sheet would settle it.

**The children:** 302 have all three photos and an agreed Hb (41.4% anemic). We used 5x5 CV by child, keeping children
that share any photo together, and left one hospital out for the 300 whose hospital is known. *Early* = one model on all
the numbers; *late* = the mean of the per-site scores. *Pretend* = the same eyelids, each with a random nail and palm of
the same anemia label (the fallback when no link exists), 5 draws.

| TabPFN, 5x5 CV by child | AUROC | Change vs eyelid alone |
|---|---|---|
| Eyelid alone | 0.913 [0.877, 0.943] | - |
| Nail alone / palm alone | 0.754 / 0.866 | - |
| Eyelid + palm, late | 0.933 [0.904, 0.959] | +0.020 [-0.001, 0.043] |
| Eyelid + nail + palm, late | 0.931 [0.901, 0.958] | +0.018 [-0.010, 0.047] |
| Pretend children, all three, late | 0.967 (0.957-0.972 over draws) | +0.054 (every draw's CI above 0) |

- **Combining helps the weaker models, not the best one.**
  - Eyelid + nail + palm (late) adds +0.088 [0.038, 0.139] for random forest and +0.055 [0.015, 0.093] for gradient
    boosting. Both gains hold with a hospital held out.
  - TabPFN, already at 0.91 on the eyelid alone, gains +0.018 and the CI crosses 0.
  - One model on all 87 numbers (early) doesn't help TabPFN either (-0.017).
- **Pretend children overstate the gain about 3x:** 0.967 against 0.931 for the real children (-0.035, draws' CIs -0.070
  to +0.002).
  - Why, probably: one child's three photos share the same borderline Hb, so they make the same mistakes. Random partners
    make independent mistakes, and averaging cancels those out.
  - This also fits the link being real.
- **A catch (Section 6.10):** the photos are matched inside the Anemic / Non-anemic folders, so a wrong match still
  hands the model a photo with the same answer and pushes the score up. If some matches are wrong, the true gain is
  smaller than +0.018.
- **The Hb number doesn't improve:** gradient boosting's error is 1.32 g/dL on the eyelid and 1.33 with all three sites
  (dummy 1.64).

Not used: Korle Bu colorimetry (PLOS ONE 2023, 10.1371/journal.pone.0281736). It has 43 children; 25 are under 6 months
(no WHO cutoff), and only 4 of the rest are anemic. Report: [`reports/stage24_ghana_link.md`](../reports/stage24_ghana_link.md).

### 6.10 Cheating and fairness checks on the linked Ghana children (Stage 25)

Section 6.9 split by child, held hospitals out and compared real children with pretend ones. Four checks were still
missing (asked 2026-11-07). Same 302 children, folds and label: **Hb < 11.0 g/dL from the CP-AnemiC sheet**, with age
and sex from the same sheet. The answers were fixed in `configs/ghana_checks.yaml` before running.

| Check | Answer | Number |
|---|---|---|
| Does adding nail and palm make it less fair (girls vs boys; 6-23 vs 24-59 months)? | **no** | no gap widens; every CI of the change crosses 0. TabPFN with all three: girls 0.946, boys 0.919 |
| Can size and shape alone, with no color, find anemia? | **yes: a shortcut** | 0.693 [0.635, 0.752]. It sits in the eyelid cut-outs (0.699); nail 0.555, palm 0.498 |
| Do the color models use that shortcut? (follow-up) | **no** | inside each third of the shape score, TabPFN on the eyelid still scores 0.895-0.929 |
| Do one child's photos make the same mistakes? | **yes, eyelid and palm** | score correlation 0.318 [0.207, 0.427]; neighbouring number 0.195; random partner 0.00 |
| Could wrong matches inflate the gain? | **yes** | a quarter wrong: TabPFN +0.026 instead of +0.018; all wrong (pretend): +0.052 |

- **The shortcut:** anemic children's eyelid cut-outs are a little smaller and have more soft-edged pixels (the share
  of semi-transparent edge pixels alone: 0.684). Most likely it comes from how the cut-outs were made. On all 388
  CP-AnemiC photos the same check gave 0.565 (Section 6.1), so it is stronger in these 302 children.
  - The follow-up (which numbers carry it, and the color scores inside each third) was added after the check failed;
    it wasn't fixed beforehand.
  - The color models don't lean on it: inside each third their AUROC barely drops (0.895-0.929 vs 0.913 overall),
    although the share of anemic children runs from 23% to 60% across the thirds.
- **Same mistakes** explains why pretend children score higher (Section 6.9). One child's eyelid and palm scores err
  together; random partners don't. The same number beats the neighbouring one (+0.123 [0.001, 0.243]), so it is the
  child and not only the photo session. That also backs the eyelid-palm link.
- **Wrong matches** (a what-if; held-out scores reused): every wrong match pushes the score up, so TabPFN's +0.018 is,
  if anything, too high. Only the authors' linking sheet can tell how many matches are wrong.
- Report: [`reports/stage25_ghana_checks.md`](../reports/stage25_ghana_checks.md). Per-child held-out scores are saved in
  `results/stage25_ghana_checks.json`.

### 6.11 Fine-tuned DINOv2, and DINOv2 features next to the color numbers (Stage 26)

The mentors asked about DINOv2. Until now it was only used frozen (Section 4.4). Two new tries (2026-11-08), both on
DINOv2-small already on disk (nothing downloaded): (a) train the whole model on the photos; (b) give TabPFN the image
features next to the 29 color numbers, squeezed to 16 PCA numbers inside each training fold. Ghana children, the 388
photos with no copy, **Hb < 11.0 g/dL**; (b) also India and Italy (**WHO by sex: women < 12.0, men < 13.0 g/dL**).
The answers were fixed before running: (a) helps if it beats frozen DINOv2 (0.672); (b) helps if color + image beats
color alone (paired CI above 0).

| Ghana children (388 photos) | AUROC | Change vs color alone |
|---|---|---|
| DINOv2, frozen (Section 4.4) | 0.672 [0.616, 0.723] | - |
| **DINOv2, fine-tuned** (30 epochs, 5 folds, 1 seed, 23 min on the M1) | **0.690 [0.634, 0.741]** | - |
| ViT-B/16 / VisionFM, fine-tuned (Section 6.1) | 0.715 / 0.785 | - |
| TabPFN, 29 color numbers | **0.919 [0.893, 0.945]** | - |
| TabPFN, color + DINOv2 | 0.897 [0.865, 0.926] | -0.022 [-0.033, -0.011] |
| TabPFN, color + VisionFM | 0.905 [0.874, 0.935] | -0.014 [-0.025, -0.003] |

- **(a) Fine-tuning DINOv2 barely helps:** it passes the rule (0.690 vs 0.672), but by +0.02 with ranges that
  overlap almost completely, so we don't count it as a real gain. It fits the training photos (training AUROC
  0.997-1.00) and stays far below the color numbers.
- **(b) Image features make TabPFN slightly worse in Ghana**, also with a hospital held out (-0.014 for both). India
  and Italy: no change (every CI crosses 0).
- **Answer to the mentors:** with about 310 training photos, the big image models add noise, not signal. The 29 color
  numbers already carry what these photos have.
- Run it yourself: `python -m src.eyelid.finetune_vit --model dinov2` (fine-tune, ~25 min on an M1) and
  `python -m src.eyelid.tabpfn_image` (~50 min). Report: [`reports/stage26_tabpfn_image.md`](../reports/stage26_tabpfn_image.md);
  the fine-tune's held-out scores are in `results/stage9_vit_dinov2_cp_anemic_jitter.json`.


### 6.12 Does the model catch the sickest children? (Stage 27)

One AUROC treats a child at Hb 10.9 and a child at Hb 6 the same, so we split the 388 Ghana children (**anemic: Hb <
11.0 g/dL**) into the WHO severity bands for their age: severe < 7.0, moderate 7.0-9.9, mild 10.0-10.9 g/dL. Same
folds and models as Section 6.1. Threshold: 90% of healthy children cleared.

| Hb band | n | caught by TabPFN | caught by the redness rule |
|---|---|---|---|
| severe (< 7.0) | 16 | 0.81 [0.61, 1.00] | 0.19 |
| moderate (7.0-9.9) | 93 | 0.73 [0.60, 0.86] | 0.29 |
| mild (10.0-10.9) | 56 | 0.79 [0.66, 0.90] | 0.27 |

- **The catch rate is flat.** Moderate + severe minus mild: -0.04 [-0.17, +0.13]. We expected the mild cases to be the
  hard ones; they aren't.
- **Follow-up, added after seeing this:** the TabPFN score follows Hb over all children (rank correlation -0.58), but
  not inside the anemic group (+0.11 [-0.04, +0.26]) or the healthy group (+0.10 [-0.03, +0.23]).
- **What it means:** the score splits the children into two groups and doesn't rank them inside either. Paleness
  should grow as Hb falls, so this is a warning: the score may read something tied to the Anemic / Non-anemic label
  (how each group's photos were taken or cut out, see the shape shortcut in Section 6.10) and not Hb itself. Our checks
  so far can't tell that apart from eyelid color that saturates.
- Run: `python -m src.eyelid.severity` (~5 min). Report: [`reports/stage27_severity.md`](../reports/stage27_severity.md).


### 6.13 Fingernail and skin color numbers together (Stage 28)

Stage 12b showed the skin next to the nail pales with anemia too, so we gave the models both (2026-11-10). Moscow, 250
adults, **anemic: Hb < 12.0 g/dL for everyone**, same splits as Section 6.5.

| Input | Redness rule | Logistic regression | TabPFN |
|---|---|---|---|
| Nail alone | 0.703 | 0.818 | 0.823 |
| Skin alone | 0.730 | 0.763 | 0.768 |
| Nail + skin, one model | - | 0.818 | 0.825 (+0.002 [-0.019, +0.024]) |
| Nail + skin, scores averaged | 0.748 (+0.046 [+0.003, +0.084]) | 0.821 | 0.829 (+0.006 [-0.022, +0.035]) |

- **No trained model gains** (every change -0.006 to +0.017, every CI crosses 0, also on held-out photo sessions).
  The skin carries the nail's signal, only weaker.
- **The untrained rule gains a little** from averaging the two redness ranks, but stays below the models.
- No-color control (box sizes) 0.52; dummy 0.47.
- Run: `python -m src.nails_skin` (~15 min). Report: [`reports/stage28_nails_skin.md`](../reports/stage28_nails_skin.md).


### 6.14 A full audit of the TabPFN eyelid result (Stage 29)

TabPFN on the 29 color numbers (0.92) beats every vision model (0.67-0.79) on the 388 Ghana children (**anemic: Hb <
11.0 g/dL**). Seven checks, pass rules fixed before running (2026-11-13):

| Check | Result | Verdict |
|---|---|---|
| Shuffled labels, 100 times | real 0.883 vs shuffles mean 0.499, max 0.576 | pass |
| Hidden copies kept together | 0.884 (30-bit match, too loose); 0.910 with the 17 close pairs only | pass on follow-up |
| File metadata only | identical in every photo | pass |
| What it reads | redness alone 0.876, brightness alone 0.785, hue 0.574 | reads redness |
| Right direction | paler = riskier (-0.47 [-0.55, -0.39]) | pass |
| Model chosen without the test children | 0.919, TabPFN picked every time | pass |
| 61 never-used Ghana eyelid photos | TabPFN 0.586 [0.404, 0.759]; rule 0.673 | fail |

- **No sign of cheating,** and most of the score is in the redness numbers (but Section 6.15 shows that redness is
  partly a trace of how the photos were handled).
- **The never-used photos are a differently processed batch** (rotated, darker, less red), and there TabPFN loses to the plain rule. So TabPFN's edge holds within one
  consistent batch of photos, not across batches. Only 10 of the 61 are healthy, so the range is wide.
- The follow-up (checks 2 and 7) was added after they failed. The main report's near-copy pair count (75,690) is a
  counting bug; the right number is 224 (`reports/stage29_followup.md`).
- Run: `python -m src.eyelid.tabpfn_audit` (~2 h) and `python -m src.eyelid.tabpfn_audit_followup` (~25 min). Reports:
  [`reports/stage29_tabpfn_audit.md`](../reports/stage29_tabpfn_audit.md), [`reports/stage29_followup.md`](../reports/stage29_followup.md).

### 6.15 Does the score read anemia, or how the photos were handled? (Stage 30)

Pallor changes gradually with Hb, so a score that reads it can't jump at a cutoff that is a convention, and it should
follow Hb inside each group. The Ghana sets store anemic and healthy photos in separate folders, so a trace of how
each folder was photographed, cut out or saved would act like a switch at the cutoff. Same 29 color numbers on every
dataset with Hb; cutoffs as everywhere (Ghana children **Hb < 11.0 g/dL**; India and Italy **WHO by sex, < 12.0
women, < 13.0 men**, pregnancy not recorded; Moscow **< 12.0 g/dL** for everyone). Answers fixed before running
(`configs/handling_check.yaml`, 2026-11-14). The steady reference is a score that falls steadily with Hb and has the
model's own overall AUROC (2000 draws, no Hb error, so as steep near the cutoff as a steady signal can be).

| Dataset | TabPFN, everyone | TabPFN, within 1 g/dL of the cutoff | Steady signal (top 2.5%) | Jumps? |
|---|---|---|---|---|
| Ghana eyelids (388) | 0.919 | **0.938** [0.894, 0.974] | 0.72 (0.81) | **yes** |
| Ghana nails (302) | 0.754 | **0.760** [0.658, 0.855] | 0.60 (0.71) | **yes** |
| Ghana palms (302) | 0.866 | **0.888** [0.817, 0.951] | 0.66 (0.76) | **yes** |
| India eyelids (95) | 0.648 | 0.510 [0.289, 0.722] | 0.55 (0.75) | no |
| Italy eyelids (122) | 0.909 | 0.771 [0.511, 0.977] | 0.68 (0.88) | no |
| Moscow nails (250) | 0.823 | 0.569 [0.432, 0.700] | 0.58 (0.72) | no |

- Gradient boosting and the fine-tuned vision models jump on Ghana too (ViT 0.727 vs 0.58, DINOv2 0.679 vs 0.57,
  VisionFM 0.781 vs 0.61). Inside the anemic group the Ghana TabPFN score doesn't follow Hb (+0.11; a steady signal
  gives -0.69), while Moscow (-0.51) and India (-0.32) do.
- A regressor trained inside one group at a time finds only a weak Hb signal in the Ghana eyelids (anemic +0.21
  [0.05, 0.36], healthy +0.12, CI crosses 0), more in the palms (+0.32, +0.44), against +0.55 for anemic Moscow nails.
- Numbers with no color (size, cut-out shape, soft edge, sharpness, file bytes) predict the Ghana labels at 0.57-0.62,
  so the folders also differ in how the photos were cut out or saved (Italy 0.86, its known early batch).
- Small color edits of the Ghana test photos (15% brightness, gamma 0.8 or 1.25, 20% less saturation, 8% white
  balance) cost TabPFN 0.20-0.23 and gradient boosting 0.15-0.19; the rule moves less than 0.03. A shift the size of
  the 61-photo batch of Section 6.14 takes TabPFN to 0.66, close to the 0.59 it got there.

So the Ghana scores, TabPFN's 0.92 included, are not clean anemia numbers: part of what every model reads is how the
anemic and healthy photos were handled, and TabPFN reads it best. The photos still carry some real Hb signal, so it is
a mix we can't split. "A table model beats vision models" therefore does not hold as a claim about anemia; where no
trace shows (India, Italy, Moscow), TabPFN matches the untrained rule or adds a little (Moscow 0.82 vs 0.70). This is
not a leak in our splits: the trace is in every published photo, training and test alike, so the leak checks of
Section 6.14 can't see it. The jump test itself is a cheap check for any dataset with a measured Hb.

Run: `python -m src.eyelid.handling_check` (~1 h on CPU) and `python -m src.eyelid.handling_check_vision`. Reports:
[`reports/stage30_handling_check.md`](../reports/stage30_handling_check.md), [`reports/stage30_vision.md`](../reports/stage30_vision.md).

### 6.16 Can the trace be taken out? And does it reach the Hb number? (Stage 31)

A trace shared by a whole label folder drops out of differences inside the folder. The **within-folder model** uses
only those: in each training fold each label group's average is taken out of the 29 numbers and out of Hb, ridge is
fit on what is left, and the test photos are scored as they are. Same datasets, folds and cutoffs as Section 6.15
(Ghana children **Hb < 11.0 g/dL**; India and Italy **WHO by sex, < 12.0 women, < 13.0 men**; Moscow **< 12.0 g/dL**
for everyone); answers fixed before running (`configs/trace_free.yaml`). It counts as trusted only if it keeps the
signal on at least 2 of the 3 clean datasets.

| Dataset | Ridge on Hb | Within-folder ridge | Change [95% CI] | Jumps? |
|---|---|---|---|---|
| Ghana eyelids (388) | 0.672 | 0.495 | -0.177 [-0.254, -0.103] | no |
| Ghana nails (302) | 0.622 | 0.498 | -0.124 [-0.197, -0.050] | no |
| Ghana palms (302) | 0.652 | 0.531 | -0.121 [-0.206, -0.040] | no |
| India eyelids (95) | 0.699 | 0.553 | -0.145 [-0.291, -0.002] | no |
| Italy eyelids (122) | 0.936 | 0.530 | -0.406 [-0.547, -0.265] | no |
| Moscow nails (250) | 0.803 | 0.557 | -0.246 [-0.335, -0.162] | no |

- **Not trusted, so no trace-free Ghana number.** The model loses as much on the clean datasets as on Ghana: inside
  one label group Hb spans only a few g/dL, so taking out each group's average throws away real pallor too.
- **The Hb-number models carry the trace.** None of Stage 16's three regressors or the TabPFN regressor follows Hb
  inside the Ghana anemic group (eyelids -0.15 to 0.00, every CI crosses 0), while in India (-0.26 to -0.32) and
  Moscow (-0.45 to -0.63) all four do. Gradient boosting, Stage 16's best Ghana model (error 1.378 g/dL), jumps at the
  cutoff on the eyelids (0.72 near the cutoff vs 0.62, p = 0.024), as does the TabPFN regressor (0.80 vs 0.63; palms
  too). So the Ghana Hb error of 1.38 vs 1.71 comes mostly from getting the folder right.
- **Where the trace sits.** Six single numbers jump on the Ghana eyelids: saturation (mean, median), blue (mean,
  median), green (median) and R/G. Each separates the groups better near the cutoff (0.67-0.71) than on everyone
  (0.52-0.62), which no steady signal can do. One number jumps on the nails, none on the palms or the clean datasets.
  The two eyelid folders store their files the same way (PNG layout, resolution tag, black under transparent pixels;
  a scratch check), and TabPFN still jumps with one of the 10 hospitals held out (0.922 vs 0.71).
- **Transfer.** Trained on Ghana nails, TabPFN scores 0.30 on Moscow nails, worse than a coin flip; the within-folder
  model 0.67, level with the rule (0.70). On eyelids it doesn't help (India 0.51, Italy 0.47).

Run: `python -m src.eyelid.trace_free` (~25 min on CPU), `python -m src.eyelid.trace_free_hb_models` (~8 min).
Reports: [`reports/stage31_trace_free.md`](../reports/stage31_trace_free.md),
[`reports/stage31_hb_models.md`](../reports/stage31_hb_models.md).

### 6.17 Is TabPFN fragile to small photo edits everywhere? (Stage 32)

Section 6.15's seven edits (brightness x0.85 and x1.15, gamma 0.8 and 1.25, 20% less saturation, two 8% white-balance
shifts) on the test photos of every dataset; models trained on the photos as they are. A second TabPFN is trained on
each photo plus 3 copies with a random white balance, brightness, gamma and saturation change inside those ranges.
An edit breaks a model if it costs at least 0.05 (CI below 0) while the rule moves less than 0.02; answers fixed
before running (`configs/edit_robustness.yaml`).

| Dataset | TabPFN | Edits that break it | Average cost | With edited copies | Edits that break it | Average cost | Still jumps? |
|---|---|---|---|---|---|---|---|
| Ghana eyelids | 0.919 | **6 of 7** | 0.21 | 0.878 | 4 | 0.05 | yes |
| Ghana nails | 0.754 | **4 of 7** | 0.08 | 0.740 | 3 | 0.04 | yes |
| Ghana palms | 0.866 | **7 of 7** | 0.12 | 0.865 | 4 | 0.06 | yes |
| India eyelids | 0.648 | 0 | 0.02 | 0.575 | 0 | +0.03 | - |
| Italy eyelids | 0.909 | 0 | 0.00 | 0.901 | 0 | 0.00 | - |
| Moscow nails | 0.823 | 0 | 0.02 | 0.797 | 0 | 0.01 | - |

The fragility belongs to the Ghana data, not to TabPFN: the same model on the same numbers shrugs off the same edits
on India, Italy and Moscow, while logistic regression and the rule hold everywhere. That was a prediction the trace
reading of Section 6.15 could have failed. Training on edited copies makes TabPFN much steadier on Ghana for a small
price, but the jump stays, so the trace is not a plain color cast over the whole photo.

Run: `python -m src.eyelid.edit_robustness` (~65 min on CPU). Report:
[`reports/stage32_edit_robustness.md`](../reports/stage32_edit_robustness.md).

### 6.18 Can the trace be measured and taken out? Would our checks catch a trace we plant? (Stage 33)

Pallor changes smoothly with Hb, so a step in the score exactly at the cutoff is the trace. Each score is put on one
scale (ranks mapped to a normal curve) and fit as a straight line in Hb plus a step at the cutoff, using everyone
within 2 g/dL of it; the trace-free score takes the step off every anemic person. To test this, a fake folder trace is
planted in the clean datasets: the anemic photos only get one mild edit (gamma 0.9, 10% less saturation, or a 4%
white-balance shift) and the models are retrained. Answers fixed before running (`configs/trace_split.yaml`; three
changes after a smoke run, before the real run, are listed there). Cutoffs: Ghana children Hb < 11.0 g/dL;
India and Italy adults WHO by sex (women < 12.0, men < 13.0 g/dL, pregnancy not recorded); Moscow adults Hb < 12.0
g/dL for everyone (no sex column).

| Dataset | TabPFN | Step at the cutoff (score SDs) | Trace-free AUROC |
|---|---|---|---|
| Ghana eyelids | 0.919 | **1.55** [1.15, 1.95] | 0.41 |
| Ghana nails | 0.754 | **0.94** [0.27, 1.56] | 0.48 |
| Ghana palms | 0.866 | **1.80** [1.22, 2.35] | 0.29 |
| India eyelids | 0.648 | -0.27 [-1.44, 0.85] | 0.72 |
| Italy eyelids | 0.909 | 0.09 [-1.22, 1.36] | 0.90 |
| Moscow nails | 0.823 | -0.01 [-0.48, 0.46] | 0.82 |

The step is a second jump check and agrees with Section 6.15: large on all three Ghana sets (gradient boosting too),
indistinguishable from 0 on the clean ones. But taking it out is not trustworthy: on the planted traces it gets the
unplanted AUROC back for at most 1 of each model's 4-7 plants and on Moscow lands 0.01-0.10 too low, and on Ghana it
would put TabPFN below chance. So there is still no clean Ghana number. The planted traces matter more: a mild edit of
one folder lifts AUROC by 0.06-0.27 on India and Moscow, as much as TabPFN's Ghana lead over the rule (0.27), and the
jump test catches only 10 of 24 (Moscow 7 of 11, India 3 of 11, Italy 0 of 2). A pass on a small dataset is weak
evidence.

Run: `python -m src.eyelid.trace_split` (~30 min on CPU). Report:
[`reports/stage33_trace_split.md`](../reports/stage33_trace_split.md).

### 6.19 Where in the photo is the Ghana trace? (Stage 34)

If each folder was cut out by a different hand or tool, the trace would sit at the cut-out's edge. Core = the half of
each cut-out's pixels farthest from its edge, ring = the other half; the 29 color numbers on each, models retrained,
Section 6.15's jump test on each (`configs/trace_location.yaml`). Same cutoffs as Section 6.18; Moscow is left out
(nail boxes in a full photo, no cut-out edge).

| Dataset | TabPFN, whole cut-out | Core only | Ring only | Core jumps? | Ring jumps? |
|---|---|---|---|---|---|
| Ghana eyelids | 0.919 | 0.900 | 0.893 | yes | yes |
| Ghana nails | 0.754 | 0.724 | 0.743 | yes | yes |
| Ghana palms | 0.868 | 0.873 | 0.836 | yes | yes |
| India eyelids | 0.642 | 0.636 | 0.585 | no | no |
| Italy eyelids | 0.910 | 0.903 | 0.913 | no | no |

Core and ring both jump on every Ghana set and keep nearly the whole AUROC, while the core alone keeps the clean signal
on India and Italy. The no-color numbers (size, shape, sharpness, file bytes) don't jump on their own, except a lone
flag for palm photo height. So the trace is in the colors all through the region, not in how it was cut out: with
Sections 6.16-6.17, it fits a difference in how or when each folder's photos were taken or processed, which the data
doesn't record.

Run: `python -m src.eyelid.trace_location` (~22 min on CPU). Report:
[`reports/stage34_trace_location.md`](../reports/stage34_trace_location.md).

### 6.20 TabPFN on Ghana with redness only, and a model forced to read redness one way (Stages 35-36)

Ghana only; anemic = **Hb < 11.0 g/dL** (children 6-59 months) on the eyelids (388 photos), nails and palms (302 linked
children). TabPFN only ever sees color numbers, so a trace can only come in through them. We gave TabPFN smaller input
sets (mean redness; the redness numbers; all 29 minus the numbers that jump on their own) and put every score through
the jump test (Section 6.15), the step at the cutoff (6.18) and the seven photo edits (6.17). Then gradient boosting
with a monotonic constraint: less red can only mean more anemic (`configs/redness_check.yaml`,
`configs/forced_redness.yaml`; answers fixed before running). "(trace)" = fails at least one of the three checks.

| Ghana set (Hb < 11.0 g/dL) | Rule | Forced model, mean redness | Free gradient boosting, mean redness | TabPFN, 5 redness numbers | TabPFN, all 29 |
|---|---|---|---|---|---|
| Eyelids | 0.650 (trace) | 0.621 (trace) | 0.606 (trace) | 0.876 (trace) | 0.919 (trace) |
| Nails | 0.493 | 0.453 | 0.542 | 0.697 (trace) | 0.754 (trace) |
| Palms | 0.597 | 0.580 | 0.697 (trace) | 0.779 (trace) | 0.866 (trace) |

No TabPFN input set passes on any Ghana set, and each set that lifts it above the rule also carries the trace. The
forced model matches the rule (no trace on nails and palms); the free model on the same numbers gains 0.10-0.13 and
that gain comes with the trace. On the eyelids even the rule jumps. The one score that passes every check and beats
the rule is logistic regression on the nails: 0.637 [0.574, 0.699]. So what flexible models add on Ghana is not
"paler = more anemic", and the Ghana numbers we can defend are the rule and the simple models, about 0.60-0.65.
Passing the checks is not proof (Section 6.18: the jump test caught 10 of 24 planted traces).

Run: `python -m src.eyelid.redness_check` (~50 min on CPU), `python -m src.eyelid.forced_redness` (~3 min). Reports:
[`reports/stage35_redness_check.md`](../reports/stage35_redness_check.md),
[`reports/stage36_forced_redness.md`](../reports/stage36_forced_redness.md).

### 6.21 TabPFN or the 29 numbers? Age and sex, and the numbers that shouldn't carry paleness (Stage 37)

Ghana eyelids only (388 photos, 165 anemic); anemic = **Hb < 11.0 g/dL** (children 6-59 months). The three asks from
the 2026-11-17 mentor meeting: put a logistic regression and an MLP on TabPFN's exact 29 numbers, to split the model
from the features; add age (months) and sex (0/1) next to them (the data has no BMI); and give the models only the
numbers that shouldn't carry paleness (hue, green, blue, yellow-blue) and combinations of redness, brightness and
saturation. Gradient boosting sits next to them; the MLP's size and L2 penalty are picked by an inner CV inside each
training fold. Same folds and checks as Section 6.20 (`configs/model_vs_features.yaml`; answers fixed before running).

| Inputs (Ghana eyelids, Hb < 11.0) | Logistic regression | MLP | Gradient boosting | TabPFN |
|---|---|---|---|---|
| All 29 numbers | 0.680 | 0.870 (trace) | 0.846 (trace) | 0.919 (trace) |
| 29 + age + sex | 0.686 | 0.810 (trace) | 0.833 (trace) | 0.918 (trace) |
| Age + sex alone | 0.591 | 0.576 | 0.571 | 0.576 |
| Not useful: hue, green, blue, yellow-blue | 0.641 | 0.835 (trace) | 0.788 (trace) | 0.903 (trace) |
| Paleness: redness, brightness, saturation | 0.667 | 0.863 (trace) | 0.846 (trace) | 0.917 (trace) |

Most of TabPFN's score is in the 29 numbers: the MLP gets 0.870, and TabPFN adds 0.049 [0.023, 0.078] (0.084 with one
hospital held out). Logistic regression stays at the rule's level (0.680 vs 0.650), so the lift needs a flexible model,
and every flexible-model score carries the trace. Age and sex help no model (TabPFN -0.001 [-0.009, 0.006], MLP
-0.060 [-0.089, -0.031]). The numbers that shouldn't carry paleness nearly match the ones that should (TabPFN 0.903 vs
0.917, -0.014 [-0.030, 0.001]). Brightness + saturation without any redness gives TabPFN 0.895, but brightness and
saturation are paleness cues themselves (Section 6.27), so that number is not a sign of the trace on its own. What
lifts Ghana above the rule is also in the numbers that shouldn't carry paleness (mostly green and blue, Section 6.27),
which fits the folder trace (Section 6.15) better than paleness.

Run: `python -m src.eyelid.model_vs_features` (~2.5 h on CPU). Report:
[`reports/stage37_model_vs_features.md`](../reports/stage37_model_vs_features.md).

### 6.22 Severity on the x axis, and a fixed number of blood tests (Stage 38)

Ghana eyelids (388, 165 anemic); every model trained on anemic = **Hb < 11.0 g/dL** (children 6-59 months), 5x5 CV.
The mentors' advice to the whole group (2026-11-17): plot AUROC against severity, and count how many anemic children a
score catches when only 20 of 100 can be tested. The same held-out score is checked against Hb < 10, 9, 8 and 7
(`configs/presentation_numbers.yaml`; answers fixed before running).

![AUROC by Hb cutoff](../reports/figures/stage38_severity_auroc.png)

No score picks out the sickest 9% (Hb < 8) better than all anemic children. TabPFN falls from 0.919 to 0.749
(-0.170 [-0.235, -0.108]), about as much as a score that knows only the anemic and healthy folder falls on these
children (1.00 -> 0.82), while a score that
follows Hb should rise there (far fewer children sit near 8 g/dL than near 11). With 20 tests per 100 children,
TabPFN catches 43% [38%, 48%] of the anemic ones (at most 47% is possible), the rule 29% and random picking 20%.

Run: `python -m src.eyelid.presentation_numbers` (~10 min on CPU). Report:
[`reports/stage38_presentation_numbers.md`](../reports/stage38_presentation_numbers.md). Slide outline for the group talk:
[`docs/talk_outline_image_side.md`](../docs/talk_outline_image_side.md).

### 6.23 Does any Ghana body site read severity beyond the folder? (Stage 39)

Ghana eyelids (388) and the 302 children with a linked eyelid, nail and palm photo; models trained on anemic =
**Hb < 11.0 g/dL** (children 6-59 months), 5x5 CV. Each score's severity curve is drawn next to two lines matched to its
own AUROC at Hb < 11: a score that knows only the anemic or healthy folder (every anemic-healthy pair ordered right with
the same chance, two anemic children a coin flip: at cutoff t, (H x A + 0.5 x M) / (H + M)) and a score that follows Hb
(the jump test's steady score). Answer fixed before running (`configs/severity_reference.yaml`): a score reads severity
if its AUROC at Hb < 8 beats the folder line, CI above 0.

![TabPFN against the two reference lines](../reports/figures/stage39_severity_reference.png)

No score passes on any site. At Hb < 8 TabPFN sits on the folder line on the eyelids (0.749 vs 0.764) and palms (0.713
vs 0.734), about 0.2 below a score that follows Hb (0.958, 0.928); on the nails it falls below even the folder line
(-0.107 [-0.213, -0.009]). So on every Ghana body site the scores carry the anemic or healthy label and nothing about
how low Hb is, which fits the folder trace (Section 6.15) and not paleness.

Run: `python -m src.eyelid.severity_reference` (~35 min on CPU). Report:
[`reports/stage39_severity_reference.md`](../reports/stage39_severity_reference.md).

### 6.24 Do the two newest trace checks pass clean data, and catch a trace we plant? (Stage 40)

The folder-only line (Section 6.23) and the numbers that shouldn't carry paleness (Section 6.21) were run on Ghana
only. Here both go on the clean sets as audit controls: India and Italy eyelids (**WHO by sex, women < 12.0, men < 13.0
g/dL**, pregnancy not recorded) and Moscow nails (**Hb < 12.0 g/dL** for everyone, no sex column), as they are and with
Section 6.18's planted traces. Logistic regression, gradient boosting and TabPFN, 5x5 CV; folder line 2 g/dL below each
person's own cutoff (India 28 people that far, Italy 9, Moscow 38). Answer fixed before running
(`configs/check_power.yaml`): a check is useful if it flags at most 1 of the 9 clean scores and catches at least 11 of
the 24 planted traces.

| Check | Clean scores flagged | Planted traces caught | Useful? |
|---|---|---|---|
| Jump test (Section 6.15) | - | 10 of 24 | - |
| Folder-only line (Section 6.23) | 3 of 9, all on Italy | 5 of 24 | no |
| Not-useful numbers (Section 6.21) | 2 of 9, Moscow nails | 11 of 24 | no |

Neither new check works alone. The folder line flags only a score that carries nothing beyond the label: every
trained model beats it on Moscow (+0.08 to +0.10, CIs above 0), but Italy has too few people far below the cutoff, and
a planted trace mixed with real pallor still beats the line. The not-useful numbers pass India and Italy eyelids, but on
Moscow nails hue and blue carry pallor too (TabPFN 0.818 vs 0.822). Together the jump test and the not-useful numbers
catch 12 of 24, and no check catches the gamma or saturation plants on India's 95 adults (+0.06 to +0.27).

Run: `python -m src.eyelid.check_power` (~1.5 h on CPU). Report:
[`reports/stage40_check_power.md`](../reports/stage40_check_power.md).

### 6.25 Do the edit test, the step at the cutoff and Hb inside the anemic group catch a trace we plant? (Stage 41)

Section 6.24 tested three checks on Section 6.18's planted traces. Here the other three color checks go on the same
24 plants and 9 clean scores (logistic regression, gradient boosting and TabPFN on India and Italy eyelids, **WHO by
sex, women < 12.0, men < 13.0 g/dL**, and Moscow nails, **Hb < 12.0 g/dL** for everyone): the photo edits of Section
6.17 (the plant is part of the photo, the test edit goes on top), the step at the cutoff of Section 6.18, and whether
the score falls as Hb falls inside the anemic group (Section 6.15). Same bar, fixed before running
(`configs/plant_power.yaml`): at most 1 clean score flagged, at least 11 plants caught.

| Check | Clean scores flagged | Planted traces caught | India gamma and saturation plants |
|---|---|---|---|
| Step at the cutoff | 0 of 9 | **17 of 24** | 1 of 8 |
| Photo edits | 2 of 9 | 13 of 24 | 4 of 8 |
| Not-useful numbers (6.24) | 2 of 9 | 11 of 24 | 0 of 8 |
| Jump test (6.24) | 0 of 9 | 10 of 24 | 0 of 8 |
| Hb inside the anemic group | 3 of 9, all Italy | 7 of 24 | 0 of 8 |
| Folder-only line (6.24) | 3 of 9, all Italy | 5 of 24 | 0 of 8 |
| All six together | 7 of 9 | 20 of 24 | 4 of 8 |

The step at the cutoff is the one check that clears the bar: no clean score flagged, and every plant the jump test
catches plus 7 more. The photo edits are the only check that reaches India's gamma and saturation plants (4 of 8), but
break logistic regression on 1 edit on clean India and gradient boosting on 3 on clean Moscow. Adding checks mostly
adds false alarms: all six together flag 7 of the 9 clean scores. Even so, 4 plants on India's 95 adults pass every
check.

Run: `python -m src.eyelid.plant_power` (~45 min on CPU). Report:
[`reports/stage41_plant_power.md`](../reports/stage41_plant_power.md).

### 6.26 Is the step at the cutoff solid, at other windows and on fewer people? (Stage 42)

Section 6.25 made the step at the cutoff the main trace check, but ran it at one window (2 g/dL) and on each set's full
size. Here the same 9 clean scores and 24 plants (India and Italy eyelids, **WHO by sex, women < 12.0, men < 13.0
g/dL**; Moscow nails, **Hb < 12.0 g/dL** for everyone) go through the step at windows of 1, 1.5, 2 and 3 g/dL, and at
2 g/dL through 200 random sets of 95 and 150 people (models not refit). Bar fixed before running
(`configs/step_power.yaml`): at every window at most 1 clean score flagged and at least 11 plants caught.

| Window | Clean scores flagged | Planted traces caught |
|---|---|---|
| 1 g/dL | 0 of 9 | 11 of 24 |
| 1.5 g/dL | 0 of 9 | 8 of 24 |
| 2 g/dL | 0 of 9 | **17 of 24** |
| 3 g/dL | 0 of 9 | 16 of 24 |

The step never flags a clean score, but what it catches moves with the window, and it fails the bar at 1.5 g/dL. Only
7 plants, all on Moscow, are caught at every window. On 95 Moscow people it catches 46% [42%, 49%] of the plants all 250
catch, and 65% [61%, 68%] on 150. So a step flag is believable, while a pass at one window, or on fewer than about 150
people, is weak evidence.

Run: `python -m src.eyelid.step_power` (~17 min on CPU). Report:
[`reports/stage42_step_power.md`](../reports/stage42_step_power.md).

### 6.27 Hue and yellow-blue only, and a model forced to read all three paleness cues (Stage 43)

Two ideas left open by Sections 6.20-6.21, on the Ghana eyelids (388 photos), nails and palms (302 linked children),
**Hb < 11.0 g/dL**: (1) hue and yellow-blue alone (6 numbers); (2) gradient boosting forced so less red, less saturated
or brighter can only mean more anemic. Same models, folds and checks as Section 6.20; answers fixed before running
(`configs/three_cues.yaml`).

| Site | TabPFN: hue + yellow-blue vs paleness | Forced, three cues | Forced minus rule |
|---|---|---|---|
| Eyelids | 0.823 vs 0.917 | 0.636 | -0.014 [-0.038, 0.010] |
| Nails | 0.598 vs 0.775 | 0.466 | -0.028 [-0.076, 0.022] |
| Palms | 0.786 vs 0.862 | 0.584 | -0.013 [-0.046, 0.022] |

Hue and yellow-blue are not "weird" for any model on any site: they score 0.03-0.18 below the paleness numbers, so
Section 6.21's near-match needed green and blue. The forced model matches the rule on every site, while the free model
on the same 9 numbers gains 0.15-0.20 and carries the trace. Reading the three cues the pallor way gets the rule's
score, no more.

Run: `python -m src.eyelid.three_cues` (~1 h on CPU). Report:
[`reports/stage43_three_cues.md`](../reports/stage43_three_cues.md).

## 7. Discussion

**Published numbers are real but not what they seem.** Both published eyelid methods reproduce, but their test sets share photos with training, and on Eyes-Defy the label is almost the same variable as the country. A 98% score there says little about a new patient.

**What survives is simple.** On clean CP-AnemiC data, color statistics beat a large pretrained model; across datasets, only the untrained "less red = anemic" rule keeps working. The learned models fit the camera, not the conjunctiva. That points to fixing the camera gap (a color reference card in each photo, or per-device color calibration) before training anything bigger. Part III backs this up: a fine-tuned ViT fits every training set perfectly yet does worse than gradient boosting on 29 color numbers, the best Ghana result comes from a tabular model (TabPFN) on those same numbers (though Section 6.15 shows part of every Ghana score is a trace of photo handling), and removing the country shortcut by debiasing doesn't add accuracy inside a country. The limit is the data (too few photos per population, one camera setup per site), not the model.

**Survey answers are a weak but portable screen.** Six routine questions lift the share of anemic women found at a 30% testing budget from 29% to 38%, and that small gain carries to two other countries and a survey 9 years newer with little loss. It is a modest tool on its own; the simulation suggests it is most useful as a cheap add-on to a better signal.

**Practical lessons:**

1. Check for duplicate photos before splitting (CP-AnemiC has 233 extra copies).
2. Split by photo, patient or cluster *before* augmenting.
3. Report a site or country baseline next to any model trained on pooled sites.
4. Never choose epochs or thresholds on the test set.
5. Test on a different dataset or country before trusting a number.
6. Check that the score follows the measured Hb and doesn't jump at the label cutoff (Section 6.15). A jump means the
   photos carry the label in something other than the disease, for example how each label's photos were handled.
   On small sets it misses most planted traces (Section 6.18), so a pass there is weak evidence.
7. Edit the test photos a little (brightness, white balance) and see whether the score holds (Section 6.17). A model
   that breaks while the plain rule doesn't is reading something more delicate than pallor.
8. Plant a fake trace (a mild edit of one label's photos) to see whether your checks would catch it (Section 6.18).
9. If Hb is measured, fit the step at the cutoff first: on planted traces it flagged no clean score and caught 17 of
   24 (Section 6.25). Fix its window before looking: its flags hold at every window, but what it catches moves with
   the window, and below about 150 people a pass is weak (Section 6.26). Add the photo edits for the traces it
   misses; piling on every check mostly adds false alarms.

## 8. Ethics and data use

- **No individual data in this repository.** Photos, survey records, labels and per-person results stay on our machines (`data/` and `results/` are gitignored); only code, configs and aggregate reports are committed.
- **We follow each dataset's terms.** CP-AnemiC is for academic use; Eyes-Defy asks users to cite its papers [3]; DHS data is used under the DHS Program's registration terms and cannot be shared.
- **Skin tone, camera and site.** Conjunctiva color varies with skin tone, camera and lighting. Our results show how easily models latch onto site and camera differences, which could make a deployed tool fail unevenly across populations.
- **Not a diagnostic tool.** Nothing here is clinically validated. A screening tool would need prospective testing on new patients from new sites.

## 9. Limitations

- **No paired data.** No dataset links an eyelid photo to survey answers for the same person, so fusion is simulated and assumes the two signals are independent given anemia.
- **Different populations.** CP-AnemiC is young children, Eyes-Defy is adults including men, the survey is women 15-49.
- **Cutoffs differ.** CP-AnemiC: Hb < 11.0 (children). Eyes-Defy: the ViT paper's cutoffs in Part I, WHO by sex in Part II (pregnancy not recorded; assumed not pregnant). DHS: `v457` (WHO for women, adjusted for altitude and smoking). Fingernails (Section 6.6): Hb < 12.0 for everyone, since sex is not recorded. Ghana palm and nails (Section 6.7): the dataset's own label, cutoff not stated. Ghana eyelid + nail + palm (Sections 6.9 and 6.10): Hb < 11.0 from the CP-AnemiC sheet for all three sites. Section 6.11: Hb < 11.0 in Ghana, WHO by sex in India and Italy.
- **The Ghana body-site link is inferred** from file names and color agreement (Section 6.9); the authors don't document it. Wrong matches would inflate the combined score, since matches are made inside the Anemic / Non-anemic folders (Section 6.10).
- **The linked Ghana eyelid cut-outs carry a size-and-shape shortcut** (0.69 with no color, Section 6.10). The color models don't use it, but its cause is unknown.
- **Survey rounds differ.** Zimbabwe 2015 vs Malawi and Zambia 2024, so transfer mixes country with time. Malawi's missing wealth index is imputed inside the model.
- **Small image test sets.** Eyes-Defy test sets hold 44 photos when split by photo; Italy has few anemic adults.
- **Replications are not identical recipes.** Replication A uses ImageNet weights and 30 epochs; we do not have either paper's exact split or code; GPU differences (Apple M1 vs NVIDIA) can shift results slightly.
- **Duplicate detection is not perfect**, and labels on copied CP-AnemiC photos conflict (one photo is recorded with Hb 10.2 and 5.8); there is no patient ID.
- **The jump test has little power on small sets.** It caught 3 of 11 planted folder traces on India (95 adults) and 0 of 2 on Italy (122), so their pass in Section 6.15 is weak; Moscow (250) is better tested (7 of 11).
- **Italy is confounded by photo batch.** Its anemic patients were almost all photographed in the first 31 folders, so Italian scores mostly measure the batch; we report the early batch alone (31 photos) as the fairer check.
- **The fine-tuned ViT, VisionFM and DINOv2 have one seed each**, so their CIs come from the bootstrap only, not from seed variation.
- **The Chemhaka et al. comparison** is on the survey side: [survey_analysis.md, Section 3.9](survey_analysis.md#39-comparison-with-chemhaka-et-al-1).

## 10. Reproducing

```bash
python3.12 -m venv .venv          # Python 3.11 or newer
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Raw data is **never committed** (`data/` and `results/` are gitignored). Download each dataset and place it here:

| Dataset | Folder | Source |
|---|---|---|
| CP-AnemiC | `data/raw/cp_anemic/` | Mendeley Data (academic use) |
| Eyes-Defy-Anemia | `data/raw/eyes_defy/` (the `India/`, `Italy/` folders and the `.docx`) | IEEE DataPort, or the Kaggle mirror `harshwardhanfartale/eyes-defy-anemia` |
| DHS Individual Recode | `data/raw/dhs/{zimbabwe,malawi,zambia}/` (the `*IR*DT` folders: ZWIR72, MWIR81, ZMIR81) | DHS Program (registration required) |
| VisionFM external-eye weights (optional) | `data/weights/visionfm/VFM_External_weights.pth` | VisionFM GitHub README (github.com/ABILab-CUHK/VisionFM), research use only |
| TabPFN v2 classifier weights | `data/weights/tabpfn/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` | Hugging Face `Prior-Labs/TabPFN-v2-clf` (open download; see its model card for the license) |
| TabPFN v2 regressor weights (Stage 22) | `data/weights/tabpfn_reg/tabpfn-v2-regressor.ckpt` | Hugging Face `Prior-Labs/TabPFN-v2-reg` (open download; see its model card for the license) |
| Fingernails (Yakimov et al. 2024) | `data/raw/yakimov_nails/` (`metadata.csv` and `photo/`, unzipped from `data.zip`) | figshare 10.6084/m9.figshare.c.6760179 (CC0) |
| Ghana palm (Asare et al. 2022) | `data/raw/ghana_palm/Palm/` (unpacked from `Palm.rar`) | Mendeley Data 10.17632/ccr8cm22vz.1 (CC BY 4.0) |
| Ghana fingernails (Asare et al. 2022) | `data/raw/ghana_nails/Fingernails/` (unpacked from `Fingernails.rar`) | Mendeley Data 10.17632/2xx4j3kjg2.1 (CC BY 4.0) |
| Ghana conjunctiva (Appiahene et al. 2022, Stage 24) | `data/raw/ghana_conj/Conjunctiva/` (unzipped from `nt7r8hv2pz-1.zip`, downloaded 2026-11-05) | Mendeley Data 10.17632/nt7r8hv2pz.1 (CC BY 4.0) |
| Korle Bu colorimetry (checked, not used) | `data/raw/ghana_colorimetry/` (`pone.0281736.s002.xlsx`, `.s003.xlsx`, downloaded 2026-11-05) | PLOS ONE 10.1371/journal.pone.0281736 supporting files (CC BY 4.0) |

Then run, in order (Section 11 lists what each file does):

```bash
python -m src.eyelid.audit                 # CP-AnemiC audit and labels
python -m src.eyelid.audit_eyes_defy       # Eyes-Defy audit and the ViT paper's labels
python -m src.eyelid.train_color           # color baselines (4.4)
python -m src.eyelid.train_probe           # DINOv2 probe (4.4)
python -m src.eyelid.replicate_cnn         # Replication A, ~1 h on an M1
python -m src.eyelid.replicate_vit --seeds 0 1 2 3 4                 # Replication B, ~2.5 h
python -m src.eyelid.replicate_vit --seeds 0 1 2 3 4 --track-epochs  # best-epoch check, ~2.5 h
python -m src.eyelid.cross_dataset         # 5.1, ~2 min
python -m src.survey.build_dataset         # DHS -> data/processed/{country}_clean.parquet
python -m src.survey.audit                 # DHS audit
python -m src.survey.train_baselines       # 5.2, ~2 min
python -m src.survey.transfer              # 5.3, ~2 min
python -m src.fusion_sim                   # 5.4, ~2 min
python -m src.eyelid.finetune_vit          # 6.1, fine-tuned ViT per population, ~2 h on an M1
python -m src.eyelid.finetune_vit --model visionfm   # 6.1, fine-tuned VisionFM on CP-AnemiC
python -m src.eyelid.ceiling               # 6.1, model ladder incl. TabPFN, learning curves, regions, copies (reads the ViT results; VisionFM rung if its weights are present)
python -m src.eyelid.populations           # 6.2
python -m src.eyelid.debias                # 6.3
python -m src.eyelid.clinical              # 6.4 (reads the ViT results)
python -m src.nails                        # 6.6, fingernails
python -m src.ghana_sites                  # 6.7, Ghana palm and fingernails
python -m src.eyelid.tabpfn_checks         # 6.1, TabPFN shortcut checks (no color, leave one hospital out)
python -m src.eyelid.tabpfn_transfer       # 6.1, TabPFN across datasets (Ghana <-> Eyes-Defy)
python -m src.eyelid.three_countries       # 6.1, one model for Ghana, India and Italy; train on two, test on the third
python -m src.eyelid.few_local             # 6.1, how many labelled local photos a new country needs
python -m src.eyelid.hb_regression         # Stage 16, the Hb number inside each dataset
python -m src.eyelid.hb_cross              # Stage 17, the Hb number across datasets
python -m src.eyelid.hb_local              # Stage 18, a few local Hb values to correct it
python -m src.nails_cross                  # Stage 19, fingernails between Ghana and Moscow
python -m src.eyelid.metadata              # 6.8, Stage 20, age and sex next to the photo
python -m src.eyelid.quality               # 6.8, Stage 21, photo quality and glare
python -m src.eyelid.hb_tabpfn             # 6.8, Stage 22, TabPFN for the Hb number (needs the regressor weights)
python -m src.eyelid.auto_crop             # 6.8, Stage 23, DINOv2 crops the eyelid from the full Eyes-Defy photo
python -m src.ghana_link                   # 6.9, Stage 24, one Ghana child's eyelid, nail and palm (~35 min, TabPFN)
python -m src.ghana_checks                 # 6.10, Stage 25, fairness and shortcut checks on those children (~30 min)
python -m src.eyelid.finetune_vit --model dinov2   # 6.11, Stage 26a, fine-tuned DINOv2-small on CP-AnemiC (~25 min)
python -m src.eyelid.tabpfn_image          # 6.11, Stage 26b, TabPFN on color + DINOv2 / VisionFM features (~50 min)
python -m src.summary                      # reports/summary.md
python -m src.figures                      # reports/figures/replication.png, vit_epochs.png
```

Settings (seeds, cutoffs, hyperparameters) live in `configs/*.yaml`. Every run saves its metrics, config and git commit to `results/*.json`. Detailed reports: [summary](../reports/summary.md), [Replication A](../reports/replicate_cnn.md), [Replication B](../reports/replicate_vit.md), [color baselines](../reports/stage3_color.md), [DINOv2 probe](../reports/stage4_probe.md), [cross-dataset](../reports/stage5_cross_dataset.md), [survey baselines](../reports/six_question_baseline.md), [survey transfer](../reports/zimbabwe_transfer.md), [fusion simulation](../reports/fusion_simulation.md), [Stage 9 ceiling](../reports/stage9_ceiling.md), [Stage 10 populations](../reports/stage10_populations.md), [Stage 11 debiasing](../reports/stage11_debias.md), [clinical view](../reports/clinical_eyelid.md), [fingernails](../reports/stage12_nails.md), [Ghana palm and nails](../reports/stage13_ghana_sites.md), [TabPFN checks](../reports/tabpfn_checks.md), [TabPFN across datasets](../reports/tabpfn_transfer.md), [three countries](../reports/stage14_three_countries.md), [few local photos](../reports/stage15_few_local.md), [Hb number](../reports/stage16_hb_regression.md), [Hb across datasets](../reports/stage17_hb_cross.md), [Hb local correction](../reports/stage18_hb_local.md), [nails across sites](../reports/stage19_nails_cross.md), [age and sex](../reports/stage20_metadata.md), [photo quality](../reports/stage21_quality.md), [TabPFN for Hb](../reports/stage22_hb_tabpfn.md), [automatic crop](../reports/stage23_auto_crop.md), [eyelid + nail + palm](../reports/stage24_ghana_link.md), [cheating and fairness checks](../reports/stage25_ghana_checks.md), [DINOv2 next to the color numbers](../reports/stage26_tabpfn_image.md), [index: within vs across sites](../reports/README.md), [answers for the mentors](../reports/mentor_followup_eyelid.md).

## 11. Key files

| File | What it does |
|---|---|
| `src/eyelid/audit.py`, `audit_eyes_defy.py` | Image audits: duplicate photos, label checks against the papers |
| `src/eyelid/replicate_cnn.py`, `replicate_vit.py` | Replications A and B: paper's split vs no photo in both, best-epoch check |
| `src/eyelid/train_color.py`, `train_probe.py` | Color-statistics baselines, no-color control, DINOv2 probe |
| `src/eyelid/cross_dataset.py` | Train on one image dataset, test on the other |
| `src/eyelid/roi.py` | Reads the conjunctiva cut-outs (with an OpenCV fallback for Eyes-Defy's damaged masks, and white made transparent in the 31 masks that have no transparency) |
| `src/survey/build_dataset.py`, `audit.py` | DHS: verified variables -> clean table per country; audit and coding checks |
| `src/survey/train_baselines.py`, `transfer.py` | Survey baselines by cluster; transfer and recalibration |
| `src/fusion_sim.py` | Fusion simulation |
| `src/eyelid/ceiling.py`, `finetune_vit.py` | Part III: each population on its own, model ladder from the rule to TabPFN and fine-tuned ViT/VisionFM, learning curves |
| `src/eyelid/populations.py`, `debias.py`, `clinical.py` | Part III: population comparison and Italy batches; fairness metrics and debiasing; testing load at fixed sensitivity |
| `src/eyelid/visionfm.py` | Part III: frozen VisionFM external-eye features, loaded in PyTorch's safe weights-only mode |
| `src/nails.py` | Part III: fingernail photos under fixed lighting (Section 6.6) |
| `src/ghana_sites.py` | Part III: Ghana palm and fingernail photos, copies and rotations merged (Section 6.7) |
| `src/eyelid/hb_regression.py`, `hb_cross.py`, `hb_local.py`, `src/nails_cross.py` | Stages 16-19: the Hb number within and across datasets, local correction, nails across sites |
| `src/eyelid/metadata.py`, `quality.py` | Section 6.8: age and sex next to the photo; photo quality, glare and the retake gate |
| `src/eyelid/hb_tabpfn.py`, `auto_crop.py` | Section 6.8: TabPFN for the Hb number; DINOv2 crops the eyelid and scores its confidence |
| `src/ghana_link.py` | Section 6.9: links each Ghana child's eyelid, nail and palm photos by file number, tests the link, combines the sites |
| `src/ghana_checks.py` | Section 6.10: fairness, the no-color control, same-child mistakes and wrong matches on those children |
| `src/eyelid/tabpfn_image.py` | Section 6.11: TabPFN on the color numbers plus DINOv2 or VisionFM features (fine-tuned DINOv2: `finetune_vit.py --model dinov2`) |
| `docs/eyelid_followup.md` | The mentors' eyelid suggestions and a log of every follow-up step |
| `src/common/metrics.py`, `splits.py`, `evaluate.py` | Metrics, calibration, bootstrap CIs, grouped splits |
| `src/summary.py`, `src/figures.py` | Build `reports/summary.md` and the figures from `results/*.json` |
| `configs/*.yaml` | Every setting: seeds, cutoffs, hyperparameters, DHS variable codes |
| `tests/` | Metric, feature, split, label and pipeline tests (`python -m pytest -q`) |

## 12. Glossary

- **Leakage**: when the test set contains information the model saw in training (here, the same photo), so the test score overstates how the model does on new people.
- **AUROC**: the chance that a model scores a random anemic person higher than a random non-anemic one. 0.5 is a coin flip, 1.0 is perfect.
- **PR-AUC**: like AUROC but focused on the anemic class; its chance level equals the share of anemic people.
- **Sensitivity at 90% specificity**: the share of anemic people caught when only 10% of healthy people are flagged.
- **Recall at a 30% testing budget**: the share of all anemic women found if only the 30% with the highest predicted risk get a blood test. Random testing finds 30%.
- **Calibration**: whether predicted risks match reality (of women given 30%, are 30% anemic?). Slope 1 and intercept 0 are perfect.
- **Cluster**: a DHS sampling area (a village or neighborhood). Splitting by cluster keeps neighbors out of each other's test sets.
- **Bootstrap 95% CI**: we resample the test set 2000 times and report the range that holds the middle 95% of scores.
- **Seed**: the number that fixes the random split and training order, so a run can be repeated.
- **No-color control**: a model that sees only image size and cut-out shape. If it beats a coin flip, the photos carry a shortcut (copies, batches, cameras) the real model can use too.
- **Share tested to catch 90%**: rank everyone by score, test from the top, and stop once 90% of the anemic people are found. Testing in random order needs 90%; lower is better.

## 13. Status and next steps

| Step | Status |
|---|---|
| Audits of CP-AnemiC, Eyes-Defy and DHS | done |
| Replications A and B, with clean splits and the best-epoch check | done |
| Color and DINOv2 baselines on CP-AnemiC | done |
| Cross-dataset eyelid test | done |
| Survey model on Zimbabwe, transfer to Malawi and Zambia | done |
| Fusion simulation | done |
| Comparison with Chemhaka et al. [4] | done (survey side): [survey_analysis.md, Section 3.9](survey_analysis.md#39-comparison-with-chemhaka-et-al-1) |
| Part III: the mentors' eyelid advice (ceiling, populations, debiasing, clinical view) | done; answers in `reports/mentor_followup_eyelid.md` |
| Fingernails under fixed lighting (Section 6.6) | done |
| Fingernail color correction: white board, skin (Section 6.6) | done |
| Eye-pretrained model (VisionFM external eye, frozen and fine-tuned, Section 6.1) | done |
| Deeper eyelid fold, paired check (Section 6.1) | done: borderline lead in India |
| TabPFN, the model named at the mentor meeting (Section 6.1) | done; passes the shortcut checks (0.913 with hospitals held out) |
| Ghana palm and fingernail photos (Section 6.7) | done; paired with the eyelids in Section 6.9 |
| One model for three countries; a few local photos for a new one (Section 6.1) | done: fair, but no better than the rule outside Ghana |
| The Hb number within and across datasets, nails across sites (Stages 16-19) | done; see [`hb_experiments_explained.md`](hb_experiments_explained.md) |
| Age and sex next to the photo; photo quality and glare (Section 6.8) | done: no gain for yes/no; age + sex help the Hb number in adults |
| TabPFN for the Hb number; automatic eyelid crop (Section 6.8) | done: TabPFN closer only on Moscow nails; the crop nearly matches the hand mask in Italy |
| One Ghana child's eyelid, nail and palm together (Section 6.9) | done: probable link; weaker models gain, TabPFN +0.02 (CI crosses 0); pretend pairs overstate the gain 3x |
| Cheating and fairness checks on those children (Section 6.10) | done: fair by sex and age; eyelid cut-out shape is a shortcut (0.69) the color models don't use |
| Fine-tuned DINOv2; DINOv2 and VisionFM features next to the color numbers (Section 6.11) | done: fine-tuned 0.69; features cost TabPFN 0.01-0.02 |
| Catch rate by Hb severity; fingernail + skin (Sections 6.12, 6.13) | done: flat catch rate; no gain for the models |
| Full audit of the TabPFN eyelid result (Section 6.14) | done: no leak; drops on a differently processed batch |
| Anemia or photo handling? (Section 6.15) | done: the Ghana scores are partly a handling trace; India, Italy, Moscow pass |
| Taking the trace out; the trace in the Hb models (Section 6.16) | done: no clean Ghana number possible; the Ghana Hb results carry the trace |
| The same photo edits on every dataset; edited training copies (Section 6.17) | done: TabPFN fragile only on Ghana; copies cut the cost |
| Measuring the step at the cutoff; a planted trace in clean data (Section 6.18) | done: the step confirms Ghana; taking it out not trusted; the jump test is weak on small sets |
| Where in the photo the trace sits (Section 6.19) | done: all through the cut-out |
| TabPFN on Ghana with redness only; a model forced to read redness one way (Section 6.20) | done: no TabPFN input passes; the forced model matches the rule |
| One paper section on the trace and the seven checks (Sections 6.14-6.23) | drafted for the team: [`docs/paper_section_trace.md`](../docs/paper_section_trace.md) |
| The two newest checks on clean data and planted traces (Section 6.24) | done: neither works alone; with the jump test 12 of 24 plants caught |
| The edit test, the step and Hb inside the anemic group on planted traces (Section 6.25) | done: the step is the one useful check (0 of 9 clean flagged, 17 of 24 caught) |
| The step at other windows and on fewer people (Section 6.26) | done: never flags clean data; catches 8-17 of 24 by window, under half on 95 people |
| Hue and yellow-blue only; a model forced to read all three paleness cues (Section 6.27) | done: not weird; the forced model matches the rule on every site |

Next, with more time: (1) collect paired data, an eyelid photo and survey answers from the same women, to test fusion for real; (2) fix the camera gap with a color reference card or per-device calibration, then retest the learned eyelid models across datasets; (3) on the image side, prefer photos taken before the Hb result is known and stored without their label, and run the jump test (Section 6.15) on every new dataset.

## References

1. P. Appiahene, K. Chaturvedi, J. W. Asare, E. T. Donkoh, M. Prasad. CP-AnemiC: A conjunctival pallor dataset and benchmark for anemia detection in children. *Medicine in Novel Technology and Devices*, 2023. doi:10.1016/j.medntd.2023.100244
2. O. Ramos-Soto, J. Ramos-Frutos, E. Perez-Zarate, D. Oliva, S. J. Mousavirad, S. E. Balderas-Mata. Non-invasive anemia detection from conjunctiva and sclera images using vision transformer with attention map explainability. *Scientific Reports* 15, 44142, 2025. doi:10.1038/s41598-025-32343-w
3. R. Maglietta, M. E. Griseta, F. Clemente, A. Guarini, G. Dimauro. Eyes-defy-anemia dataset, described in: Advances in the automated diagnosis of anemia: a shared Eyes-defy-anemia dataset and a novel non-invasive system with machine learning.
4. Chemhaka et al. Socioeconomic and demographic factors associated with anaemia among women of reproductive age in Zimbabwe: a supervised machine learning approach. 2025. doi:10.1186/s12982-025-00524-7
5. The DHS Program. Demographic and Health Surveys: Zimbabwe 2015 (ZWIR72), Malawi 2024 (MWIR81), Zambia 2024 (ZMIR81), Individual Recode. ICF.
