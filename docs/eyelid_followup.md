# Eyelid follow-up to the mentor meeting

This is the working log for the eyelid side of the project after the mentor meeting. Notes from the meeting arrived on 2026-10-20.

- Part 1 lists what the mentors suggested for the eyelid models.
- Part 2 logs each step we ran: why we ran it, what we ran, and what came out.
- The answers for the mentors are in [`reports/mentor_followup_eyelid.md`](../reports/mentor_followup_eyelid.md).

The mentors also gave survey advice: dealing with missing values, wealth scaling across countries, training on two countries and testing on the third, and TabPFN for tables. That belongs to the survey part of the project and is **not** covered here.

## Part 1. What the mentors suggested for the eyelids

Paraphrased from the meeting, without names.

| # | Suggestion | What we do | Status |
|---|---|---|---|
| M1 | Exhaust each dataset before anything else. Use the biggest model you can and see whether it can overfit. If a complex model can't fit data that all comes from one distribution, the signal isn't there. Only then worry about transfer and bias. | Step 1 (Stage 9): model ladder, training vs held-out AUROC, learning curves | done |
| M2 | Train on each population separately and see how well that does. | Step 1: CP-AnemiC, India and Italy each on their own | done |
| M3 | Leakage must be prevented. Duplicate photos are fine as augmentation if they never reach the test set and don't hurt transfer. | Step 1: train with the duplicate copies kept inside the training fold, vs without them | done |
| M4 | When transfer fails, compare the populations to find out why (brightness, color, age, label balance). | Step 2 (Stage 10): population comparison and a "which country is this?" classifier | done |
| M5 | The country acts as a shortcut. Look at recent debiasing and fairness work: define parity metrics, then regularize the model so its score distribution doesn't depend on the population. | Step 3 (Stage 11): fairness metrics, reweighing, fairness-penalized model | done |
| M6 | Edit the images so they look more alike, for example by changing the brightness or shifting the color distributions. | Step 3: brightness and color normalization, color-jitter augmentation | done |
| M7 | Don't drop India from the data. Use fairness metrics instead. | Step 3: per-country and worst-country AUROC | done |
| M8 | Separate models per population are an acceptable fallback. Big models trained on diverse data can learn every population, as Google's skin model eventually did. | Step 3: per-country models vs one pooled model | done |
| M9 | More countries make the data more diverse, but each new country brings its own shortcut, so debiasing is still needed. | Step 7: data search, plus the write-up | fingernail set run as Stage 12 (Step 9): logistic regression 0.818, no shortcut |
| M10 | Look for vision models pretrained on eyelid images and reuse their pretraining. | Step 5: search, then ask Jaineel before downloading anything | done (Step 10): VisionFM probe 0.765 in Ghana children, above DINOv2 and the fine-tuned ViT, below color numbers (0.846). Step 24 (Stage 26): DINOv2 fine-tuned 0.690; DINOv2 or VisionFM features next to the color numbers cost TabPFN 0.01-0.02 |
| M11 | VLMs don't fit this problem, because the images come with no text or metadata. | Recorded, not pursued | done |
| M12 | Look for fingernail or palm datasets that include metadata (age, sex). | Step 7: data search | fingernail set run as Stage 12 (Step 9): logistic regression 0.818, no shortcut; Ghana palm and nails as Stage 13 (Step 13): palm 0.912, nails 0.798 |
| M13 | AUROC alone isn't enough. Use PR-AUC when the classes are imbalanced, and look at precision and recall at specific thresholds. The cost of a false positive vs a false negative has to come from clinicians, who might want recall near 1. Put that discussion in the paper. | Step 4: "share tested to catch X% of anemic people" table and PR curves | done |
| M14 | The mentors will email a list of models to try. | The email never came, so Step 12 runs the models named in the meeting | done (Step 12): TabPFN 0.919 in Ghana children, the best eyelid model; no gain in India or on nails |
| M15 | (2026-10-31) Split the experiments into within one site and across sites so they can be followed. | `reports/README.md`: two tables, across-site marked closed after M17 | done |
| M16 | (2026-10-31) Put a step in the pipeline that screens out bad-quality photos and crops the region. | Step 19 (Stage 21): quality numbers, glare removal, retake gate; Step 21 (Stage 23): DINOv2 crops the eyelid and scores its confidence | done: no gain from the quality filter; glare flags Italy's batch. Automatic crop on Eyes-Defy: Dice 0.75 Italy, 0.66 India; anemia close to the hand mask in Italy |
| M17 | (2026-11-03) Don't set the goal at transfer for the image data; focus on per-location models. Where does the metadata go into the model? | Step 18 (Stage 20): age and sex next to the photo, per location | done: no gain for yes/no; helps the Hb number in adults |
| M18 | (2026-11-03) Group nail and eyelid photos of similar Hb as if from the same person, and try that. | Step 22 (Stage 24): a third Ghana set links eyelid, nail and palm by file number; real children vs pretend ones | done: probable link; TabPFN 0.913 -> 0.931 (CI crosses 0), weaker models +0.06 to +0.09; pretend pairs overstate the gain 3x. Step 23 (Stage 25): fair by sex and age; eyelid cut-out shape is a shortcut (0.69) the color models don't use |

## Part 2. Step log

### Step 0: record the suggestions (done)
- **Why:** to keep a record of what was asked, so next week's answers can be checked against it.
- **What:** this file.

### Data problem found on the way: Italian masks and Italian batches (fixed / reported)
While running Step 2 we found two problems in Eyes-Defy Italy. Neither was reported before.

1. **31 mask files had no transparency.** In Italy folders 1-31, the conjunctiva cut-out sits on a pure-white
   (255, 255, 255) background with no alpha channel, while all other masks use a transparent background. Our region of
   interest is "the opaque pixels", so for these 31 photos we were measuring a mostly white frame.
   - **Fix:** `src/eyelid/roi.py` `read_rgba` now makes pure white transparent when a mask has no transparency at all.
     Test: `tests/test_eyelid.py::test_white_background_mask_becomes_transparent`.
   - CP-AnemiC is not affected: every one of its 710 images has transparency.
   - **Effect on earlier results:** we reran Stage 5, the fusion simulation and the Eyes-Defy DINOv2 cache. The
     conclusions held. Redness rule CP-AnemiC -> Eyes-Defy: 0.808 -> 0.835 (Italy 0.935 -> 0.924, India unchanged
     at 0.671). Learned models across datasets: 0.25-0.58 -> 0.32-0.62.
2. **Italy is two batches, and almost all Italian anemia is in the first one.** Folders 1-31 (photos named `N.jpg`) are
   21/31 anemic. Folders 32-123 (photos named `T_*`) are 2/91 anemic.
   - Non-anemic people in the early batch already look paler (a* 32.9 vs 40.1). The batch alone predicts Italian
     anemia with AUROC 0.91, and inside the early batch the redness rule drops to about 0.75 (n = 31).
   - **Meaning:** the "redness rule works great in Italy (0.93)" result is mostly the batch, not pallor. From now on,
     Italy is also reported on the early batch alone. Details: `reports/stage10_populations.md`.

### Data problem 2: near-duplicates still leak in CP-AnemiC's "distinct photos" (avoided)
- **What we saw:** the first Stage 9 run used all 476 distinct CP-AnemiC photos, and gradient boosting scored 0.868.
  But on that subset a random forest that **never sees color** (only image size and cut-out shape) still scores 0.60
  (Stage 3). That means some re-cropped copies our duplicate detector missed sit on both sides of the split.
- **What we did:** Stage 9 now uses the 388 photos with no copy (the no-color control is 0.537 there, near chance),
  the same subset as Stages 3-5. The no-color control is now a row for every population, so any remaining leak shows up.

### Step 1 (Stage 9): how far can each population be fit on its own? (M1, M2, M3)
- **Why:** the mentors said to exhaust each dataset first: can a big model overfit, and is held-out performance still
  rising with more photos?
- **Ran:** `python -m src.eyelid.ceiling` and `python -m src.eyelid.finetune_vit`. Settings in `configs/ceiling.yaml`.
  Report: `reports/stage9_ceiling.md`.
- **Setup:**
  - Populations: CP-AnemiC (388, Ghana children), India (95), Italy (122) and Eyes-Defy pooled (217).
  - Model ladder: redness rule -> logistic regression -> random forest -> gradient boosting -> DINOv2 probe ->
    fine-tuned ViT-B/16.
  - For each model: training AUROC next to held-out AUROC (5x5 CV by photo), plus learning curves at 25-100% of
    each training fold.
- **Results (held-out AUROC [95% CI]):**

| Population | Redness rule | Best color model | DINOv2 probe | No-color control | Can the models overfit? | More photos would help? |
|---|---|---|---|---|---|---|
| CP-AnemiC (Ghana) | 0.650 | **gradient boosting 0.846 [0.807, 0.882]** | 0.672 | 0.537 (clean) | yes, training AUROC 1.00 | **yes**: gradient boosting 0.72 at 78 photos -> 0.85 at 310, random forest 0.71 -> 0.80 |
| India | 0.671 | random forest 0.673 [0.542, 0.791] | 0.658 | 0.548 | yes, training 0.95-1.00 | can't tell: too few non-anemic photos (27) for a curve |
| Italy | 0.924 | logistic regression 0.920 | 0.879 | **0.751** (batch) | yes | mostly batch, see Step 2 |
| Eyes-Defy pooled | 0.835 | random forest 0.892 | 0.868 | **0.742** (country/batch) | yes | **flat**: 0.86-0.89 from 43 photos up, so the country shortcut is learned from a handful of photos |

  - **Mask region (India, within-country):** the forniceal region (the deeper fold of the eyelid) beats the palpebral
    region we used: redness rule 0.755 vs 0.671, logistic regression 0.739 vs 0.612. Gray-world lowers almost
    everything, as in Stage 3.
  - **Duplicate copies as augmentation (M3):** training with all 566 rows instead of one per photo, scored on the
    photos with no copy: random forest 0.824 -> 0.831, logistic regression 0.680 -> 0.662, DINOv2 0.680 -> 0.675. **No
    real gain.** Copies are harmless in training, as long as no copy of a test photo is there, but they don't help.
  - **Fine-tuned ViT-B/16 (1 seed, 30 epochs, flips plus brightness/contrast jitter):** training AUROC 1.00 everywhere.
    Held out: CP-AnemiC 0.715 [0.661, 0.765], India 0.654 [0.522, 0.783], Italy 0.919 [0.830, 0.980], pooled 0.892
    [0.848, 0.930]. Without jitter, pooled is 0.898 [0.853, 0.937], so the jitter makes no difference. On CP-AnemiC the
    ViT is clearly worse than gradient boosting on 29 color numbers (CIs don't overlap). It took about 2 h on an M1.
- **Answer to M1:**
  - On CP-AnemiC there is a real color signal. A flexible model fits it, held-out AUROC reaches 0.85, and it is still
    rising, so more Ghana photos would likely help.
  - In India nothing beats the untrained redness rule (about 0.67): the models memorize the 76 training photos
    without generalizing.
  - Italy and pooled Eyes-Defy can't be judged on their own scores, because even the no-color control gets 0.74-0.75.

### Step 2 (Stage 10): why do the populations differ? (M4)
- **Why:** the mentors said that when transfer fails, compare the populations.
- **Ran:** `python -m src.eyelid.populations`. Settings in `configs/populations.yaml`. Report:
  `reports/stage10_populations.md`.
- **Results:**
  - **The population is obvious from the pixels.** A classifier on the same 29 color numbers tells India from Italy
    at AUROC 0.998, and still 0.999 among non-anemic people only. Ghana children vs Eyes-Defy adults: 0.989 (color),
    1.000 (DINOv2). Anemia within a population is much harder: 0.61-0.68 in Ghana and India.
  - **Between-population color gaps are bigger than anemia gaps.** In a*, anemic minus non-anemic is -3.5 (Ghana)
    and -2.8 (India). Non-anemic Ghana children minus non-anemic Italians is -12.0; non-anemic India minus Italy is
    -2.5. Brightness (L*) differs by 7-17 points between populations.
  - **Who is in each set:**
    - Ghana: children, average age 2-3 years, anemic = Hb < 11.
    - India: average age about 33, 72% anemic.
    - Italy: average age about 49, 19% anemic, and anemic Italians are older (65 vs 46).
  - **Italy batches:** see the data-problem entry above. The batch alone gives AUROC 0.91.
- **Answer to M4:** transfer fails because each dataset has its own camera, lighting and age group, and because
  prevalence differs, so any model can score well by recognizing the dataset or batch instead of pallor.

### Step 3 (Stage 11): debiasing the India/Italy shortcut (M5, M6, M7, M8)
- **Why:** the mentors suggested fairness metrics and regularization, editing images to look more alike, keeping
  India, and per-population models as a fallback.
- **Ran:** `python -m src.eyelid.debias`. Settings in `configs/debias.yaml`. Report: `reports/stage11_debias.md`.
- **Fairness metrics, fixed before running:**
  - AUROC within India and within Italy;
  - Italy early batch alone (the Italy check the batch can't pass);
  - the worse of India and Italy ("worst-country AUROC");
  - the rank gap between countries at the same anemia status;
  - the TPR and FPR gaps at the threshold that catches 90% of anemic people.
- **Methods tried:**
  - gray-world;
  - brightness scaling;
  - per-country standardization;
  - brightness/contrast jitter;
  - reweighing (Kamiran and Calders);
  - a fairness-penalized logistic regression with lambda 1, 10 and 100;
  - one model per country.
- **Results:**

| Method | Pooled AUROC | India | Italy early batch | Rank gap, non-anemic | FPR gap | Share tested for 90% sensitivity |
|---|---|---|---|---|---|---|
| Redness rule | 0.835 | 0.671 | 0.752 | 0.19 | 0.39 | 0.63 |
| Random forest (no debiasing) | 0.890 | 0.687 | 0.752 | 0.39 | 0.75 | 0.53 |
| Random forest, brightness scaled | 0.897 | **0.739** | 0.771 | 0.37 | 0.74 | 0.54 |
| Fairness penalty, lambda=100 | 0.756 | 0.675 | 0.667 | **0.10** | **0.11** | 0.76 |
| Per-country standardized, logistic regression | 0.720 | 0.621 | 0.638 | **0.05** | **0.04** | 0.86 |
| One model per country, random forest | 0.883 | 0.676 | 0.710 | 0.41 | 0.91 | 0.54 |

- **Answer to M5-M8:**
  - **The fairness methods do what they claim.** The penalty and per-country standardization shrink the country gaps
    from about 0.4 to about 0.05-0.10 in rank, and the FPR gap from 0.75 to about 0.1.
  - **But they don't make the model better inside a country.** India stays at 0.57-0.74 and the Italy early batch at
    0.52-0.77 (CIs overlap everywhere), while pooled AUROC drops and more people have to be tested. Taking the shortcut
    away doesn't add pallor signal that isn't there.
  - **Brightness scaling** gives the best within-country numbers (India 0.739) at no pooled cost, but the gain is
    inside the CI.
  - **Separate per-country models (M8)** are no better than one pooled model within each country.
  - **Transfer to CP-AnemiC:** no debiasing method beats the untrained redness rule (0.650). The best trained model is
    the random forest with jitter, 0.606.

### Step 4: what the models would mean in a clinic (M13)
- **Why:** the mentors said AUROC alone isn't enough. They asked for PR-AUC, precision and recall at thresholds, and the
  cost of a miss vs an unneeded test, which clinicians have to set.
- **Ran:** `python -m src.eyelid.clinical`. Settings in `configs/clinical.yaml`. Report: `reports/clinical_eyelid.md`,
  figure `reports/figures/clinical_pr_curves.png`. New metrics in `src/common/metrics.py`:
  `share_tested_at_sensitivity` and `precision_at_sensitivity` (test:
  `tests/test_metrics.py::test_share_tested_and_precision_at_sensitivity`).
- **Setup:**
  - Stage 9's held-out scores.
  - For each population: what share of everyone has to be tested to catch 80, 90, 95 or 100% of the anemic people,
    and what share of those tested are anemic.
  - Testing in random order needs 90% of people to catch 90%.
- **Results:**

| Population (anemic) | Model | Tested to catch 90% | Anemic among tested | Tested to catch 100% | PR-AUC |
|---|---|---|---|---|---|
| CP-AnemiC (42.5%) | redness rule | 0.807 [0.760, 0.897] | 0.476 | 1.000 | 0.555 |
| | gradient boosting | **0.644 [0.552, 0.711]** | 0.596 | 0.979 | 0.780 |
| | fine-tuned ViT | 0.776 [0.665, 0.838] | 0.495 | 0.979 | 0.637 |
| India (71.6%) | redness rule | 0.874 [0.800, 0.926] | 0.759 | 0.947 | 0.846 |
| | random forest | 0.832 [0.758, 0.916] | 0.797 | 1.000 | 0.840 |
| Italy early batch (67.7%, n = 31) | redness rule | 0.871 [0.677, 0.968] | 0.778 | 0.871 | 0.810 |
| | random forest | 0.839 [0.677, 1.000] | 0.731 | 1.000 | 0.800 |

- **Answer to M13:**
  - In Ghana children the best model saves about a quarter of blood tests at 90% sensitivity.
  - At recall near 1, every model tests 96-100% of people, so there's no saving.
  - India and the Italy early batch are close to random.
  - So an eyelid photo can prioritize who to test, but it can't rule anyone out. The clinical operating point is a
    question for the mentors and for clinicians.

### Step 5: eyelid-pretrained models (M10)
- **Why:** the mentors suggested reusing a model that was already pretrained on eyelid images.
- **What we searched:** Hugging Face, GitHub and papers, for "conjunctiva", "eyelid", "anemia" and "external eye"
  checkpoints. Nothing was downloaded.
- **Found:**

| Model | What it is | License, access | Verdict |
|---|---|---|---|
| `dawahealth/anemia_screeniing` (Hugging Face) | an anemia classifier trained on 864 conjunctiva images from Ghana, Italy and India | Apache-2.0, open | **rejected**: those are almost certainly CP-AnemiC and Eyes-Defy, so it has already seen our test photos, and its own validation accuracy is 57.7% |
| VisionFM "External Eye" encoder (`github.com/ABILab-CUHK/VisionFM`) | an ophthalmic foundation model; one of its encoders is pretrained on external-eye photos | research use only, Google Drive download, pretraining images not described | **the only candidate**; waiting for Jaineel's go-ahead before downloading |

- **Answer to M10:** no public model is pretrained on conjunctiva photos that we could use without leakage. The closest
  is VisionFM's external-eye encoder. Given Step 1 (a fine-tuned ViT already reaches training AUROC 1.00 and does
  worse than gradient boosting on color numbers), a better starting point is unlikely to fix what is limiting us, which
  is the data rather than the model. It is still worth one run if Jaineel approves the download.

### Step 6: write-up for the mentors
- `reports/mentor_followup_eyelid.md`: one section per suggestion, with what we did, the numbers and a plain answer,
  plus our questions for the mentors.
- docs/image_analysis.md Part III (Section 6) summarizes Stages 9-11 and the clinical view.

### Step 7: more data (M9, M12)
- **Why:** the mentors suggested more countries (each with its own shortcut) and fingernail or palm datasets with
  age and sex.
- **What we searched:** Mendeley Data, IEEE DataPort, Zenodo, figshare, Kaggle and papers that release data. Nothing
  was downloaded.
- **Found:**

| Dataset | Body site | People | Where | Labels and metadata | Access | Fit for us |
|---|---|---|---|---|---|---|
| Yakimov et al. 2024, *Scientific Data*; figshare `10.6084/m9.figshare.c.6760179` | skin and fingernails, one photo each | 250 adults, 18-95, about half women | Moscow, Russia, one hospital | venous Hb per patient (69/250 below 12 g/dL); nail and skin boxes. **Age and sex are not in the per-patient file** | open; article CC BY-NC-ND | **Best fit for M12.** New country and adults, fixed lighting box. Needs one adult cutoff (no sex column), and skin tones are mostly light (Fitzpatrick I-III) |
| Girija, Kaur, Sekhar 2026, IEEE DataPort `10.21227/n7km-nr64` | conjunctiva (both eyes), palms, up to 10 nail beds | 1,485 blood-camp volunteers | Faridabad, India | lab Hb 6.0-18.7; WHO < 12: 166 anemic. **No age or sex** | IEEE DataPort login, 1.0 GB, license not stated | **Biggest conjunctiva set by far** and a second Indian site. Blood-camp volunteers, 11% anemic. Needs one adult cutoff |
| Asare, Appiahene, Donkoh 2022, Mendeley `10.17632/ccr8cm22vz.1` (palm) and `10.17632/2xx4j3kjg2.1` (fingernails) | palms; fingernails | 710 images each, children under 6 | 10 hospitals in Ghana | lab Hb, age, sex | open, CC BY 4.0 | Same authors and same 710 count as CP-AnemiC, so very likely **the same children**. No new population, but if the IDs link, it shows whether palm or nails carry more signal than the eyelid in the same children |
| Suner et al. 2021, *PLoS ONE*; Zenodo `10.5281/zenodo.4926651` | conjunctiva | 344 emergency-department adults, 19-96 | Providence, USA | lab Hb 4.7-19.6; the paper reports age, sex and a skin-tone score | open, but only two CSV files (270 kB), no photos | Photos aren't shared. If the CSVs hold color values, they could test the redness rule on a fourth population |
| Valles-Coral et al. 2025 | fingertip and palm videos, nail photos | 909 records, young adults | Peru | Hb, age, sex | **not released yet** | watch for release |

  Also checked: the "710-image online dataset" in a 2025 Korean journal paper is CP-AnemiC again.
- **Our pick, if Jaineel approves:** (1) Yakimov fingernails, for a new country and body site with open access;
  (2) the Indian IEEE DataPort set, for a large third conjunctiva source; (3) the Ghana palm and nail sets, only if
  their IDs match CP-AnemiC's. Each would need a duplicate audit and a no-color control first, as in Steps 1-3.

### Step 8: downloads after Jaineel's go-ahead (2026-10-23, in progress)
- **Why:** Jaineel approved the VisionFM external-eye encoder (M10) and the first-choice dataset (M12).
- **Yakimov fingernails:** downloaded from figshare (`data.zip`, 91.6 MB, 253 files including `photo/*.jpg`; figshare
  lists the dataset as CC0) to `data/raw/yakimov_nails/data.zip`. Claude's permission check blocked unzipping it
  (medical photos), so Jaineel unzipped it. The per-patient file has no sex column (Step 7), so Jaineel picks one adult
  cutoff before any labels are made.
- **What the files hold** (inspected 2026-10-23, `metadata.csv` + `photo/`):
  - Columns: `PATIENT_ID`, `MEASUREMENT_DATE`, `HB_LEVEL_GperL`, `NAIL_BOUNDING_BOXES`, `SKIN_BOUNDING_BOXES`. **No sex
    or age column**, confirmed.
  - 250 rows, one per patient, each with one photo `photo/<PATIENT_ID>.jpg`. One extra photo (`185.jpg`) has no row and
    will be skipped.
  - Hb is in **g/L**, not g/dL: 44-169, median 131.5, none missing. Below 120 g/L: 69 people; below 130 g/L: 118.
  - Every photo has 3 nail boxes and 3 skin boxes.
  - `MEASUREMENT_DATE` is hashed but has only **20 distinct values**, so it works as a photo-session ID. After the Italy
    batch problem, the first check will be whether the session alone predicts anemia, and the CV will also hold out
    whole sessions.
- **VisionFM external-eye encoder:** `VFM_External_weights.pth`, 1.5 GB, Google Drive link from the VisionFM README,
  research use only. Claude's permission check blocked downloading the weights file, so Jaineel downloads it to
  `data/weights/visionfm/` (gitignored). It is a pickle file, so it will be loaded with `torch.load(...,
  weights_only=True)`.
- **Indian IEEE DataPort set:** needs Jaineel's IEEE login; not downloaded.
- **Boxes are [row1, col1, row2, col2].** Read as x/y they fall off the 800x600 photos; drawn as rows/columns they
  sit on the nails (checked by eye on photo 1). The photos have no rotation flag.
- **Still waiting:** the VisionFM weights (the first download attempt didn't produce the file).

### Step 9 (Stage 12): fingernail photos under fixed lighting (M9, M12)
- **Why:** our eyelid photos come from different cameras, lighting and batches, and the models keep learning those
  instead of pallor. A set photographed in one fixed light box tests what a color signal looks like without that
  problem, in a new country and body site.
- **Plan approved by Jaineel (2026-10-23):** cutoff Hb < 12.0 g/dL (120 g/L) for everyone, since there is no sex
  column; the same 29 color numbers from the 3 nail boxes; the rule, logistic regression, random forest, gradient
  boosting, a dummy and a no-color control (nail box sizes only); 5x5 CV by patient plus leave one session out; a
  session-only model to check for a batch shortcut.
- **Ran:** `python -m src.nails` at commit `c2e8f21`. Settings in `configs/nails.yaml`. Report:
  `reports/stage12_nails.md`. Tests: `tests/test_nails.py` (box order, cutoff).
- **Results** (69 of 250 anemic):

| Model | 5x5 CV by patient | Leave one session out | Share tested to catch 90% (CV) |
|---|---|---|---|
| Dummy | 0.465 | 0.362 | 1.000 |
| Rule: less red = anemic | 0.703 [0.632, 0.770] | 0.703 | 0.732 |
| Logistic regression | **0.818 [0.755, 0.872]** | **0.815 [0.752, 0.871]** | 0.608 |
| Random forest | 0.809 [0.746, 0.865] | 0.802 | **0.576 [0.484, 0.684]** |
| Gradient boosting | 0.791 [0.730, 0.848] | 0.795 | 0.612 |
| No-color control (box sizes) | 0.492 [0.406, 0.574] | 0.491 | 0.948 |
| Session only | 0.438 [0.350, 0.528] | - | 0.968 |

- **What it means:**
  - **A real color signal and no shortcut.** The no-color control and the session-only model sit at chance, and the
    scores hold on photo sessions the model never saw.
  - **Simple is enough.** Logistic regression is the best model, and gradient boosting fits training perfectly
    (1.00) but scores lower.
  - **The learning curve is flat.** Logistic regression scores 0.811 with 50 training photos and 0.818 with 200.
    Under fixed lighting these color numbers reach their limit fast; more photos of the same kind won't add much.
  - **The untrained rule works better here (0.70) than on the eyelid in Ghana (0.65) or India (0.67)**, which fits
    the idea that controlled lighting helps the raw color signal.
  - **Clinic view:** catching 90% of anemic people means testing 58-61% of everyone, against 90% at random.
- **Caveats:** one cutoff for both sexes, so some anemic men count as healthy; mostly light skin (Fitzpatrick I-III);
  one hospital. A model trained on nails can't be applied to eyelids, so this is a comparison of conditions, not a
  transfer test.

### Step 10: the eye-pretrained model, VisionFM (M10)
- **Why:** the mentors suggested starting from a model already pretrained on eye images. VisionFM's external-eye
  encoder was the only candidate that hasn't seen our datasets (Step 5).
- **Download:** Jaineel downloaded `VFM_External_weights.pth` (1.4 GB) on 2026-10-23 to `data/weights/visionfm/`
  (gitignored). It is a ViT-B/16 pretrained with iBOT for 400 epochs; we use the teacher weights, as VisionFM's own
  feature extraction does.
- **Loading safely:** the file is a pickle. We load it with `torch.load(weights_only=True)`, which builds only
  tensors, and allow just three harmless extra types the file stores (its training settings, `argparse.Namespace`,
  and two numpy scalar types). We never use the unsafe loader. All 85.8M weights load strictly into the standard
  `timm` ViT-B/16. Test: `tests/test_visionfm.py`.
- **What we did:** frozen features (the CLS token and the mean patch token), with the same logistic-regression probe
  as DINOv2, as one more rung of the Step 1 ladder. Inputs are prepared like DINOv2's but normalized with VisionFM's
  own external-eye statistics. Code: `src/eyelid/visionfm.py`; settings: `configs/ceiling.yaml` (`visionfm`).
- **Ran:** `python -m src.eyelid.ceiling` at commit `6334202` (results recorded clean). Report:
  `reports/stage9_ceiling.md`.
- **Results** (held-out AUROC, 5x5 CV by photo):

| Population | Rule | Best color model | DINOv2 probe | Fine-tuned ViT | **VisionFM probe** |
|---|---|---|---|---|---|
| Ghana children (388) | 0.650 | gradient boosting **0.846** [0.807, 0.882] | 0.672 [0.616, 0.723] | 0.715 [0.661, 0.765] | **0.765 [0.716, 0.815]** |
| India (95) | **0.671** [0.552, 0.787] | random forest 0.673 | 0.658 | 0.654 | 0.585 [0.452, 0.722] |
| Italy (122) | 0.924 | logistic regression 0.920 | 0.879 | 0.919 | 0.927 [0.838, 0.986] |
| Italy + India pooled (217) | 0.835 | random forest 0.892 | 0.868 | 0.892 | 0.872 [0.823, 0.916] |

- **What it means:**
  - **Eye pretraining helps compared with general image models.** In Ghana children VisionFM beats both the DINOv2
    probe (+0.09) and the ViT we fine-tuned ourselves (+0.05), without any fine-tuning.
  - **But 29 color numbers still win** (0.846 vs 0.765), and VisionFM's learning curve rises more slowly (0.719 with 78
    training photos, 0.765 with 310).
  - **India doesn't improve** (0.585, below the untrained rule's 0.671). Italy and pooled are again at the level the
    batch and country shortcuts allow.
  - **Clinic view** (`python -m src.eyelid.clinical`, `reports/clinical_eyelid.md`): to catch 90% of anemic Ghana
    children, VisionFM sends 74% [66%, 84%] of children for a blood test, vs 64% for gradient boosting, 78% for the
    fine-tuned ViT and 81% for the rule (random testing: 90%). PR-AUC 0.693 vs 0.780 for gradient boosting.
  - **Answer to M10:** a better starting model narrows the gap but doesn't close it. That fits Step 1: the limit is the
    data (photo conditions and sample size), not the model.

### Step 11: three follow-ups approved by Jaineel (2026-10-24)

Jaineel approved all three: (a) correct the nail colors, (b) fine-tune VisionFM, (c) check the forniceal lead in India.

#### 11a (Stage 12b): correcting the nail colors (M6 on the fingernail set)
- **Why:** each nail photo has a white board behind the hand, and `metadata.csv` also has `SKIN_BOUNDING_BOXES` (same
  [row1, col1, row2, col2] order as the nail boxes; checked by drawing them on photos from three sessions: they sit on
  the finger just behind each nail). So we can cancel lighting with a real white reference, or skin tone with the
  person's own skin.
- **What we did:** in `src/nails.py`, three new inputs for the rule and the color models, on the same splits:
  white-balanced nails (each photo divided by the median of its bright, colorless pixels: HSV value > 0.5, saturation
  < 0.15, which is 54-74% of a photo and almost all white board), nail minus skin (29 numbers each), and skin only.
  Each is compared with the nails as photographed by a paired bootstrap of the AUROC change (`auroc_change` in
  `src/common/evaluate.py`, 2000 resamples). Test: `tests/test_nails.py` (the board becomes white).
- **Ran:** `python -m src.nails` at commit `54e965f` (results recorded clean, about 10 minutes). Report:
  `reports/stage12_nails.md`, section "Stage 12b".
- **Results** (held-out AUROC, 5x5 CV by patient; paired change vs as photographed):

| Input | Rule | Logistic regression | Random forest | Gradient boosting |
|---|---|---|---|---|
| As photographed | 0.703 | 0.818 | 0.809 | 0.791 |
| White-balanced | 0.727 (+0.025 [0.002, 0.049]) | 0.820 (+0.002 [-0.025, 0.027]) | 0.825 (+0.016 [-0.017, 0.050]) | 0.814 (+0.023 [-0.016, 0.065]) |
| Nail minus skin | 0.413 (-0.290 [-0.372, -0.207]) | 0.705 (-0.113 [-0.188, -0.043]) | 0.509 (-0.301 [-0.389, -0.216]) | 0.485 (-0.306 [-0.392, -0.220]) |
| Skin only | 0.730 (+0.027 [-0.052, 0.102]) | 0.763 (-0.055 [-0.116, 0.006]) | 0.728 (-0.081 [-0.149, -0.008]) | 0.732 (-0.059 [-0.128, 0.021]) |

- **What it means:** the white board helps a little (clearly for the rule, within noise for the models; on held-out
  sessions random forest reaches 0.834, +0.032 [-0.005, 0.068]). Subtracting skin backfires because the skin pales
  with anemia too. A color reference only helps if it doesn't share the signal.

#### 11b: fine-tuning VisionFM (M10)
- **Why:** frozen VisionFM (Step 10) beat the general image models; fine-tuning all of it might close the gap to the
  color numbers.
- **What we did:** `python -m src.eyelid.finetune_vit --model visionfm`: the same recipe as our ViT (30 epochs, lr
  1e-5, NAdam, batch 8, flips plus brightness/contrast jitter, 5 folds, 1 seed); only the starting weights and the
  input normalization (VisionFM's own) differ. CP-AnemiC only. Run at commit `952ef2d` (results recorded clean), in a
  separate git worktree so other edits couldn't mark it dirty.
- **Result:** 0.785 [0.739, 0.829] held out; training AUROC 1.00 (it memorizes). Frozen VisionFM 0.765, our ViT
  0.715, gradient boosting 0.846. Clinic view: tests 72.9% to catch 90%, PR-AUC 0.729 (our ViT: 77.6%).
- **What it means:** fine-tuning adds a little, within the range of frozen. Still below the color numbers.

#### 11c: the forniceal lead in India, checked properly
- **Why:** Step 1 found the deeper fold scored higher in India, but as two separate numbers with overlapping ranges.
- **What we did:** a paired bootstrap of the AUROC change, forniceal (or both regions) minus palpebral, on the same
  resampled people (`auroc_change`, 2000 resamples), added to the region table of `python -m src.eyelid.ceiling`.
  Results recorded clean at `da77a3c`. Test: `tests/test_metrics.py::test_auroc_change_is_paired`.
- **Result (India, no gray-world):**

| Model | Palpebral | Forniceal (change) | Both regions (change) |
|---|---|---|---|
| Rule | 0.671 | 0.755 (+0.084 [+0.001, +0.175]) | 0.746 (+0.075 [+0.022, +0.138]) |
| Logistic regression | 0.612 | 0.739 (+0.127 [+0.029, +0.228]) | 0.729 (+0.117 [+0.037, +0.203]) |
| Random forest | 0.673 | 0.639 (-0.034 [-0.147, +0.074]) | 0.709 (+0.035 [-0.055, +0.135]) |

- Italy: no change for any model without gray-world.
- **What it means:** real for the rule and logistic regression, but borderline (95 photos, many comparisons, lower
  ends near 0). Confirm on new Indian photos before relying on it.

### Step 12: the models named at the meeting (M14)
- **Why:** the mentors' email with a model list never came. From the meeting itself: vision models trained on eyelid
  images (VisionFM, Steps 10 and 11b), the biggest model we can run (ViT, Step 1), and tabular foundation models such
  as TabPFN, used directly or with an embedding plus a simple classifier. TabPFN was the one not yet run.
- **What we did:** with Jaineel's go-ahead (2026-10-24), installed `tabpfn==9.2.0` (Apache-2.0 code) and downloaded
  the TabPFN v2 classifier weights from Hugging Face `Prior-Labs/TabPFN-v2-clf` into `data/weights/tabpfn/` (29 MB,
  open download). The newer versions (2.5 and up) need a license sign-up in the browser, so we didn't use them. The
  checkpoint loads in PyTorch's tensors-only mode. Added as one more color-number rung (`tabpfn` in
  `src/eyelid/ceiling.py`, `configs/ceiling.yaml`, `configs/clinical.yaml`), so it also runs in the learning curves,
  the nails stage and the clinic view. Commit `acbc78a`; reruns recorded clean at `acbc78a` (Stage 9), `a3370f4`
  (nails) and `b4ae591` (clinic view).
- **Results** (held-out AUROC, 5x5 CV):

| Data | Rule | Best before | TabPFN | TabPFN training AUROC |
|---|---|---|---|---|
| CP-AnemiC (388) | 0.650 | gradient boosting 0.846 | **0.919 [0.893, 0.945]** | 1.000 |
| India (95) | 0.671 | random forest 0.673 | 0.648 [0.514, 0.766] | 0.937 |
| Italy (122) | 0.924 | logistic regression 0.920 | 0.909 [0.811, 0.975] | 0.993 |
| Italy + India pooled (217) | 0.835 | random forest 0.892 | 0.887 [0.840, 0.931] | 0.983 |
| Fingernails (250) | 0.703 | logistic regression 0.818 | 0.823 [0.764, 0.876]; 0.823 on held-out sessions | 0.904 |

- **Learning curve, CP-AnemiC:** 0.719, 0.804, 0.896, 0.919 with 78, 155, 233, 310 training photos: still rising.
- **Clinic view, CP-AnemiC:** tests 50.0% [44.3%, 57.0%] to catch 90% (gradient boosting 64.4%), 76.8% of those tested
  are anemic, PR-AUC 0.874. To catch everyone: 82.7%.
- **What it means:** the best eyelid model so far, in Ghana only. India stays at the rule's level.
- **Shortcut checks:** see Step 14.

### Step 13 (Stage 13): Ghana palm and fingernail photos (M9, M12)
- **Why:** the mentors suggested palm or fingernail sets; Asare et al. 2022 (Mendeley 10.17632/ccr8cm22vz.1 and
  10.17632/2xx4j3kjg2.1, CC BY 4.0) come from the CP-AnemiC group, in Ghanaian children. Jaineel downloaded both on
  2026-10-24 and said to place them as I saw fit: `data/raw/ghana_palm/` and `data/raw/ghana_nails/`, each with its
  original `.rar` and the unpacked folder.
- **What's in the files** (inspected before any code): 4,260 PNGs per set, no spreadsheet. Names like
  `AnemicP-010 (3).png` carry the label and a copy number (with typos: `Anrmic`, `Anmeic`). Each photo is stored 6
  times (copy 2 identical, 3-4 rotated 270 degrees, 5-6 rotated 180) or 12 times. Palm: square patches of palm skin,
  fully opaque. Nails: nail-bed cut-outs on a transparent background. No Hb, age, sex or hospital; the names don't
  match the eyelid sheet's `Image_001` IDs, so nothing links a child across body sites.
- **What we did:** `src/ghana_sites.py`, `configs/ghana_sites.yaml`. One row per photo: a rotation-aware hash merges
  copies and rotations, then near-copies by the CP-AnemiC audit's rule (dHash within 20 bits, size within 5%);
  photos under both labels dropped. Label = the file name's. The 29 color numbers (palm: every pixel; nails: opaque
  pixels), the rule, dummy, logistic regression, random forest, gradient boosting, TabPFN, a no-color control (image
  size and cut-out shape) and a naming-style-only model (`p`, `pa` and `none` in palm; `fn` and `fin` in nails),
  5x5 CV by photo, plus AUROC re-scored inside the main naming style and learning curves. Tests:
  `tests/test_ghana_sites.py` (label and style parsing with the typos; rotated copies share a key, a mirror image
  doesn't). Run at commit `bca52df` (results recorded clean). Report: `reports/stage13_ghana_sites.md`.
- **Audit:** palm 516 exact photos -> 515 after 1 near-copy link, 11 photos under several names, 1 with both labels
  dropped: **514 kept** (297 anemic). Nails 532 -> 526 after 6 links, 21 under several names, none conflicting:
  **526 kept** (307 anemic).
- **Results** (held-out AUROC):

| Model | Palm | Fingernails |
|---|---|---|
| Rule | 0.620 [0.569, 0.666] | 0.497 [0.448, 0.546] |
| Logistic regression | 0.703 | 0.648 |
| Random forest | 0.815 | 0.711 |
| Gradient boosting | 0.855 [0.820, 0.887] | 0.682 [0.635, 0.727] |
| TabPFN | **0.912 [0.886, 0.935]** | **0.798 [0.757, 0.836]** |
| No-color control | 0.454 [0.405, 0.503] | 0.566 [0.517, 0.618] |
| Naming style only | 0.497 [0.448, 0.547] | 0.431 [0.382, 0.480] |
| TabPFN inside the main style | 0.900 [0.869, 0.929] | 0.804 [0.765, 0.842] |
| TabPFN, share tested to catch 90% | 62.5% [58.6%, 66.5%] | 74.9% [70.0%, 78.3%] |

- **What it means:** the palm carries as much signal as the eyelid (0.912 vs 0.919, both TabPFN) with no shortcut
  found; nails less, and the untrained rule fails there. Combining sites per child would need a linking sheet from
  the authors.

### Step 14: shortcut checks for TabPFN (follow-up to Step 12)
- **Why:** 0.92 was a big jump over gradient boosting (0.85), and Stage 10 showed how a batch can fake a score.
- **What we did:** with Jaineel's go-ahead (2026-10-24), `src/eyelid/tabpfn_checks.py`: TabPFN on the no-color inputs
  (image width, height, aspect, opaque and edge shares; the random-forest control's inputs) for the eyelid, palm and
  nail sets; CP-AnemiC leave one hospital out (10 hospitals, pooled held-out scores) for TabPFN and gradient boosting;
  and a hospital-only logistic regression (within-hospital 5x5 CV). Run at commit `98ad699` (results recorded clean).
  Report: `reports/tabpfn_checks.md`.
- **Results** (held-out AUROC):

| Data | Check | Result |
|---|---|---|
| Eyelid (388) | TabPFN, 5x5 CV (as in Stage 9) | 0.919 [0.893, 0.945] |
| Eyelid | TabPFN, leave one hospital out | **0.913 [0.885, 0.940]** |
| Eyelid | gradient boosting, leave one hospital out | 0.819 [0.775, 0.858] |
| Eyelid | TabPFN, no color | 0.565 [0.507, 0.622] |
| Eyelid | hospital only | 0.549 [0.493, 0.605] |
| Palm (514) | TabPFN, no color | 0.438 [0.388, 0.488] |
| Nails (526) | TabPFN, no color | 0.572 [0.521, 0.623] |

- **What it means:** the 0.92 is color signal. It barely moves when the scored hospital is unseen, and without color
  TabPFN finds only a small shortcut (0.57, similar to the random-forest control's 0.54). The palm has none; the nails
  keep the same small one (0.57, as in Stage 13).

### Step 15: TabPFN across datasets (follow-up to Steps 12 and 14)
- **Why:** the project asks whether a model works across populations. Stage 5 showed every trained model collapsing
  across datasets while the untrained rule held; TabPFN is now the best model within Ghana (0.919), so does it carry over?
- **What we did:** with Jaineel's go-ahead (2026-10-24), `src/eyelid/tabpfn_transfer.py`: the Stage 5 setup (fit on all
  of one dataset, score all of the other unchanged, 29 color numbers of the palpebral conjunctiva), with TabPFN and
  gradient boosting added. Italy's early batch (folders 1-31) scored on its own. Run at commit `a9390db` (results
  recorded clean). Report: `reports/tabpfn_transfer.md`.
- **Results** (AUROC):

| Train -> test | TabPFN | Gradient boosting | Untrained rule |
|---|---|---|---|
| Ghana -> Eyes-Defy, all (217) | 0.602 [0.528, 0.676] | 0.515 | **0.835** [0.779, 0.884] |
| Ghana -> India (95) | 0.658 [0.522, 0.782] | 0.648 | 0.671 [0.552, 0.787] |
| Ghana -> Italy (122) | 0.651 [0.543, 0.747] | 0.685 | **0.924** [0.856, 0.977] |
| Ghana -> Italy early batch (31) | 0.629 [0.381, 0.857] | 0.548 | 0.752 [0.517, 0.937] |
| Eyes-Defy -> Ghana (388) | 0.595 [0.538, 0.649] | 0.593 | 0.650 [0.597, 0.705] |

- **What it means:** it doesn't hold. TabPFN falls from 0.92 within Ghana to about 0.60 on a new dataset, in both
  directions, and never beats the untrained rule. To catch 90% of anemic Eyes-Defy adults it tests 76% of them, the
  rule 63%. What TabPFN learns in Ghana is tied to Ghana's photos (camera, lighting, children); only the pallor rule
  itself carries over.

### Step 16 (Stage 14): one model for Ghana, India and Italy (M5, M8, M9)
- **Why:** Jaineel asked whether one model trained on a mix of all three countries can find anemia in each of them,
  with the cheating taken out (guessing the country, the lighting or the photo batch). The mentors said big models
  trained on diverse data can learn every population (M8), and that each country brings its own shortcut (M9).
- **What we did:** with Jaineel's go-ahead (2026-10-25), `src/eyelid/three_countries.py` and
  `configs/three_countries.yaml`. 605 photos (Ghana 388, India 95, Italy 122), the 29 color numbers of the palpebral
  conjunctiva only (no skin). **Cutoffs mixed by design** (Jaineel's choice): Ghana children Hb < 11.0 g/dL, adults
  WHO by sex (women < 12.0, men < 13.0). 5x5 CV by photo, stratified by country x anemia; every model scored inside
  each country, where knowing the country can't help. Controls: a country-only model, TabPFN on size and shape (no
  color), the rule, the Italy early batch. Fixes: per-country standardization (own mean and SD, no labels),
  reweighing, both, brightness scaling, lighting jitter (TabPFN skips reweighing and jitter: no sample weights, and
  > 1000 training rows is refused on CPU). One model per country on the same folds is the reference. Then train on
  two countries, test on the third. Pass rule fixed before running: inside every country beat the rule, match the
  country's own model, and shrink the healthy rank spread. Run at commit `f891de1` (results recorded clean). Report:
  `reports/stage14_three_countries.md`.
- **Results** (AUROC inside each country; rank spread = how far apart the three countries' healthy people are scored,
  0 = not at all):

| Model | Ghana | India | Italy | Italy early batch | Rank spread, healthy |
|---|---|---|---|---|---|
| Rule (no training) | 0.650 | 0.671 | 0.924 | 0.752 | 0.426 |
| TabPFN, one model per country | 0.919 | 0.660 | 0.917 | 0.695 | 0.538 |
| TabPFN, one mixed model | 0.903 [0.874, 0.931] | 0.644 | 0.906 | 0.800 [0.610, 0.948] | 0.518 |
| TabPFN, mixed + per-country standardized | 0.906 | 0.668 | 0.922 | 0.705 | **0.271** [0.211, 0.353] |
| Random forest, mixed + standardized + reweighing | 0.767 | 0.693 | 0.920 | 0.624 | **0.018** [0.009, 0.123] |
| Random forest, mixed + brightness scaled | 0.775 | **0.721** [0.612, 0.827] | 0.927 | 0.814 | 0.554 |
| Country only (control) | 0.493 | 0.449 | 0.427 | 0.305 | 0.824 |
| No color: size and shape (control) | 0.578 | 0.497 | **0.690** | 0.500 | 0.291 |

| Train on two -> test on the third | Best model | TabPFN | Rule |
|---|---|---|---|
| India + Italy -> Ghana | 0.608 (gradient boosting, standardized) | 0.595 | **0.650** |
| Ghana + Italy -> India | 0.704 (random forest) | 0.667 | 0.671 |
| Ghana + India -> Italy | 0.898 (logistic regression, standardized) | 0.702 | **0.924** |
| Ghana + India -> Italy early batch | 0.814 (logistic regression) | 0.705 | 0.752 |

- **What it means:**
  - **Mixing works.** One model for all three does about as well as a separate model per country (TabPFN Ghana 0.90
    vs 0.92, India 0.64 vs 0.66, Italy 0.91 vs 0.92). The pooled AUROC (0.895) is inflated: the country alone gives
    0.651.
  - **Per-country standardization takes the country out without costing accuracy** inside Ghana, India or Italy:
    the gap between countries' healthy people halves for TabPFN (0.52 -> 0.27) and almost vanishes for a reweighed
    random forest (0.02). Only the Italy early batch drops (TabPFN 0.80 -> 0.70, wide ranges).
  - **The lighting fixes change nothing.**
  - **The no-color check flags Italy (0.69):** image size and shape give away Italy's early batch; inside that batch
    it is 0.50. Ghana 0.58, as in Step 14.
  - **Pass rule not met.** No model beats the rule inside India (best 0.72 vs 0.67, ranges overlap) or Italy (0.93
    vs 0.92). Mixing and debiasing make the model fair; they don't add pallor signal.
  - **Train on two countries, test on the third: still no better than the rule** (Ghana 0.61 vs 0.65, India 0.70 vs
    0.67, Italy 0.90 vs 0.92).

### Step 17 (Stage 15): how many local photos a new country needs (M8, M9)
- **Why:** trained on two countries, no model beats the rule on the third (Step 16). A clinic in a new country could
  blood-test a few people and label their photos. How many does it take, and do the other two countries' photos
  help when local photos are few?
- **What we did:** with Jaineel's go-ahead (2026-10-26), `src/eyelid/few_local.py` and `configs/few_local.yaml`. Same
  605 photos and **mixed cutoffs** as Step 16 (Ghana children Hb < 11.0 g/dL, adults WHO by sex). For each target
  country: 5x5 CV by photo, stratified by anemia; from the training part, k = 0, 10, 20, 40 or all (about 310 in
  Ghana, 76 in India, 98 in Italy) labelled photos drawn at random, stratified. Trained (a) on the other two countries
  plus the k photos, each country standardized (the new country's mean and SD from its unlabelled training photos,
  never the test photos), or (b) on the k photos alone. LR, RF, gradient boosting and TabPFN, next to the rule and
  the dummy; paired bootstrap AUROC change against the rule and between (a) and (b). Answer fixed before running: the
  smallest k at which a model beats the rule (CI above 0), and whether (a) beats (b). Run at commit `974267c`
  (results recorded clean). Report: `reports/stage15_few_local.md`.
- **Results** (best AUROC over all models and both ways of training, inside the target country):

| Labelled local photos | Ghana | India | Italy | Italy early batch |
|---|---|---|---|---|
| 0 (train on two, test on the third) | 0.607 | 0.674 | 0.894 | 0.676 |
| 10 | 0.628 | 0.675 | 0.928 | 0.705 |
| 20 | 0.653 | 0.686 | 0.929 | 0.733 |
| 40 | 0.680 | 0.682 | 0.929 | 0.738 |
| all (310 / 76 / 98) | **0.919** (TabPFN, local only) | 0.702 | 0.934 | 0.714 |
| Rule (no training) | 0.650 | 0.671 | 0.924 | 0.752 |

| Does adding the other two countries help? (TabPFN, paired change) | k = 10 | k = 20 | k = 40 | all |
|---|---|---|---|---|
| Ghana | +0.035 [-0.027, 0.096] | +0.017 | +0.004 | **-0.016** [-0.027, -0.004] |
| India | +0.038 [-0.093, 0.172] | +0.112 [-0.024, 0.256] | +0.066 | +0.047 |
| Italy | -0.061 [-0.142, 0.025] | -0.031 | -0.013 | +0.002 |

- **What it means:**
  - **A few local photos aren't enough.** With 10 to 40 labelled photos, no model beats the rule in any country
    (no change vs the rule has its CI above 0).
  - **Ghana beats the rule only with many photos:** 0.68 at 40, 0.92 at 310. Stage 9's learning curve (other folds)
    fills the gap: TabPFN 0.72 [0.67, 0.77] at 78 photos, 0.80 at 155, 0.90 at 233. So roughly 80 to beat the rule
    and over 200 for 0.90.
  - **India and Italy never beat the rule,** even with every local photo we have (India best 0.70 vs 0.67, Italy 0.93
    vs 0.92, Italy early batch 0.71 vs 0.75).
  - **The other two countries are a safety net, not extra signal.** With very few local photos they keep a model near
    the rule's level (India at k = 20: 0.69 with them, 0.59 without). The big gains in the report (gradient boosting
    +0.13 to +0.34 at k = 10) come from tree models that can't learn from 10 photos alone. For TabPFN every change's
    CI crosses 0, except Ghana with all photos, where the other countries cost a little (-0.016).

### Step 18 (Stage 20): age and sex next to the photo (M17)
- **Why:** the mentors asked (2026-11-03) where the metadata goes into the model. It went nowhere: every model saw only
  the eyelid. They also said to stay per location.
- **What we ran:** `python -m src.eyelid.metadata` (settings `configs/metadata.yaml`, results at clean commit
  `7c9682a`).
  - Data: Ghana 388 photos (Hb < 11.0 g/dL), India 95 and Italy 122 (WHO by sex: women < 12.0, men < 13.0).
  - Inputs: photo only, age + sex only, or both.
  - Models: color models, TabPFN, the DINOv2 probe, and Stage 16's Hb regressors.
  - Splits: 5x5 CV by photo, plus leave one hospital out in Ghana. The hospital is never an input.
  - Report: `reports/stage20_metadata.md`.
- **Results:**

| | Ghana | India | Italy |
|---|---|---|---|
| Best AUROC, photo | 0.919 | 0.673 | 0.920 |
| Best AUROC, photo + age + sex | 0.918 | 0.666 | 0.914 |
| Age + sex alone | 0.591 | 0.603 | 0.813 |
| Hb error (g/dL, ridge), photo -> + age + sex | 1.60 -> 1.58 | 1.45 -> 1.29 | 1.14 -> 1.06 |

- **What it means:**
  - **Yes/no: no gain** (no paired change with its CI above 0, apart from the weak DINOv2 probe with a hospital held
    out, 0.652 -> 0.674).
  - **The Hb number improves in the adults:** India -0.157 [-0.310, -0.005], Italy -0.082 [-0.154, -0.008]. No cutoff
    enters here; men's Hb runs higher.
  - In India the photo adds nothing to the Hb number beyond age and sex.
  - Italy's 0.81 from age + sex alone: anemic patients are older (median 65 vs 46) and more often women (32% vs 12%).
    There sex also sets the cutoff, so part of it is the definition.

### Step 19 (Stage 21): photo quality and glare (M16)
- **Why:** the mentors advised (2026-10-31) screening out bad-quality photos in the pipeline.
- **What we ran:** `python -m src.eyelid.quality` (settings `configs/quality.yaml`, thresholds fixed before running,
  results at clean commit `7c9682a`).
  - Data: Ghana eyelids, palms and nails; India and Italy eyelids.
  - Per photo, from the pixels inside the cut-out: glare, dark and blown-out shares, blur, size.
  - (a) Each quality number on its own as a score.
  - (b) Glare removed before the 29 color numbers.
  - (c) Retake gate: drop the worst 10% or 20% at test time, chosen without labels.
  - Report: `reports/stage21_quality.md`.
- **Results:**
  - (a) Italy: glare alone 0.889 [0.787, 0.970], blown-out 0.869. Inside the early batch glare is 0.533, so glare
    marks the batch, not anemia. Ghana eyelids: mild (glare 0.445, blur 0.400, size 0.415). Palms: glare 0.548.
  - (b) No change. Median glare is 0% everywhere except Italy's early batch (2%). Only two cells have their CI above
    0: the Ghana rule (+0.003) and the early-batch random forest (+0.086, 31 photos).
  - (c) The best model changes by -0.003 to +0.017 (no CI above 0). Weaker models gain about +0.03 on Ghana nails at
    20% and gradient boosting +0.030 in India at 10%. In Italy 31-40% of the rejected photos are anemic, vs 19%
    overall.
- **What it means:** on these curated cut-outs a quality filter doesn't raise accuracy, and it would ask anemic
  Italians to retake more often. The quality numbers belong in the shortcut checks, next to the no-color control.

### Step 20 (Stage 22): TabPFN for the Hb number (follow-up to Stage 16)
- **Why:** TabPFN is our best yes/no model in Ghana; Stage 16 estimated the Hb number with scikit-learn regressors only.
  The 44 MB regressor download was approved by Jaineel on 2026-11-04.
- **What we ran:** `python -m src.eyelid.hb_tabpfn` (settings `configs/hb_tabpfn.yaml`, results at clean commit
  `2ff204e`).
  - Data and cutoffs: Ghana, India and Italy eyelids, and the Moscow nails (Hb < 12.0 for everyone).
  - Inputs: photo, or photo + age + sex.
  - Splits: 5x5 CV; Ghana also leave one hospital out; Moscow also leave one session out.
  - Compared, paired, with the best of Stage 16's three regressors.
  - Report: `reports/stage22_hb_tabpfn.md`.
- **Results:**

| Location | Best Stage 16 MAE | TabPFN MAE | Change |
|---|---|---|---|
| Ghana eyelids | 1.378 (gradient boosting) | 1.441 | +0.062 [-0.002, 0.127] |
| India eyelids (+ age + sex) | 1.288 (ridge) | 1.272 | -0.016 [-0.114, 0.083] |
| Italy eyelids (+ age + sex) | 1.058 (ridge) | 1.030 | -0.028 [-0.120, 0.064] |
| Moscow fingernails | 1.651 (random forest) | 1.586 | **-0.065 [-0.125, -0.004]** |

- **What it means:** TabPFN helps the Hb number only on the Moscow nails (fixed light box). In Ghana it ranks a little
  better (0.821 vs 0.802) but isn't closer, and ranking by the Hb estimate stays below TabPFN's yes/no model (0.919).

### Step 21 (Stage 23): a vision model that crops the eyelid (M16)
- **Why:** the mentors suggested (2026-10-31) a vision model that crops the region and flags bad photos. Every result
  so far used the hand-drawn cut-outs.
- **What we ran:** `python -m src.eyelid.auto_crop` (settings `configs/auto_crop.yaml`, results at clean commit
  `2ff204e`).
  - Data: Eyes-Defy only, the one set with the full photos: India 94, Italy 121 (2 broken masks left out).
  - Model: frozen DINOv2-small patch tokens plus a logistic regression learned from the hand masks. 5-fold CV by
    photo, no anemia labels.
  - Confidence = mean probability inside its crop.
  - Report: `reports/stage23_auto_crop.md`.
- **Results:**
  - Crop overlap with the hand mask (median Dice): Italy 0.754 [0.729, 0.778], India 0.660 [0.611, 0.696]. It never
    failed to find an eyelid.
  - Anemia, automatic crop vs hand mask:
    - Italy: rule 0.910 vs 0.925, TabPFN 0.902 vs 0.909.
    - India: rule 0.658 vs 0.667, TabPFN 0.603 vs 0.680 (CI crosses 0).
    - Only gradient boosting in Italy is clearly worse (-0.046 [-0.101, -0.002]).
  - Confidence vs crop quality (Spearman): Italy 0.264 [0.083, 0.433], India 0.066 [-0.142, 0.265]. Confidence alone
    doesn't separate anemic photos.
  - Retake gate on confidence: India +0.03 to +0.09 for the learned models, but the 10 photos it drops at 10% are all
    from anemic patients. Italy: no change.
- **What it means:** a cropping model can replace the hand cut-out in Italy at almost no cost. In India the crops are
  looser and the learned models lose some. The confidence score is a weak quality check. Real phone photos, not these
  curated ones, would be the real test.

### Step 22 (Stage 24): one child's eyelid, nail and palm together (M18)
- **Why:** the mentors (2026-11-03) suggested putting nail and eyelid photos of similar Hb together as one person. The
  Stage 13 palm and nail sets have no Hb and no link to the eyelids.
- **New data (asked first; Jaineel 2026-11-05: "can we use any of these? if so use them if u think they make sense!"):**
  - Ghana conjunctiva, Mendeley 10.17632/nt7r8hv2pz.1 (CC BY 4.0): 4,262 PNGs, 514 distinct photos, no sheet. 414 are
    CP-AnemiC photos pixel for pixel (up to rotation or flip), so they carry its Hb. Named like the nail and palm sets.
  - Korle Bu colorimetry, PLOS ONE 10.1371/journal.pone.0281736 (CC BY 4.0): 43 children, 25 under 6 months, 4 anemic
    among the rest. Not used.
- **What we ran:** `python -m src.ghana_link` (settings `configs/ghana_link.yaml`, results at clean commit `c873338`).
  - Link test (fixed before any model): same-number color agreement against 2000 shuffles inside the batch and among 5
    or 11 neighbouring numbers; linked if p < 0.01 against all.
  - 302 children with all three and an agreed Hb; Hb < 11.0 from the CP-AnemiC sheet for all three sites; 41.4% anemic.
  - 5x5 CV by child; leave one hospital out (300 children); early and late fusion; 5 pretend draws.
  - Report: `reports/stage24_ghana_link.md`.
- **Results:**
  - Link: nail-palm 0.383 vs 0.268 among 5 neighbours (p = 0.0005); eyelid-palm 0.177 vs 0.116 (p = 0.003);
    eyelid-nail 0.089 vs 0.055 (p = 0.07, not shown).
  - TabPFN: eyelid 0.913, nail 0.754, palm 0.866; eyelid + nail + palm late 0.931, change +0.018 [-0.010, 0.047];
    eyelid + palm late +0.020 [-0.001, 0.043].
  - Weaker models gain (late, all three): random forest +0.088 [0.038, 0.139], gradient boosting +0.055 [0.015, 0.093];
    the same with a hospital held out.
  - Pretend children: TabPFN 0.967 (+0.054, CI above 0 in every draw); real minus pretend -0.035.
  - Hb number: no change (gradient boosting 1.318 -> 1.331 g/dL).
- **What it means:** the nail and palm add a little for the weaker models, and almost nothing on top of TabPFN's
  eyelid. Pretend pairs make combining look 3x better than real children show. The link is probable, not documented.

### Step 23 (Stage 25): cheating and fairness checks on the Stage 24 children
- **Why:** Jaineel (2026-11-07): "did we do the cheating and fairness and stuff test?" Stage 24 had the split by child,
  hospitals held out and pretend children; fairness inside Ghana and the no-color control on the combined photos were
  missing. Go-ahead 2026-11-08.
- **What we ran:** `python -m src.ghana_checks` (settings `configs/ghana_checks.yaml`, results at clean commit
  `1cf698e`). Same 302 children, folds and label (Hb < 11.0 from the CP-AnemiC sheet); age and sex from the same sheet.
  Report: `reports/stage25_ghana_checks.md`; per-child held-out scores in `results/stage25_ghana_checks.json`.
- **Results:**
  - Fairness (girls vs boys; 6-23 vs 24-59 months): no gap widens when nail and palm are added; every CI of the change
    crosses 0. TabPFN with all three: girls 0.946, boys 0.919; 6-23 months 0.880, 24-59 months 0.956.
  - No color: size and shape of the three photos 0.693 [0.635, 0.752] (TabPFN), so the check fails. It is the eyelid
    (0.699); nail 0.555, palm 0.498. Edge share of the eyelid cut-out alone: 0.684.
  - Follow-up (added after the failure): inside each third of the shape score, TabPFN on the eyelid scores 0.895-0.929,
    so the color models don't lean on it.
  - Same mistakes: eyelid-palm score correlation inside each label 0.318 [0.207, 0.427]; neighbouring number 0.195;
    random partner 0.00. Same minus neighbour +0.123 [0.001, 0.243].
  - Wrong matches (what-if): TabPFN all three 0.931 (none extra), 0.939 (a quarter), 0.965 (all, as pretend).
- **What it means:** combining is fair by sex and age. One child's photos err together, which is why pretend children
  look better. The eyelid cut-outs carry a size-and-shape shortcut that the color models don't use. Matching inside
  the label folders means wrong matches would inflate the gain, so +0.018 is an upper bound.

### Step 24 (Stage 26): DINOv2 fine-tuned, and DINOv2 features next to the color numbers (M1, M10, M17)
- **Why:** the mentors asked about DINOv2 (2026-11-03). It had only been used frozen. Jaineel (2026-11-07) asked to try
  training and fine-tuning it; go-ahead 2026-11-08.
- **What we ran:** both at clean commit `1cf698e`, on DINOv2-small already on disk (loaded offline).
  - (a) `python -m src.eyelid.finetune_vit --model dinov2`: the whole model trained on the 388 Ghana photos, `vit`
    settings in `configs/ceiling.yaml` (30 epochs, 5 folds, 1 seed), 23 min on the M1. Held-out scores in
    `results/stage9_vit_dinov2_cp_anemic_jitter.json`.
  - (b) `python -m src.eyelid.tabpfn_image` (settings `configs/tabpfn_image.yaml`): TabPFN on the 29 color numbers
    plus DINOv2 or VisionFM features squeezed to 16 PCA numbers inside each training fold; Ghana (5x5 CV and leave one
    hospital out), India, Italy. Report: `reports/stage26_tabpfn_image.md`.
- **Results:**
  - (a) Fine-tuned DINOv2 0.690 [0.634, 0.741] vs frozen 0.672 [0.616, 0.723]; training AUROC 0.997-1.00.
  - (b) Ghana: color 0.919; color + DINOv2 0.897 (-0.022 [-0.033, -0.011]); color + VisionFM 0.905 (-0.014 [-0.025,
    -0.003]); the same direction with a hospital held out (-0.014 each). India and Italy: every change's CI crosses 0.
- **What it means:** neither training DINOv2 nor feeding its features to TabPFN helps. With about 310 training photos
  the image models add noise; the 29 color numbers carry what the photos have.

### Step 25 (Stage 27): catch rate by Hb severity band
- **Why:** Jaineel (2026-11-10): "try idea 1 only for now". M13 asked for more than AUROC.
- **What:** `src/eyelid/severity.py`, `configs/severity.yaml`. The 388 Ghana children, Hb < 11.0 g/dL, WHO severity
  bands, share flagged per band at two thresholds, plus (follow-up, not fixed beforehand) the rank correlation of each
  score with Hb inside the anemic and the healthy group.
- **Result:** flat: severe 81%, moderate 73%, mild 79% caught by TabPFN. Score vs Hb: -0.58 over all children, +0.11
  inside the anemic group, +0.10 inside the healthy group. The score separates the groups but doesn't rank by Hb.
- **Checks:** 61 tests pass; results at clean commit `ca2732a`. Report: `reports/stage27_severity.md`.

### Step 26 (Stage 28): fingernail and skin numbers together (Moscow)
- **Why:** Jaineel (2026-11-10): "Nail and skin together". The idea F15 left open.
- **What:** `src/nails_skin.py`, `configs/nails_skin.yaml`. Hb < 12.0 g/dL for everyone; nail, skin, both in one model,
  scores averaged; Stage 12's splits.
- **Result:** no gain for any trained model (TabPFN 0.823 -> 0.825); the untrained rule 0.703 -> 0.748 (+0.046
  [+0.003, +0.084]).
- **Checks:** 62 tests pass; results at clean commit `4d9a566`. Report: `reports/stage28_nails_skin.md`.

### Step 27 (Stage 29): full audit of the TabPFN eyelid result
- **Why:** Jaineel (2026-11-13): audit the table-model-beats-vision-models result completely; "yes do The audit stage".
- **What:** `src/eyelid/tabpfn_audit.py`, `configs/tabpfn_audit.yaml`: shuffled labels, hidden copies, file metadata,
  feature groups, direction, nested model choice, never-used photos. Follow-up for the two failed checks:
  `src/eyelid/tabpfn_audit_followup.py`.
- **Result:** no leak (shuffles max 0.58; metadata identical; nested 0.919), redness alone 0.876, paler = riskier.
  Hidden copies: no leak once the match is tight (0.910). Never-used photos: a differently processed batch, TabPFN
  0.586 vs rule 0.673.
- **Checks:** 66 tests pass; audit at clean commit `541045b`, follow-up at `ef11c9a`.

### Step 28 (Stage 30): anemia or photo handling?
- **Why:** Jaineel (2026-11-14): the mentors were surprised by TabPFN; "make sure it is seeing only anemia"; "yes do
  stage 30". The Ghana score flagged 79% at Hb 10-11 but 8% at 11-12 (Stage 27), which paleness can't do.
- **What:** `src/eyelid/handling_check.py`, `configs/handling_check.yaml`: jump at the cutoff against a steady
  reference, Hb inside each group, no-color numbers, edited Ghana photos; on Ghana eyelids, nails, palms, India, Italy
  and Moscow. Follow-up on the vision models' saved scores: `src/eyelid/handling_check_vision.py`.
- **Result:** every Ghana model jumps at the cutoff (TabPFN eyelid 0.938 near the cutoff vs 0.72 steady; nails,
  palms, ViT, DINOv2, VisionFM the same); India, Italy, Moscow don't. Ghana eyelids carry only a weak Hb signal inside
  each group (+0.21 anemic). No-color numbers predict the Ghana labels at 0.57-0.62. Small color edits cost TabPFN 0.2.
  So the Ghana scores are partly a handling trace, and "table beats vision" doesn't hold as a claim about anemia.
- **Checks:** 70 tests pass (4 new); smoke run with stand-in models; Stage 30 at clean commit `1874d5f`, vision
  follow-up at `6e11bd0`.

### Step 29 (Stage 31): can the trace be taken out? Does it reach the Hb number?
- **Why:** Jaineel (2026-11-14): "try whatever research you think is a good idea for next steps and keep going".
  After Stage 30: how much of the Ghana score is real, and do the Hb-number models (Stages 16 and 22) carry the trace?
- **What:** `src/eyelid/trace_free.py`, `configs/trace_free.yaml`: a within-folder ridge (each label group's average
  taken out before fitting), the jump test on ridge and the TabPFN regressor for Hb, on each single color number, and
  transfer to another dataset. Follow-up for Stage 16's forest and boosting: `src/eyelid/trace_free_hb_models.py`.
- **Result:** the within-folder ridge loses 0.15-0.41 on the clean datasets too, so no trace-free Ghana number. No
  Ghana Hb model follows Hb inside the anemic group; boosting (Stage 16's best, 1.378 g/dL) and the TabPFN regressor
  jump at the cutoff. Six eyelid numbers (saturation, blue, green, R/G) separate best near the cutoff.
- **Checks:** 75 tests pass (5 new); smoke run with stand-in TabPFN; Stage 31 at clean commit `82d7e29`, follow-up at
  `a83ee4c` (smoke-run on Italy first).

### Step 30 (Stage 32): small photo edits on every dataset, and edited training copies
- **Why:** Stage 30 read TabPFN's 0.2 loss under small edits on Ghana as part of the trace; that reading fails if
  TabPFN is just as fragile on the clean datasets.
- **What:** `src/eyelid/edit_robustness.py`, `configs/edit_robustness.yaml`: Stage 30's seven edits on every dataset,
  and a TabPFN trained on each photo plus 3 randomly color-edited copies.
- **Result:** TabPFN breaks on 6, 4, 7 of 7 edits on the Ghana eyelids, nails and palms, and on 0 of 7 on India, Italy
  and Moscow. Edited copies cut the Ghana eyelid cost from 0.21 to 0.05 for 0.04 of AUROC; the jump stays.
- **Checks:** 79 tests pass (4 new); smoke run with a stand-in TabPFN. The first real run stopped on TabPFN's
  1000-row CPU guard (the stand-in had hidden it); the guard was lifted for the copies model only, and the run
  finished at clean commit `a83ee4c`.

### Step 31 (Stage 33): measure the step at the cutoff and take it out; a planted trace
- **Why:** Stage 31 couldn't avoid the Ghana trace; measure it instead, and test our checks on a trace we plant.
- **What:** `src/eyelid/trace_split.py`, `configs/trace_split.yaml`: a line in Hb plus a step at the cutoff (within
  2 g/dL), the step taken off the anemic scores; on India, Italy and Moscow the anemic photos get one mild edit.
- **Result:** TabPFN steps 1.55, 0.94, 1.80 score SDs on Ghana, none on the clean sets. Taking the step out isn't
  trusted (it gets 0-1 of each model's plants back, too low on Moscow). The plants add 0.06-0.27; the jump test
  catches 10 of 24.
- **Checks:** 90 tests pass (8 new); two smoke runs with the real models (2 folds, 200 resamples) led to three
  changes before the real run (one slope, two-sided clean check, dummy not split; in the config). The first real run
  stopped on a division by zero in the real-signal share (one India resample at AUROC 0.5); fixed, rerun at clean
  commit `0c0c782`.

### Step 32 (Stage 34): where in the photo is the Ghana trace?
- **Why:** the Ghana cut-outs give the label away without color; a cut-out made differently per folder would put
  the trace at the edge.
- **What:** `src/eyelid/trace_location.py`, `configs/trace_location.yaml`: the 29 numbers on the inner half and the
  outer ring of each cut-out; each no-color number through the jump test.
- **Result:** core and ring both jump on all three Ghana sets (eyelids 0.900 / 0.893); the core keeps the clean
  signal on India and Italy; only palm height jumps among the no-color numbers.
- **Checks:** 3 new tests; smoke run with the real models; a handling number constant inside one label group on Italy
  broke the in-group rank correlation, so such numbers are skipped and listed. Run at clean commit `0c0c782`.

### Step 33 (Stage 35): TabPFN on Ghana with redness only, through every trace check
- **Why:** Jaineel 2026-11-15: make sure TabPFN uses nothing but anemia signal; compare redness with TabPFN on redness.
  From this step on, new findings are Ghana only (India and Italy for audits).
- **What:** `src/eyelid/redness_check.py`, `configs/redness_check.yaml`: five input sets, logistic regression and
  TabPFN, jump test + step + seven photo edits on each; Hb < 11.0 g/dL.
- **Result:** no TabPFN set passes on eyelids, nails or palms; logistic regression on nails 0.637 passes and beats the rule.
- **Checks:** 3 new tests; smoke run with the real models (2 folds, 200 resamples); run at clean commit `e222593`.

### Step 34 (Stage 36): a model where less red can only mean more anemic
- **Why:** the forced-redness idea from the 2026-11-09 next-steps list; Jaineel 2026-11-16: findings we can be sure of,
  not a higher score.
- **What:** `src/eyelid/forced_redness.py`, `configs/forced_redness.yaml`: gradient boosting with a monotonic
  constraint on mean a*, median a* and R/G, next to the free model; Stage 35's checks (its run loop reused).
- **Result:** the forced model matches the rule and shows no trace on nails and palms; the free model's extra
  0.10-0.13 comes with the trace; on eyelids nothing passes.
- **Checks:** 1 new test (the constraint holds on a wiggly pattern); smoke run; run at clean commit `8c0dc75`.

### Step 35 (Stage 37): TabPFN or the 29 numbers? Age and sex; the numbers that shouldn't carry paleness
- **Why:** the 2026-11-17 mentor meeting (Jaineel's part): "train a logistic regression or like an MLP on these
  extracted 29 features"; "you can add the age and sex and BMI"; Jaineel: give it everything that shouldn't be useful,
  and combinations of redness, brightness and saturation.
- **What:** `src/eyelid/model_vs_features.py`, `configs/model_vs_features.yaml`: logistic regression, an MLP (inner-CV
  tuned), gradient boosting and TabPFN on 11 input sets of the Ghana eyelids (Hb < 11.0 g/dL); Stage 35's run loop and
  checks, extended with extra columns (age, sex) and paired model and set comparisons.
- **Result:** MLP 0.870, TabPFN 0.919 (+0.049 [0.023, 0.078]), logistic regression 0.680; age and sex help no model;
  the not-useful numbers give TabPFN 0.903 vs 0.917 on paleness ("weird" for MLP and TabPFN).
- **Checks:** 4 new tests (98 pass); smoke run (2 folds) found MLP convergence warnings, fixed with max_iter 20000;
  full run at clean commit `7715628`, exit 0, no warnings; Stage 35 and 36 reports rebuilt with the shared code and
  unchanged.

### Step 36 (Stage 38): severity curve and a fixed number of blood tests, for the group talk
- **Why:** the mentors' advice to the whole group on 2026-11-17 (second part of the transcript); Jaineel 2026-11-18:
  "keep going ... do the next parts".
- **What:** `src/eyelid/presentation_numbers.py`, `configs/presentation_numbers.yaml`: the rule, logistic regression
  and TabPFN (dummy next to them) on Hb < 11, 10, 9, 8, 7 and at 20% / 30% tested; `docs/talk_outline_image_side.md`
  for the slides (both splits, transfer as a negative result, the triage story).
- **Result:** no score is better for the sickest (TabPFN 0.919 -> 0.749 at Hb < 8); 20 tests: TabPFN 43%, rule 29%.
- **Checks:** 2 new tests (100 pass); one claim in the config corrected by a test before running (a pallor score only
  rises where fewer children sit near the cutoff); smoke run with the fast models; run at clean commit `07466bd`.

### Step 37 (Stage 39): does any Ghana body site read severity beyond the folder?
- **Why:** Stage 38 showed TabPFN's eyelid score falling at lower cutoffs about as much as a folder-only score; Jaineel
  2026-11-19 "keep going for research", picked this stage on 2026-11-20.
- **What:** `src/eyelid/severity_reference.py`, `configs/severity_reference.yaml`: Stage 38's curve on the 388 eyelids
  and the 302 linked eyelids, nails and palms, with a folder-only line (exact formula) and a follows-Hb line (the jump
  test's steady score) per score.
- **Result:** no score on any site beats the folder line at Hb < 8; TabPFN sits on it (eyelids, palms) or below it
  (nails, -0.107 [-0.213, -0.009]).
- **Checks:** 3 new tests (103 pass), including that the folder line matches a simulated folder-only score; smoke run
  (the 388 eyelid numbers reproduce Stage 38); run at clean commit `bf4be20`.

### Step 38 (Stage 40): do the two newest trace checks pass clean data, and catch a planted trace?
- **Why:** the draft paper section (`docs/paper_section_trace.md`) ran the folder-only line and the not-useful numbers
  on Ghana only; Jaineel 2026-11-20 "keep going", picked this stage on 2026-11-21.
- **What:** `src/eyelid/check_power.py`, `configs/check_power.yaml`: both checks on India, Italy and Moscow (audit
  controls), as they are and with Stage 33's planted traces, next to the jump test.
- **Result:** neither works alone (clean flagged: 3 of 9 and 2 of 9; plants caught: 5 and 11 of 24, jump test 10);
  together with the jump test 12 of 24; none catch India's gamma or saturation plants.
- **Checks:** 3 new tests (106 pass); smoke run with the fast models; run at clean commit `435f16e`; the 24 counting
  plants and the jump test's 10 match Stage 33.

### Step 39 (Stage 41): do the edit test, the step and Hb inside the anemic group catch a planted trace?
- **Why:** Stage 40 left India's gamma and saturation plants uncaught, and three checks in the paper draft had never
  been run on plants; Jaineel 2026-11-21 "keep going", picked this stage the same day.
- **What:** `src/eyelid/plant_power.py`, `configs/plant_power.yaml`: the three checks on Stage 40's clean scores and
  planted traces, then all six combined.
- **Result:** the step at the cutoff is the one useful check (0 of 9 clean flagged, 17 of 24 caught); the edits catch
  4 of India's 8 missed plants (2 clean flags); all six together 20 of 24 with 7 of 9 clean flagged.
- **Checks:** 3 new tests (109 pass); smoke run with the fast models on the full CV (gains match Stage 40); run at
  clean commit `6653130`; the clean edit breaks match Stage 32.

### Step 40 (Stage 42): is the step at the cutoff solid, at other windows and on fewer people?
- **Why:** Stage 41 made the step the main trace check and the paper draft leads with it, but it was run at one window
  and on full sets only; Jaineel 2026-11-23 "keep going", picked this stage the same day.
- **What:** `src/eyelid/step_power.py`, `configs/step_power.yaml`: the step at 1, 1.5, 2 and 3 g/dL on Stage 40's
  clean scores and plants, then at 2 g/dL on 200 random sets of 95 and 150 people.
- **Result:** no clean score flagged at any window, but plants caught 11, 8, 17, 16 of 24 (fails the bar at 1.5);
  on 95 Moscow people 46% of what all 250 catch, on 150 65%.
- **Checks:** 3 new tests (112 pass); smoke run with the fast models on the full CV (gains match Stage 40); run at
  clean commit `46f358e`; at 2 g/dL the flags match Stage 41 on all 33 scores.

### Step 41 (Stage 43): hue and yellow-blue only, and the forced model on all three cues
- **Why:** both were next steps in the 2026-11-17 doc; Jaineel 2026-11-23 "try this now", go-ahead the same day.
- **What:** `src/eyelid/three_cues.py`, `configs/three_cues.yaml`; `constraints` in `forced_redness.py` now also takes
  numbers that can only raise risk (brightness). Ghana eyelids, nails, palms; Stage 35's checks.
- **Result:** hue + yellow-blue not weird on any site (TabPFN 0.823 vs 0.917 on the eyelids); the forced three-cue
  model matches the rule on every site (-0.03 to -0.01), 0.15-0.20 below the free model.
- **Checks:** 1 new test (113 pass); smoke run with the fast models on 5x1 CV; run at clean commit `43099b5`.
