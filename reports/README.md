# Reports: reading order

Every report is written by the script named at its top, and every number in it comes from that script's
`results/<name>.json` (not tracked). The project has two parts, with their reports listed separately below:

- [Image side](#image-side-eyelid-nail-and-palm-photos): eyelid, nail and palm photos. Long write-up:
  [docs/image_analysis.md](../docs/image_analysis.md). File names carry the stage number (`stage37_...`).
- [Survey side](#survey-side-dhs-answers): DHS survey answers. Long write-up:
  [docs/survey_analysis.md](../docs/survey_analysis.md). File names say what each report covers; old stage numbers
  are in [CHANGELOG.md](../CHANGELOG.md).

## Image side: eyelid, nail and palm photos

The mentors asked (2026-10-31) to keep the experiments that stay inside one site apart from the ones that move a model
between sites, so the two stories can be followed separately. On 2026-11-03 they added: don't set the goal at
transfer for the image data (small, very different datasets; real transfer needs domain-adaptation methods), focus
per location. So **within one site** is the main line now, and **across sites** is a closed chapter that explains why.

AUROC: 0.5 = guessing, 1.0 = perfect. Every number has a bootstrap 95% CI in its report. Cutoffs: Ghana children
Hb < 11.0 g/dL; Eyes-Defy adults WHO by sex (women < 12.0, men < 13.0); Moscow adults Hb < 12.0 for everyone (no sex
column); Ghana palms and nails: the dataset's own label (no Hb), except Stages 24-25, which use Hb < 11.0 from the
CP-AnemiC sheet for all three body sites. Stage 26: Ghana Hb < 11.0, India and Italy WHO by sex.

### Within one site (main line)

| Stage | Question | Answer | Number | Report |
|---|---|---|---|---|
| 1-2 | Can the CP-AnemiC and Eyes-Defy papers be reproduced? | Close on the papers' splits; lower once no photo is in both training and test | ResNet50 85.1% (paper 84.79%), 77.5% by photo; ViT 95.6% (paper 98.47%), 88.5% by photo | [CNN](replicate_cnn.md), [ViT](replicate_vit.md) |
| 3-4 | Ghana: how well do simple models do? | Color numbers beat a general image model | random forest 0.796, DINOv2 0.672, rule 0.650 | [color](stage3_color.md), [probe](stage4_probe.md) |
| 9 | How far can each population be fit on its own? | Ghana keeps rising with more photos; India stays at the rule; Italy's 0.92 is mostly a photo batch | Ghana gradient boosting 0.846; India about 0.67 | [ceiling](stage9_ceiling.md) |
| 9 | Do bigger models help in Ghana? | TabPFN yes; big image models no | TabPFN 0.919; ViT 0.715; VisionFM 0.765-0.785 | [ceiling](stage9_ceiling.md) |
| checks | Is Ghana's 0.92 real? | Yes: it needs color and holds on an unseen hospital | no color 0.565; leave one hospital out 0.913 | [TabPFN checks](tabpfn_checks.md) |
| clinic | How many blood tests does it save? | To catch 90% of anemic children in Ghana, test half of them | 50% tested | [clinical](clinical_eyelid.md) |
| 12 | Fingernails in Moscow (fixed light box)? | Work inside the site | logistic regression 0.818, rule 0.703 | [nails](stage12_nails.md) |
| 13 | Palms and nails in Ghana? | Palms work as well as eyelids; nails less | palm 0.912, nails 0.798 | [Ghana sites](stage13_ghana_sites.md) |
| 16 | Can the photo estimate the Hb number? | Yes, better than guessing the mean | Ghana error 1.38 g/dL (mean guess 1.71); Moscow nails 1.65 (1.98) | [Hb number](stage16_hb_regression.md) |
| 20 | Does adding age and sex to the photo help? | Not for yes/no anywhere; yes for the Hb number in adults (India, Italy) | Ghana TabPFN 0.919 -> 0.918; India Hb error 1.45 -> 1.29 g/dL | [age and sex](stage20_metadata.md) |
| 21 | Does a photo-quality filter or glare removal help? | No gain; but glare alone flags Italy's anemic photo batch | best-model change +0.00 to +0.02; Italy glare alone 0.89 | [quality](stage21_quality.md) |
| 22 | Does TabPFN estimate the Hb number better? | Only on Moscow nails; elsewhere level with Stage 16 | Moscow error 1.65 -> 1.59 g/dL; Ghana 1.44 (gradient boosting 1.38) | [TabPFN Hb](stage22_hb_tabpfn.md) |
| 23 | Can a vision model crop the eyelid itself? | Yes, close enough in Italy; looser in India | overlap 0.75 / 0.66; Italy TabPFN 0.902 vs 0.909 on the hand mask | [auto crop](stage23_auto_crop.md) |
| 24 | Does a Ghana child's nail and palm add to the eyelid? | Probable link by file number; helps weaker models, not TabPFN; pretend pairs overstate it 3x | TabPFN 0.913 -> 0.931 (+0.018, CI crosses 0); pretend 0.967 | [eyelid + nail + palm](stage24_ghana_link.md) |
| 25 | Is the combined Ghana result fair, and free of shortcuts? | Fair by sex and age; the eyelid cut-outs' size and shape are a shortcut the color models don't use | no gap widens; shape alone 0.693; color inside each shape third 0.895-0.929 | [cheating and fairness checks](stage25_ghana_checks.md) |
| 26 | Does DINOv2 help if fine-tuned, or next to the color numbers? | No | fine-tuned 0.690 (frozen 0.672); TabPFN color 0.919 vs color + DINOv2 0.897 | [DINOv2 + color](stage26_tabpfn_image.md) |
| 27 | Does the Ghana model catch the sickest children? | No more than the mild ones; the score separates the two groups but doesn't rank by Hb | caught: severe 81%, moderate 73%, mild 79%; score vs Hb inside the anemic group +0.11 [-0.04, +0.26] | [severity](stage27_severity.md) |
| 28 | Do fingernail and skin numbers together beat the nail alone (Moscow)? | No for every model; the untrained rule gains a little | TabPFN 0.823 -> 0.825 (+0.002 [-0.019, +0.024]); rule 0.703 -> 0.748 | [nail + skin](stage28_nails_skin.md) |
| 29 | Is the TabPFN eyelid result (0.92) cheating, overfitting or our choices? | No leak, no choice optimism, reads redness; but it drops on a differently processed batch | shuffles max 0.58; redness alone 0.876; nested 0.919; 61 never-used photos 0.586 (rule 0.673) | [audit](stage29_tabpfn_audit.md), [follow-up](stage29_followup.md) |
| 30 | Does the score read anemia, or how the photos were handled? | Ghana: partly the handling. Every model's Ghana score jumps at Hb 11.0; India, Italy and Moscow follow Hb steadily; TabPFN loses 0.2 under small color edits | Ghana eyelid TabPFN near the cutoff 0.938 vs 0.72 for a steady signal; Moscow 0.569 vs 0.58; brightness x0.85: 0.919 -> 0.708 | [check](stage30_handling_check.md), [vision models](stage30_vision.md) |
| 31 | Can the trace be taken out? Does it reach the Hb number? | No clean Ghana number with this data (the within-folder model loses on clean data too); no Ghana Hb model follows Hb inside the anemic group, and the best one jumps at the cutoff | within-folder ridge: Ghana eyelids 0.495, Moscow -0.246 vs ridge on Hb; boosting Hb model near the cutoff 0.72 vs 0.62 | [trace-free](stage31_trace_free.md), [Hb models](stage31_hb_models.md) |
| 32 | Is TabPFN fragile to small photo edits everywhere? | Only on the Ghana sets; edited training copies cut the cost but the jump stays | edits that break TabPFN: Ghana 6, 4, 7 of 7; India, Italy, Moscow 0 of 7; Ghana eyelid cost 0.21 -> 0.05 with copies | [edits](stage32_edit_robustness.md) |
| 33 | Can the trace be measured at the cutoff and taken out? Would our checks catch a planted trace? | The step confirms the Ghana jump; taking it out removes too much (not trusted); a mild one-folder edit adds 0.06-0.27 and the jump test catches 10 of 24 | TabPFN step: Ghana 1.55, 0.94, 1.80 score SDs; clean sets -0.27 to 0.09 (all cross 0) | [step](stage33_trace_split.md) |
| 34 | Where in the photo is the Ghana trace? | All through the cut-out, not its edge | Ghana eyelid TabPFN: whole 0.919, core 0.900, ring 0.893, both jump | [where](stage34_trace_location.md) |
| 35 | Is there a Ghana input set where TabPFN carries no trace? | No: redness-only TabPFN still jumps, steps and breaks under edits; only logistic regression passes | TabPFN redness: eyelids 0.876, nails 0.697, palms 0.779, all with the trace; logistic regression nails 0.637 passes | [redness](stage35_redness_check.md) |
| 36 | Does a model that can only say "less red = more anemic" beat the rule on Ghana? | No: it matches the rule and shows no trace on nails and palms; the free model's extra comes with the trace | forced: eyelids 0.62, nails 0.45-0.50, palms 0.58; free on the same numbers: palms 0.69-0.71 (jumps) | [forced](stage36_forced_redness.md) |
| 37 | Ghana eyelids: how much of TabPFN's score is TabPFN, how much the 29 numbers? Do age and sex help? Do the numbers that shouldn't carry paleness score? | Mostly the numbers (an MLP gets 0.87; TabPFN adds 0.05); age and sex help no model; the not-useful numbers nearly match paleness, with the trace | MLP 0.870, TabPFN 0.919 (+0.049 [0.023, 0.078]); age + sex: TabPFN -0.001; not useful 0.903 vs paleness 0.917 | [model vs features](stage37_model_vs_features.md) |
| 38 | Ghana eyelids: does the score pick out the sickest children better? How many anemic children do 20 tests per 100 catch? | No score is better for the sickest; TabPFN fills the tests well | TabPFN 0.919 -> 0.749 at Hb < 8; 20 tests: TabPFN 43%, rule 29%, random 20% | [presentation numbers](stage38_presentation_numbers.md) |
| 39 | Does any Ghana body site's score read how sick a child is, beyond the anemic/healthy folder? | No, on any site: TabPFN follows a folder-only line on eyelids, nails and palms | Hb < 8, TabPFN vs folder line vs follows Hb: eyelids 0.749 / 0.764 / 0.958; palms 0.713 / 0.734 / 0.928; nails 0.556 / 0.663 / 0.835 | [severity reference](stage39_severity_reference.md) |
| 40 | Do the folder-only line and the not-useful numbers pass clean data (India, Italy, Moscow) and catch planted traces? | Neither works alone; together with the jump test 12 of 24 plants caught | clean flagged: folder line 3 of 9 (Italy), not useful 2 of 9 (Moscow nails); caught 5 and 11 of 24 (jump test 10) | [check power](stage40_check_power.md) |
| 41 | Do the photo-edit test, the step at the cutoff and Hb inside the anemic group catch planted traces? | The step at the cutoff is the one useful check; the edits catch half of India's missed plants | clean flagged: step 0, edits 2, Hb inside 3 of 9; caught 17, 13, 7 of 24; all six together 20 of 24, 7 of 9 clean flagged | [plant power](stage41_plant_power.md) |
| 42 | Is the step at the cutoff solid, at other windows (1-3 g/dL) and on fewer people (95, 150)? | Its flags are, its catches aren't | clean flagged 0 of 9 at every window; plants caught 11, 8, 17, 16 of 24; on 95 Moscow people 46% of what 250 catch, on 150 65% | [step power](stage42_step_power.md) |
| 43 | Ghana: do hue and yellow-blue alone score like the paleness numbers? Does a model forced to read redness, saturation and brightness the pallor way beat the rule? | Not weird; the forced model matches the rule on every site | TabPFN hue + yellow-blue 0.823 / 0.598 / 0.786 vs paleness 0.917 / 0.775 / 0.862; forced 0.636 / 0.466 / 0.584 vs rule 0.650 / 0.493 / 0.597 | [three cues](stage43_three_cues.md) |

### Across sites (closed: explains why per-location models)

| Stage | Question | Answer | Number | Report |
|---|---|---|---|---|
| 5 | Does a Ghana model work on Eyes-Defy, and back? | No; only the untrained redness rule carries over | random forest 0.587, rule 0.835 | [cross-dataset](stage5_cross_dataset.md) |
| 10 | Why do the datasets differ? | The color gap between datasets is about 3.4x the anemia signal | healthy Ghana vs Italy 12.0 a* vs anemia 3.5 inside Ghana; dataset detector 0.99 | [populations](stage10_populations.md) |
| 11 | Can debiasing remove the country shortcut? | Fairer scores, not more accurate ones | no within-country gain | [debias](stage11_debias.md) |
| TabPFN | Does the best model (TabPFN) carry over? | No | Ghana -> Eyes-Defy 0.602 (rule 0.835) | [TabPFN transfer](tabpfn_transfer.md) |
| 14 | One model for all three countries? | Fine in Ghana, never beats the rule in India or Italy | Ghana 0.903, India 0.644, Italy 0.906 | [three countries](stage14_three_countries.md) |
| 15 | How many labelled local photos does a new country need? | 10-40 are not enough; Ghana needs about 80 | best at 40: Ghana 0.68 vs rule 0.65 | [few local](stage15_few_local.md) |
| 17 | Does an Hb-number model carry over (no cutoff problem)? | No; the Hb scale shifts between datasets | ranking India 0.66, Italy 0.67; Italy estimates 2.9 g/dL too low | [Hb across](stage17_hb_cross.md) |
| 18 | Can a few local Hb values correct it? | Fixes the average shift, not the ranking | see report | [Hb local](stage18_hb_local.md) |
| 19 | Do fingernail models carry between Ghana and Moscow? | No, in both directions | 0.38-0.58 | [nails across](stage19_nails_cross.md) |

### Combining photos and survey answers

| Stage | Question | Number | Report |
|---|---|---|---|
| fusion | What could an eyelid score add? (simulation, no paired data) | see report | [fusion](fusion_simulation.md) |

## Survey side: DHS answers

The reports are grouped by the question they answer, in the same order as Section 3 of
[docs/survey_analysis.md](../docs/survey_analysis.md).

### Start here

| Report | What it answers |
|---|---|
| [survey_analysis.md](../docs/survey_analysis.md) | the whole survey project on one page: data, cutoffs, results, limits |
| [three_country_summary.md](three_country_summary.md) | the latest results in plain language |

### 3.1 Data and cleaning

| Report | What it answers |
|---|---|
| [zimbabwe_data_cleaning.md](zimbabwe_data_cleaning.md) | plain language: how 4,944 Zimbabwe columns became 482 questions, and how blanks are handled |
| [zimbabwe_feature_selection.md](zimbabwe_feature_selection.md) | every cleaning rule, and the locked village split |
| [zimbabwe_screening.md](zimbabwe_screening.md) | each question on its own, and which questions repeat each other |
| [malawi_cleaning.md](malawi_cleaning.md), [zambia_cleaning.md](zambia_cleaning.md) | the same cleaning rules on the 2024 surveys |
| [figures/funnel.png](figures/funnel.png) | Trisha: women interviewed, tested and complete, per country |
| [malawi_screening.md](malawi_screening.md), [zambia_screening.md](zambia_screening.md) | the same single-question screen and repeat rule, per country |

Column-by-column detail: `zimbabwe_inventory.csv`, `malawi_inventory.csv` and `zambia_inventory.csv`
(every column, kept or dropped and why); `zimbabwe_univariate.csv` and the matching Malawi and Zambia files (each
question's strength on its own). They hold labels and summary statistics only.

### 3.2 How far do six routine questions get?

| Report | What it answers |
|---|---|
| [six_question_baseline.md](six_question_baseline.md) | 6 basic questions in Zimbabwe, next to the dummy and simple rules |

### 3.3 Can more questions, or better models, do better?

| Report | What it answers |
|---|---|
| [zimbabwe_feature_selection_methods.md](zimbabwe_feature_selection_methods.md) | plain language: exactly how the computer chose questions, and what it picked |
| [zimbabwe_summary.md](zimbabwe_summary.md) | the whole Zimbabwe analysis on one page, with links to every part |
| [zimbabwe_models.md](zimbabwe_models.md) | three ways of choosing questions vs. baselines (cross-validation) |
| [zimbabwe_final_test.md](zimbabwe_final_test.md) | the one-time locked-test score |
| [zimbabwe_repeated_cv.md](zimbabwe_repeated_cv.md) | the headline cross-validation numbers, with region baselines |
| [zimbabwe_hb_top10.md](zimbabwe_hb_top10.md) | the Hb ranking on the top 10 questions: does predicting Hb help on a short list? |

### 3.4 Is it better for the sickest women?

| Report | What it answers |
|---|---|
| [zimbabwe_severity.md](zimbabwe_severity.md) | moderate or severe anemia in Zimbabwe, pre-registered |
| [severity_curve.md](severity_curve.md) | how well the model picks out women below stricter and stricter Hb cutoffs, three countries |
| [severity_bands.md](severity_bands.md) | the same, by separate Hb band, and the lowest vs highest 10% / 20% of Hb, three countries |
| [severity_topk.md](severity_topk.md) | if only the top 20% / 30% by risk are tested, what share of each severity group is in it, three countries |

The other countries' moderate-or-severe results are in [three_country_comparison.md](three_country_comparison.md).

### 3.5 Does it work in other countries? and 3.6 Is the village split too harsh?

| Report | What it answers |
|---|---|
| [zimbabwe_transfer.md](zimbabwe_transfer.md) | the Zimbabwe model unchanged in Malawi and Zambia; recalibration on 200 local women |
| [three_country_comparison.md](three_country_comparison.md) | each country on its own, locked tests, home vs Zimbabwe-trained, random vs village split, calibration |
| [figures/rules_transfer.png](figures/rules_transfer.png) | Trisha: one-question rules vs the model in each country (numbers in README 3.5d) |

### 3.7 Supporting checks and exploratory variants

| Report | What it answers |
|---|---|
| [zimbabwe_tabpfn.md](zimbabwe_tabpfn.md) | TabPFN on the same folds |
| [zimbabwe_area_check.md](zimbabwe_area_check.md) | does it rank villages, or only repeat region? |
| [zimbabwe_blank_sensitivity.md](zimbabwe_blank_sensitivity.md) | did the 70%-blank rule throw away signal? |
| [zimbabwe_hb_sources.md](zimbabwe_hb_sources.md) | where the Hb ranking's gain comes from; tests saved per 100 women |
| [zimbabwe_hb_vs_class.md](zimbabwe_hb_vs_class.md) | predicting Hb vs. yes/no; what the model leans on; budget curves |
| [zimbabwe_exploratory.md](zimbabwe_exploratory.md) | four pre-registered exploratory variants (none is a headline) |
| [chemhaka_replication.md](chemhaka_replication.md) | does the published survey model (Chemhaka et al. 2025) hold up when SMOTE is kept out of the test set? |
| [covariates.md](covariates.md) | do village covariates (malaria, bed nets, rainfall, travel time, night lights) add anything? Zimbabwe, Malawi, Zambia |
