# Project materials

Everything team IRIS made for RBC Borealis's *Let's SOLVE it* program (fall 2026), in one place. The final deliverables
are due 2026-12-10.

**Team:** Maria Akhtar, Jaineel Modi, Qusay Qadir, Trisha Raj. **Mentors:** Ryan Almasi, Avery Ma, Sana Tonekaboni.

## Final deliverables

| Deliverable | Where | Status |
|---|---|---|
| One-page summary of the final presentation | [one_page_summary.pdf](one_page_summary.pdf) (same text: [one_page_summary.md](one_page_summary.md)) | one page, Times New Roman, past-team layout; for the team to check |
| Public code repository | https://github.com/Mariaakhtar0035/iris-anemia-screening | done |
| Tests | [tests/](../../tests): 153 unit tests on made-up data, run by CI on every push with `ruff` | done |
| Proof of concept | `python -m src.demo.eyelid` and `python -m src.demo.survey`: each side's pipeline and its main pitfall on made-up data, no dataset needed ([README](../../README.md#proof-of-concept), [src/demo/](../../src/demo)) | done |
| Final presentation slides | [IRIS_final_presentation.pdf](IRIS_final_presentation.pdf), 20 slides; the speaker notes are in the team's Google Slides deck | done |

## Write-ups

| What | File |
|---|---|
| Landing page: the question, key results on both sides, how we kept the numbers honest | [README.md](../../README.md) |
| Image side, written as a paper | [docs/image_analysis.md](../image_analysis.md) |
| Survey side, written as a paper | [docs/survey_analysis.md](../survey_analysis.md) |
| Draft paper section: the photo-handling trace and the checks that catch it | [docs/paper_section_trace.md](../paper_section_trace.md) |
| Every image-side strategy in plain language: why, what happened, did it work | [PROGRESS.md](../../PROGRESS.md) |
| Predicting the Hb number, for readers new to machine learning | [docs/hb_experiments_explained.md](../hb_experiments_explained.md) |
| The mentors' eyelid suggestions and our answers | [docs/eyelid_followup.md](../eyelid_followup.md), [reports/mentor_followup_eyelid.md](../../reports/mentor_followup_eyelid.md) |
| Talk outline, image side | [docs/talk_outline_image_side.md](../talk_outline_image_side.md) |
| Every report (75), by question | [reports/README.md](../../reports/README.md) |
| Where the data comes from and how to get it | [DATA.md](../../DATA.md) |
| Survey stage numbers and old file names | [CHANGELOG.md](../../CHANGELOG.md) |

## Key figures

| Figure | Shows |
|---|---|
| [replication.png](../../reports/figures/replication.png) | the published eyelid results vs our reruns with no photo on both sides |
| [stage9_learning_curves.png](../../reports/figures/stage9_learning_curves.png) | Ghana eyelids: every model as training photos grow |
| [stage39_severity_reference.png](../../reports/figures/stage39_severity_reference.png) | Ghana: the score follows the anemic/healthy folder, not how low Hb is |
| [clinical_pr_curves.png](../../reports/figures/clinical_pr_curves.png) | the clinic view: precision-recall curves for every eyelid model |
| [six_question_budget.png](../../reports/figures/six_question_budget.png) | survey: anemic women found vs share tested |
| [zimbabwe_transfer_calibration.png](../../reports/figures/zimbabwe_transfer_calibration.png) | survey: the Zimbabwe model unchanged in Malawi and Zambia |
| [rules_transfer.png](../../reports/figures/rules_transfer.png) | survey: one-question rules flip across countries, the model doesn't |
| [severity_curve.png](../../reports/figures/severity_curve.png) | survey: AUROC as anemia gets more severe |
| [fusion_simulation.png](../../reports/figures/fusion_simulation.png) | survey + photo combined (simulation) |

## Not in the repository yet

Send these and they go here:

- [ ] **The Chemhaka replication** (survey). It is on branch `maria-chemhaka-replication` and needs a pull request to
      `main`.
- [ ] **Optional:** the talk scripts, and the weekly mentor update docs exported as PDF.

In the PDF, slide 13's eye photo is covered by an "Input" box and the slide is flattened to one image, so the photo
is not in the file. The two Ghana eyelid cut-outs on that slide stay (CC BY 4.0, credited on the slide).

**Never add:** patient photos (including the photo grid), survey records, per-person results, model weights or
anything under `data/` or `results/`. CI fails if `data/` or `results/` is tracked.
