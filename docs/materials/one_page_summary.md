<p align="center">
IRIS: Non-Invasive Anemia Risk Screening - Summary Report<br>
RBC Borealis Let's SOLVE it Program, Fall 2026<br>
Maria Akhtar, Jaineel Modi, Qusay Qadir, Trisha Raj<br>
Mentors: Ryan Almasi, Avery Ma, Sana Tonekaboni
</p>

The formatted one-page version is [one_page_summary.pdf](one_page_summary.pdf). This file has the same text.

### I. Background

About one in three women aged 15-49 has anemia (30.7%) [1]. Confirming it takes a blood test, and many clinics cannot
test everyone. A clinic with 100 women and 20 tests that picks at random finds about 6 of the 31 anemic women.
Published models report strong results from routine survey answers [2] and from eyelid photos [3, 4]. We asked whether
these two signals can decide who gets tested first, and whether the published results hold on people and places the
model has never seen. AUROC, used below, is the chance that a model ranks an anemic person above a non-anemic one
(0.5 = coin flip, 1.0 = perfect).

### II. Key Findings

A. **Both published results were inflated by leakage.** The survey model created synthetic patients before splitting
the data, so near-copies of training patients reached the test set. Tested on real women only, its AUROC fell from 0.81
to 0.55. In the eyelid dataset, 212 of 710 photos were duplicates. With no photo in both training and test, accuracy
fell from 84.8% to 77.5%.

B. **Survey answers give a weak but consistent signal.** Across 26,094 women in Zimbabwe, Malawi and Zambia [5], AUROC
stayed between 0.58 and 0.62 with 6 questions or with 482. A model trained in Zimbabwe scored 0.57 in Malawi and Zambia
without retraining.

C. **The survey score helps a clinic choose who to test.** Testing the 20 highest-risk women out of 100 finds about 9
anemic women instead of 6. For moderate or severe anemia, it finds nearly twice as many as random testing.

D. **On Ghana eyelid photos, color measurements beat image models, but not all of the signal is anemia.** Twenty-nine
color measurements per photo, read by a tabular model (TabPFN), reached 0.92, against 0.69-0.79 for image models and
0.65 for a simple redness rule. Part of the 0.92 comes from how the photos were stored, not from paleness, and it fell
to 0.60 on adults in India and Italy.

### III. Implications

Check screening models for leakage before trusting them: split the data before any resampling, and keep duplicate
photos on one side of the split. A few survey questions can help a clinic decide who to test first, but they cannot
rule anyone out. Eyelid photos need standard capture (same light, same camera, a color reference in the frame) before a
photo model can be trusted at a new site.

### IV. Next Steps

Collect survey answers, an eyelid photo and a blood test from the same people at one visit; test with clinics in
different regions; publish both parts as one paper.

### V. Project Materials

Code with 153 automated tests, two runnable demos and full write-ups are at
https://github.com/Mariaakhtar0035/iris-anemia-screening (questions: open an issue there). No patient photos or survey
records are shared.

*Anemia: women, hemoglobin below 12.0 g/dL (11.0 if pregnant), adjusted for altitude and smoking; Ghana children,
below 11.0 g/dL. Research code only; not a medical device.*

### References

1. World Health Organization. *Global anaemia estimates, 2025 edition* (2025).
2. Chemhaka et al. *Discover Public Health* 22, 142 (2025).
3. Appiahene et al. *Medicine in Novel Technology and Devices*, 100244 (2023). CP-AnemiC dataset.
4. Ramos-Soto et al. *Scientific Reports* 15, 44142 (2025).
5. The DHS Program. Demographic and Health Surveys: Zimbabwe 2015, Malawi 2024, Zambia 2024.
