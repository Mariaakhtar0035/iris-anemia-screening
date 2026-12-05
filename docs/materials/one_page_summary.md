# IRIS: non-invasive anemia risk screening

**Maria Akhtar, Jaineel Modi, Qusay Qadir, Trisha Raj** · Mentors: Ryan Almasi, Avery Ma, Sana Tonekaboni ·
RBC Borealis *Let's SOLVE it*, fall 2026 · Code: https://github.com/Mariaakhtar0035/iris-anemia-screening

**The problem.** A clinic has 100 women waiting and 20 blood tests. About 31 of them are anemic (WHO 2025: 30.7% of
women aged 15-49). Test 20 at random and you find about 6. Anemia can only be confirmed with a blood test, and many
clinics can't test everyone.

**Our goal.** Decide who gets tested first, using two things a clinic already has: a few survey questions and a phone
photo of the inner eyelid. This is triage. It does not replace the blood test. Published models report 0.81 AUROC from
survey answers and up to 98.5% accuracy from eye photos. We checked whether those numbers hold on people and places the
model has never seen. (AUROC: 0.5 is a coin flip, 1.0 is perfect.)

**Survey: DHS Zimbabwe 2015, Malawi 2024, Zambia 2024; 26,094 women with a blood test.**
- **The published 0.81 didn't hold.** The paper created synthetic patients (SMOTE) before splitting into training and
  test sets, so near-copies of training women ended up in the test. When we split first and tested on real women only,
  it scored 0.55, below a rule that uses region alone (0.56).
- **More questions and bigger models barely helped.** From 6 basic questions to all 482 usable ones, and from logistic
  regression to gradient boosting and TabPFN, AUROC stayed between 0.58 and 0.62 on villages the model never saw.
- **It works the same in other countries.** The 6-question model trained on Zimbabwe scored 0.57 in Malawi and Zambia,
  unchanged, 9 years later. Models trained on each country's own women did no better.
- **It is best at finding the most anemic women:** about 0.67 for moderate or severe anemia (Hb < 10 g/dL) in all
  three countries.
- **In the clinic:** testing the 20 highest-risk women finds about 9 of the 31 anemic women instead of 6. For moderate
  or severe anemia it finds 38% of cases, nearly twice what random testing finds.

**Eyelid photos: CP-AnemiC, children in Ghana aged 6 months to 5 years.**
- **The published result was inflated.** 212 of the 710 photos were exact copies saved under new IDs, so the same photo
  was in training and test. We reproduced the paper's 84.8% accuracy (we got 85.1%). With no photo on both sides it
  fell to 77.5%. When we added adult photos from India and Italy, the model learned which country a photo came from,
  not how pale the eyelid was.
- **Color numbers beat vision models.** On the 388 photos with no copy, vision models reading the raw image (DINOv2,
  ViT, the eye-trained VisionFM) scored 0.69-0.79. Turning each photo into 29 color numbers (redness, brightness,
  saturation and others) and feeding them to a table model scored 0.68 with logistic regression, 0.87 with a small
  neural network (MLP) and 0.92 with TabPFN. An untrained "less red = anemic" rule scored 0.65. Age and sex didn't help.
- **The 0.92 is not all anemia.** The score jumps right at the Hb cutoff instead of rising as Hb falls, so part of what
  it reads is how the anemic and healthy photos were stored and processed. Trained on Ghana and tested on adults in
  India and Italy, TabPFN fell to 0.60, below the untrained rule (0.84). On fingernail photos taken in one light box
  (adults in Moscow), a simple model reached 0.82 with no such shortcut.

**What held us back: the data, more than the models.** Survey questions carry little information about anemia (about
0.6 in every country). Photos taken with different light and cameras have different colors. No dataset has the survey
answers, the photo and the blood test for the same person, so we couldn't test combining them.

**Next steps.** (1) Collect the survey answers, an eyelid photo and a blood test from the same people in one visit,
with every photo taken in the same light, on the same camera, with a color card in the frame. (2) Test with clinics in
different regions. (3) Write both halves up as one paper.

**What we're sharing.** Public code with 153 tests that run on every change, one config file per analysis, 75 reports
with a 95% confidence interval on every number, and full write-ups for both halves. Two demos run each side's pipeline
and its main pitfall on made-up data, with no dataset needed. No patient photos or survey records.

*Anemia cutoffs: DHS women Hb < 12.0 g/dL, or < 11.0 if pregnant, adjusted for altitude and smoking (the survey's own
label). Ghana children Hb < 11.0. India and Italy adults use the WHO cutoff by sex. Moscow adults < 12.0 for everyone,
because that dataset records no sex. Research code only, not a medical device.*
