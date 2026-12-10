"""DHS survey models for anemia risk (Zimbabwe 2015, Malawi 2024, Zambia 2024).

Run each module from the repo root as python -m src.survey.<name>, in this order; later ones read what earlier ones save.

Stages 7-8, the first baselines (their own cleaning in build_dataset):
  audit              setup check, no reported number
  build_dataset      data
  train_baselines    Stage 7 result
  transfer           Stage 8 result

Stage 29, Zimbabwe feature selection from scratch:
  select_features    data: cleaning and the locked test split
  screen_features    data: single-question screen and the repeat rule
  select_models      result (Step 5)
  final_test         result, locked test (Step 6; already used, never score new models on it)
  tabpfn_cv          supporting check (Step 7; needs TABPFN_TOKEN in .env)
  repeated_cv        headline CV numbers (Step 8a)
  severity           second target, moderate or severe (Step 9)
  area_check         supporting check (Step 8b)
  blank_sensitivity  supporting check (Step 8c)
  hb_sources         supporting check (Step 8d)
  hb_vs_class        supporting check (Step 8e)
  exploratory        exploratory variants (Step 10)
  hb_top10           supporting check (Hb ranking on the top 10 questions; reads repeated_cv's cached folds)

Trisha's checks (on the six-question pipeline of Stages 7-8; need build_dataset's tables):
  funnel             data funnel: women left at each cleaning step, per country
  within_country     supporting check (bigger models on the 6 questions: overfit test, each country on its own)
  rules_transfer     supporting check (simple testing rules vs the Zimbabwe model across countries)

Stage 30, each country on its own:
  select_features malawi, screen_features malawi, select_features zambia, screen_features zambia    data
  countries          result
  severity_curve     supporting analysis (AUROC against stricter Hb cutoffs; reads countries' saved predictions)
  severity_bands     supporting analysis (AUROC by Hb band and at the extremes; reads the same predictions)
  severity_topk      supporting analysis (share of each severity group inside the tested top 20% / 30%; same predictions)

Stage 31, village geospatial covariates (Zimbabwe; needs data/raw/dhs/zimbabwe/ZWGC72FL/ZWGC72FL.csv):
  covariates         result (cross-validation only; reads Stage 30's saved predictions)

Comparison with published work (needs the Zimbabwe locked split from select_features):
  chemhaka_replication  supporting check (Chemhaka et al. 2025: SMOTE before vs after the split; cross-validation only)
"""
