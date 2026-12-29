# DelayLens R3 Model Lab — research candidate
Preserves Overview, Review Queue, Predict, Train markup byte-for-byte. Built-in model.joblib, report.json, training-example.csv and custom training unchanged. No live deployment.

Evidence observatory: source DOI and license, verified source hash, chronological split and embargo counts, raw-label disagreements, model comparison, calibration bins and descriptive gap, actual historical error viewer with fresh /api/predict replay and export, all 101 stored capacity policy points, human-visible uncertainty, subgroup and reproducibility passport.

## Experiments
Reproducible scripts: model_challenger_experiment.py (six new candidates and original; validation-only selection by mean late captures across fixed budgets), feature_experiment.py (three enriched variants). Run fetch_data.py first to get checksum-verified filtered CSV. No raw source or personal fields in archive. Source dataset cited in report.json. challenge_report.json, feature_challenge_report.json, and research_challenger.joblib are actual artifacts. The experimental artifact is not served by production inference, requires extra order-time features, and must not be promoted without input-schema review and independent prospective validation.
- Original ML 2,722; rule 2,726; enriched challenger 2,817 under the exact same 2,859 review budget. +91 over rule, +95 over original; AP 0.860 vs 0.837 original and 0.788 rule; Brier 0.174 vs 0.188 original. Selection on validation only.
- Historical test has already been inspected; no new independent test. Descriptive paired weekly block bootstrap of fixed selected sets (-239 to +410), spans zero, not proof of future significance. No causal savings/avoided delays claims. Data from one dataset.
- 21 enriched subgroup/time rows, minimum 100 each; single-label AP undefined. Fixed-global-budget subgroup selection differences are not equal subgroup capacity comparisons.
- First benchmark keeps original model; enriched challenger is a research-only pathway. Real feature availability and mapping require product validation.
## Verification
40 unit/API tests; new lab browser runs at 1440/390/320: 7 fixed capacity checks, actual API score replay across sample classes, export contents, subgroup/calibration, full cross-page input reuse, overflow and JS error checks. Original desktop/mobile full end-to-end queue, prediction, model lab and custom model training workflows passed. Earlier approved markup and original model/report hashes verified identical.
