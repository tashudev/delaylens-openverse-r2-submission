# DelayLens v0.4
**Predict shipment delays before they happen.** An original prototype for OpenVerse '26.
 
DelayLens ranks orders by the likelihood that recorded shipping duration exceeds the scheduled duration. It helps a small operations team prioritize at-risk shipments instead of reacting to delays after the fact.

## Run the trained prototype
Python 3.12 recommended. No GPU, API key, paid service or database is required.

```sh
python -m venv .venv
source .venv/bin/activate  # Mac/Linux
python -m pip install -r requirements.txt
python -m uvicorn app:app --port 8000
```

Open http://localhost:8000. Four working sections: Overview (actual risk grid and capacity policy), Review queue (CSV import, ranked allocations, two prioritization strategies, filter and exported CSV), Predict (individual score), Model lab (training and holdout evidence). The included model is a locally generated, compressed scikit-learn artifact; load only this trusted bundle. Select shipment mode, market, region, basket value, quantity and order calendar features; use the historical demo rows to replay predictions. The API also accepts batches of up to 250 shipments at `POST /api/batch`. Interactive API docs at `/docs`.

## Real data and experimental protocol
- Source: [DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS, version 5](https://data.mendeley.com/datasets/8gx2fvg2k6/5), Constante, Silva & Pereira (2019), DOI 10.17632/8gx2fvg2k6.5, **CC BY 4.0**. Download mirror normalized CRLF matches the official SHA-256.
- 180,519 order lines aggregated into 65,752 unique orders. Only approved historical shipment/order fields are retained; no customer identifiers, names, emails, passwords, addresses or raw CSV are distributed.
- Outcome is whether recorded shipping duration exceeded scheduled shipping duration. 1,650 orders had a different source risk flag; the flag is not used as target or feature. This is not guaranteed end-to-end delivery ETA.
- Date-ordered train (41,420), validation (9,274), test (14,295), with seven-day embargoes. Training preprocessing fitted on train; champion chosen by validation average precision; F1-maximizing review threshold subject to 35% validation review budget.
- Logistic regression vs histogram gradient boosting and historical prevalence baseline. Final evaluation on untouched dates. No synthetic model numbers.
- Gradient boosting: held-out PR-AUC **0.837**, F1 **0.671**, top-20%-ranked precision **95.2%** (vs 57.8% prevalence). Logistic regression has slightly higher held-out PR-AUC, but was not chosen using test data. See report.json for exact results.
- Measured CPU inference latency, batch throughput, training duration, process memory, model size, validation learning curve and feature permutation importance. Throughput excludes HTTP traffic; timing varies by hardware. Replay data is historical, not live.
- Single source, historical dataset, market drift and label limitations: not validated on independent companies; no claim of production savings, causal impact, or future guarantee.

## Reproduce 
```sh
python fetch_data.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python train.py
python analysis_policy.py
python decision_policy.py
python custom_training.py
python -m unittest -v test_app.py test_operations.py test_decision.py test_custom.py
```
The original source is read in memory and only allowlisted columns reach the filtered CSV. The mirror hash is verified against the original after normalizing CRLF. The raw source is not included. The model, report and test sample are derived from the attributed CC BY 4.0 dataset.
 
## QA status
36 automated tests passed on Mac. Desktop (1440×1000) and mobile (390×844) browser walkthroughs passed: 80 historical orders imported, 28 allocated, CSV and audit JSON downloaded and inspected, actual validation-selected adaptive decision and input drift report, actual single-order inference, model lab visible, no layout overflow or JS page errors. JavaScript syntax check passed. The app is running locally, not publicly deployed or submitted.

## Round 1 idea submission
OpenVerse '26 Round 1 requires an idea/problem statement, not finished deployment. Use Proposal.md as a draft, adapt to the event's actual form/rules and disclose AI assistance truthfully; submit yourself before the deadline. Round 2 is PPT/prototype, Round 3 repo/live demo/video. 

## Capacity-aware operations
The risk ranking allocates exactly the available reviewer slots, with deterministic ID tie-breaking. An optional value-weighted priority is explicitly a heuristic, not expected financial loss. The historical policy curve reports late cases caught and missed across review capacities, including a train-only shipping-mode rate baseline and random expected selection. The model has held-out PR-AUC 0.837 compared with 0.788 for the shipping-mode rule; at 20% allocation, however, the rule catches four more recorded late cases than the full model. Honest comparison prevents overstating incremental operational value. The calibration audit is observational, not independent deployment validation. Local Mac benchmark p95 2.9 ms for single-row model inference including preprocessing (non-HTTP); batch rate ~384k rows/s on the same run, not API throughput or a service capacity promise. Use your own data only after independent validation.

## Adaptive decision engine and data health
For every integer review capacity from 0–100%, choose the ML ranking only when the validation set identifies at least two extra late cases and at least 0.5 percentage points more per reviewed order than the simple mode-rate ranking. Otherwise use the simpler rule. Exact top-k allocation enforces reviewer slots. Test-period outcomes never choose a strategy. The rule was selected in 99 of the 101 capacity settings; the full model's improved PR-AUC did not consistently translate into better capacity-limited triage. At 20%, the adaptive policy caught 2,726 historically late cases (95.35% precision), compared with 2,722 using the full model. These are retrospective rankings, not prevented delays. Models still score shipments for transparency, even if the simple rule ranks them. Independent prospective validation remains necessary because the historical test period was inspected during product development.
Each CSV batch computes Jensen-Shannon divergence for categorical distributions and numeric quantile bins versus training, plus outside-training-range counts. Watch/high thresholds 0.10/0.25 are descriptive heuristics, not validated alarms; small batches are noisy. An exportable audit JSON records the input and model SHA-256 digests, policy basis, capacity, drift, and actual batch processing time without including the original CSV or personal identifiers.

## Custom training lab
The Train tab accepts a labelled CSV of 300–5,000 non-personal historical shipment records. The included 2,400-row demonstration is a sampled, anonymized aggregate from the same attributed DataCo source; it is not independent customer data. Validates schema, unique IDs, category count, date coverage, outcome ranges, and chronological splits. A seven-day embargo plus label-maturity check keeps future outcomes from leaking into earlier train/validation periods. Actual shipment duration is used for target construction only; inference accepts pre-dispatch features. Logistic regression and histogram gradient boosting are fitted on the submitted data, selected by validation PR-AUC and compared with a train-only shipping-mode rule. The selected model remains in memory for one hour; max three experiment sessions, one training job at a time. The operational default model is not overwritten. Custom predictions identify unseen categories and allow artifact and metric report downloads. No external API or raw uploaded-file persistence. In production, require independent prospective validation and stronger auth/resource limits before public exposure.
The complete desktop and mobile browser walkthroughs pass: initial batch import, adaptive rank and audit, single scoring, new training on 2,400 rows, inference from that new artifact, metric export and artifact SHA-256 verification.
