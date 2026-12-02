# Final research package and v5 experiments

## Research outcome

The defensible point-forecast default remains the observed Yahoo CL=F futures quote. The original v3 predeclared development procedure selected that benchmark, and the new revised-data physical experiment also selected it under the stricter v5 rule. The latter is exploratory because EIA's historical workbook contains current-vintage values and estimated release dates. The archive returned HTTP 403 during collection, so the required first-release physical comparison has not been completed. The final configuration is conditional on that unresolved audit. No prospective forecast has been recorded or scored.

| Model | Validation MAE | Test MAE | Follow-up MAE |
|---|---:|---:|---:|
| Futures | 3.98 | 8.40 | 8.36 |
| Original LSTM | 3.95 | 9.11 | 8.16 |
| v2 risk regression | 4.15 | 8.25 | 8.32 |
| v4 two-part direction and size | 4.04 | 8.48 | 7.76 |
| v5 financial correction, revised-data comparison dates | 4.04 | 8.36 | 7.81 |
| v5 financial plus inventory and flows, revised-data comparison dates | 4.08 | 7.85 | 7.95 |

All values are dollars per barrel on 395, 229 and 35 shared origins respectively. The v5 physical comparison uses estimated publication dates and revised data, so it is not a strict point-in-time evaluation. It is an indication for further research rather than a defensible historical trading result. The validation, test and follow-up dates have been repeatedly examined throughout the project.

## New physical experiments

Four predeclared corrections use lagged quote signals, then add inventory anomalies, physical flows, or both. Crude, gasoline and distillate stocks are expressed as changes and deviations from the average of reports approximately one, two and three years earlier. Production, imports, exports and refinery inputs produce a contemporaneous U.S. supply balance, stock-flow discrepancy, and changes. Stock series are converted to million barrels and flows to thousand barrels/day before producing daily implied build in million barrels/day. Models are ridge regressions on the 20-session spot-minus-futures residual, fitted using training-only robust scaling and a 14-calendar-day label buffer. See physical.py and experiment.py.

The 2017–2020 development mean annual MAEs were $4.56 for futures, $4.49 for financial inputs, $4.57 for stocks, $4.65 for flows and $4.70 for the full physical model. The predeclared rule required at least three annual wins and $0.10 mean improvement over futures. No model qualified. In the already inspected test period, adding inventories to the financial model improved MAE by about $0.50; it raised error by $0.03 in validation and $0.03 in follow-up. This motivates a real-vintage replication. [Scores](physical_scores.csv) · [Feature-group comparisons](physical_ablation.csv) · [Chart](physical_comparison.png)

The archive collector reads original release dates and table-1 numeric reports and saves each URL and SHA-256 digest. Because EIA denied access during retrieval, first_release_reports.csv and the first-release trained physical models are absent. The available workbook was used for revised_reports.csv and revised_inputs.csv only. Report-age checks and a strict day lag do not recover unobserved historical revisions. The tool validates minimal coverage before writing an archive dataset; schema and missing-report audits are still necessary after access is restored.

## Structured language signals

We ran a fixed, locally hosted November 2024 model on 86 dated EIA headlines published after its release. It estimated three-way supply and demand effects for each headline with balanced answer positions. Quantitative ridge models used means of those scores and the number of headlines in the preceding 30 days; each headline predates its forecast origin. Direct LLM forecasts from the existing 90-origin study, a simple headline-count model, futures and the v3 quantitative model are controls. The first fit used only 2024–early 2025 samples whose labels had matured before its cutoff; each later fit has a 14-day label buffer. The resulting training samples are small. A retrospectively tagged news archive, uncertain headline revisions, sparse government reporting, small model capacity and an unvalidated probability decoder all limit conclusions. Severity, duration, uncertainty and catalysts are not independently measured in this experiment.

On 46 sampled test origins, futures MAE was $8.314, headline count $8.286, extracted supply/demand $8.137, and direct LLM forecast $8.291. Adding extracted signals to the v3 regression gave $8.156 versus $8.260 for the regression alone. Compared with a count-only correction to that regression, the gain was $0.002. A four-origin block-bootstrap interval for the latter gain was −$0.41 to +$0.40. The 21 development and seven follow-up origins do not establish consistent improvement. [Scores](event_scores.csv) · [Uncertainty](event_uncertainty.csv) · [Inputs and event log](events.json)

## Magnitude and tail analysis

Training contained 3,378 eligible pre-2024 spot-minus-futures outcomes. Only 13 were above +$20 and 21 were below −$20. The 99th percentile was +$15.96 and the 1st percentile −$18.18. The v3 and v5 ridge fits clip training residuals to the 1st–99th percentiles and use regularization proportional to training count. Those choices stabilize estimates but necessarily limit the influence of rare shocks; they cannot infer a future event from absent predictors.

On the 69 test origins whose absolute futures error exceeded the fixed development-period 90th percentile ($8.74), average magnitude was $20.52 and 65.2% were upside errors. These origins overlap and are not 69 independent shocks. The v4 direction/size analysis found actual positive errors averaged $9.84 while its conditional estimate was $6.26. Its volatility-scaled interval, trained on earlier data, improved coverage from 67% to 80% on test, with width rising from $15.82 to $28.09. Its interval score of 47.48 beat the fixed-dollar benchmark's 54.27; the v2 interval scored 49.19. Prior v4 research records retrospective, sourced explanations of the February–March 2026 shock and other non-overlapping episodes. [Tail summary](tail_training.csv) · [Regimes](regime_summary.csv) · [Interval scores](../model_v4/interval_scores.csv) · [Failure cases](../model_v4/README.md)

## Prospective evaluation

The declared protocol is in PROTOCOL.md and the machine-readable frozen decision is final_config.json. The forecast command accepts a one-row CSV with origin, observed_at, yahoo_cl, oil_vol and oil_vol_observed_at. Both timestamps require timezone offsets. It accepts only the current New York date, a futures observation at or after 17:00 New York time, and oil volatility observed before the origin. It records the input and configuration hashes and creates a new origin file exclusively. It does not fetch market inputs or authenticate a vendor: the operator must retain the source evidence and verify the supplied close is final. Use --record to actually freeze an entry. No existing outcome has been backfilled.

score_ledger requires an existing record and a dated observed WTI price CSV. It uses the 20th subsequent nonmissing price and stores a separate outcome with source and forecast hashes. The user must verify the supplied file's trading calendar and missing observations; 20 observed rows can differ from 20 trading sessions. Scores are retrospective only once the target has matured. Neither the software nor the configuration establishes forecast performance.

## Reproduce and audit

Install the dependencies in model_v4/requirements.txt. python results.py rebuilds all existing v3, v4 and v5 tables and charts from saved outputs without paid APIs or retraining. The original notebook and prior outputs remain in place. To rerun v5 retrospective experiments from the committed snapshots:

    python -m model_v5.revised_data
    python -m model_v5.physical --revised
    python -m model_v5.experiment --revised
    python -m model_v5.event_model
    python -m model_v5.analysis
    python -m model_v5.event_uncertainty
    python -m model_v5.report
    python -m unittest model_v5.test_replay

Rerunning headline extraction requires the pinned model described in model_v3/manifest.json and python -m model_v5.extract_events. The model weights are downloaded separately and not committed. Original prompts and choice scores are in events.json. The 80% interval state is model_v4/fixed_scale.json. Quantitative training parameters and input snapshots are archived in revised_trained.json, revised_inputs.csv and event_weights.json.

When EIA archive access is restored, run python -m model_v5.download_eia and python -m model_v5.physical, audit coverage and schema changes, then python -m model_v5.experiment. Only that first-release experiment can complete the v5 selection protocol as originally written. A new prospective evaluation remains necessary regardless of retrospective results.
