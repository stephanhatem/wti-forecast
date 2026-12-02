# WTI forecasting project change summary

Research through the model_v4 uncertainty and regime study on December 1, 2026. The previous v3 research snapshot is commit `3646f1b`.

The project asks whether a model can predict the Cushing WTI spot price 20 trading sessions ahead more accurately than today's spot price or crude oil futures. The original submission compared an LSTM and an LLM. Later work filled a gap in the futures benchmark, trained new quantitative models, tested the LLM with a historical checkpoint, and made the results reproducible offline. Several models improved on the original LSTM in the test period. Futures remained the choice of the predeclared v3 selection rule.

## What changed

| Stage | Change | What it established |
|---|---|---|
| Original submission | Combined daily EIA WTI and Brent prices with weekly U.S. supply, inventory and refinery reports. Built persistence and futures baselines, trained an LSTM on 60-session windows, and cached GPT forecasts for 20 validation dates. Added MAE, RMSE, directional accuracy and forecast charts. | On the 20 shared dates, persistence had $3.72 MAE, the LSTM $3.78 and GPT $3.75. EIA futures ended in April 2024, limiting the market comparison. |
| Futures coverage and first feature experiment | Added a Yahoo Finance downloader for the rolling WTI quote (CL=F). Matched quotes by date, kept them separate from EIA's numbered contracts, and removed the LSTM's unrestricted price forward-fill. Added trailing dollar changes, volatility, the Brent spread and changes in weekly fundamentals. | Yahoo covered all 395 validation and 229 test origins. Change features reduced validation LSTM MAE from $3.95 to $3.93, although directional accuracy fell. |
| First futures-based model | Trained a ridge regression to predict the difference between future spot and today's futures quote. Compared specifications on six historical folds. | The futures-minus-spot spread alone won that comparison. Test MAE fell to $8.33, close to the $8.40 from using the quote directly. |
| Expanded v2 research | Added gasoline, heating oil, the dollar index, Brent futures and oil implied volatility. Compared robust regression, shallow trees, inventory features, quarterly refits and ensembles. Trained single- and multi-horizon LSTMs across eight historical years and three seeds. Saved the selected network weights and regression parameters. | The LSTM that jointly learned 5-, 10- and 20-session outcomes led the historical sequence study. The simpler risk regression had lower test MAE. Both tended to underpredict. [v2 experiments](model_v2/README.md) |
| v3 quantitative research | Added copper, Treasury yield changes and equity volatility. Tested smaller futures corrections, extra weight on large misses, a direction classifier, a monthly adaptive ensemble and a quote-only regression. Added feature-group ablations and individual-variable importance checks. | Futures won the 2015–2019 development folds at $3.96 mean annual MAE versus $4.03 for the best learned candidate. Corrections helped on the 2020–2023 audit and some later periods. No feature group improved every split. [v3 research](model_v3/RESEARCH.md) |
| v3 LLM experiments | Used a pinned November 2024 SmolLM2 checkpoint locally. Compared trend and structured market prompts against the same futures anchor, rotated answer positions, tested hybrids, and ran a neutral-prompt control. Saved all prompts and scores. | The original GPT blend looked promising on 20 dates. The structured local LLM reduced the quantitative model's accuracy on the 12 sampled test dates after the local checkpoint was published. |

## Latest stage: forecasting risk, magnitude and news

The v4 study preserved the earlier point-forecast benchmarks and examined what a model can say about the range of outcomes around the futures quote. For frozen fits, only labels observed more than 14 calendar days before January 2024 entered training. The largest test-period failure was the upside magnitude: when spot settled above futures, the two-part model predicted a $6.26 average upside against $9.84 realized. Its expected frequency of upside outcomes was 59.5%, close to the observed 57.2%.

| Test result (229 shared origins) | Futures or historical baseline | v4 result |
|---|---:|---:|
| Point MAE | Futures $8.40 | Sign with fixed sizes $8.27; sign with predicted sizes $8.48 |
| Signed price bias | Futures −$2.87 | Sign with predicted sizes −$1.44 |
| 80% interval coverage | Fixed dollar errors 67% | Frozen volatility-scaled errors 80% |
| Mean interval width | Fixed dollar errors $15.82 | Frozen volatility-scaled errors $28.09 |
| Brier loss for a spot move of at least $10 | Historical frequency 0.238 | Rolling implied-move estimate 0.202 |

The rule learned from earlier years kept futures in ordinary volatility and applied the model only under stress. Its gain changed sign across periods. High volatility more consistently indicated the need for a wider interval than a directional adjustment. In the expanded local LLM evaluation, 90 origins postdated the checkpoint. On the 46 sampled test dates, adding strictly earlier EIA headlines improved the fundamentals prompt by $0.012/barrel. Most of the apparent hybrid benefit could be reproduced by blending the quantitative forecast with unchanged futures.

The [v4 study](model_v4/README.md) documents the models, source-dated analyses of shock episodes, uncertainty and replay commands. [Risk comparison](model_v4/risk_scores.png) · [Forecast interval chart](model_v4/test_intervals.png) · [Point scores by volatility regime](model_v4/point_scores.csv) · [LLM results](model_v4/language_scores.csv)

### Current progress and remaining work

- The direction and magnitude models, quantile forecasts, volatility-dependent intervals and large-move probabilities have been trained and saved. Replaying the saved parameters reproduced 2,837 forecast rows. The 90-origin LLM experiment and its dated headline references are saved as well.
- On the 46 sampled test dates, futures MAE was $8.31, the market-information LLM prompt was $8.30, and the headline prompt was $8.29. The headline improvement was small relative to its uncertainty.
- The 2026-02-12 forecast missed an exceptional rise. EIA linked the later price jump to military action and disrupted shipping through the Strait of Hormuz. This is a retrospective explanation of an event that occurred after the forecast origin, rather than information available to that forecast.
- The v4 frozen and rolling interval comparison was motivated by observed results, and the validation and test periods have been examined repeatedly. The next meaningful assessment requires a fresh prospective period with timestamped inputs and fixed model choices.

## Final research stage: physical balances and structured events

The v5 research added crude, gasoline and distillate inventory changes and seasonal comparisons, production, imports, exports, refinery input and a supply-balance proxy. In 2017–2020 development folds, futures had $4.56 mean annual MAE and the complete physical model had $4.70. The fixed rule chose futures. Adding inventory features to a financial-only model improved already-inspected test MAE by about $0.50, but worsened validation and follow-up. EIA denied access to the original weekly archive during retrieval, so these results use potentially revised figures with estimated release dates. The first-release replication and its final selection audit are still pending.

A pinned local LLM extracted supply and demand signals from 86 dated EIA headlines. On 46 sampled test origins, the extracted-signal correction scored $8.14 MAE versus $8.31 for futures and $8.29 for a headline-count control. Added to the v3 regression, extracted signals improved MAE by $0.002 compared with the count-only control. The bootstrap interval includes both a meaningful gain and a loss. The prior direction-and-size work identified systematic underestimation of positive residual magnitudes; the pre-2024 training set contained just 13 errors above +$20 and 21 below −$20.

The provisional prospective configuration uses the futures quote and a frozen, volatility-scaled 80% interval. A ledger accepts only current, timestamped observations and can record outcomes after they mature. No prospective forecasts have been scored. The archived source comparison is the outstanding prerequisite for completing v5 selection as written. [Final research package](model_v5/README.md) · [Selection protocol](model_v5/PROTOCOL.md) · [Physical results](model_v5/physical_scores.csv) · [Language results](model_v5/event_scores.csv)

## Results on matching dates

Mean absolute error in dollars per barrel. Lower is better. Each column uses the same origins and realized targets for every model shown.

| Forecast | Validation (395) | Test (229) | Follow-up (35) |
|---|---:|---:|---:|
| Today's spot price | 4.06 | 8.77 | 7.96 |
| Yahoo futures | 3.98 | 8.40 | 8.36 |
| Original LSTM | 3.95 | 9.11 | 8.16 |
| LSTM with change features | **3.93** | 8.68 | 7.87 |
| First futures correction | 4.02 | 8.33 | 8.88 |
| v2 multi-horizon LSTM | 4.48 | 8.35 | 8.96 |
| v2 risk regression | 4.15 | **8.25** | 8.32 |
| v3 full regression | 4.10 | 8.32 | 8.12 |
| v3 quote-only regression | 3.99 | 8.36 | 7.91 |
| v4 direction with historical side sizes | 4.02 | 8.27 | 8.09 |
| v4 direction with predicted side sizes | 4.04 | 8.48 | 7.76 |
| v4 fitted distribution median | 4.05 | 8.42 | **7.66** |

**The hardest problem was the size of unexpected moves.** For the February 12, 2026 origin, the v3 full regression forecast a $0.04 increase, futures implied a $0.24 decrease, and spot rose $35.40. On test, the regression got direction right on 66.7% of its calls but underpredicted by $2.88 on average. Its $0.08 MAE advantage over futures had a 95% block-bootstrap interval spanning a $0.28 disadvantage to a $0.42 advantage. [All scores](model_v3/comparison.csv) · [Largest misses](model_v3/largest_errors.csv) · [Comparison chart](model_v3/comparison.png)

**LLM comparisons depend on the dates.** On the original 20 dates, MAE was $3.75 for GPT, $3.63 for futures and $3.54 for a 50/50 GPT–regression blend. Those dates overlap GPT's historical knowledge window. On 12 test dates after the local checkpoint's publication, futures scored $7.53, the trend prompt $7.47, and the structured prompt $7.65. The quantitative regression scored $6.90 alone and $7.08 blended with the structured prompt. [Matched LLM scores](model_v3/llm_scores.csv)

## Data quality and evaluation changes

- Checked the 2011 spot gaps against EIA's daily workbook. All 4,410 overlapping prices matched, and the workbook also lacked prices for the 39 missing project calendar rows from April through July 2011. Missing targets stayed excluded.
- Audited holiday and trading calendars. A stricter calendar changed 209 historical training target dates and zero validation or test target dates. Retraining on it gave slightly worse results.
- Used later EIA observations to score 20 additional origins in the 35-date follow-up. A separate five-origin October extension gave the frozen quote-only model $13.59 MAE versus $15.34 for futures. These five overlapping forecasts cover one decline.
- Added chronological folds, label-maturity checks, lagged inputs, an explicit publication buffer for the quote-only fit, and tests that saved predictions can be reproduced. The evaluation now reports bias, direction, coverage, volatility regimes, large moves and uncertainty alongside MAE and RMSE.
- Two data limitations remain. Yahoo's rolling quote does not identify the exact delivery contract closest to each target date. Historical EIA files can contain revisions and some weekly release dates are estimated. Previously inspected test results and overlapping forecast horizons also limit claims about generalization.

## How to reproduce the work

From the repository root, after installing the dependencies in the [README](README.md):

~~~powershell
python results.py                                  # Rebuild the main tables and chart offline
python results.py --train                          # Refit and verify the v3 quantitative models
python -m model_v3.predict --date 2026-10-20       # Load saved v3 parameters for one origin
python -m model_v2.network --date 2026-10-20       # Load the trained multi-horizon LSTM
python -m model_v4.study --replay                  # Reproduce saved v4 forecasts
python -m model_v4.predict --date 2026-02-12       # Load saved v4 forecasts for one origin
python -m model_v4.report                          # Rebuild v4 score tables and charts
~~~

To rerun the local language experiment, download the pinned checkpoint with `python -m model_v3.sources --llm`, then run `python results.py --llm`. The [original notebook](notebooks/demo.ipynb), [v2 results](model_v2/benchmark.csv), [v3 evaluation protocol](model_v3/protocol.md) and [source and environment manifest](model_v3/manifest.json) are retained for comparison.
