# COMP 345 presentation guide: forecasting WTI and its risks

For slides 5–7, use the widescreen [futures comparison](results/presentation/trading/01_futures_edge.png), [February spot path](results/presentation/trading/02_february_path.png), and [interval coverage and width](results/presentation/trading/03_interval_cost.png). Each has an SVG beside the PNG and can be regenerated offline with `python trading_charts.py`. The February chart uses the frozen interval. The episode table below reports the separately calibrated rolling interval.

## Takeaway and scope

Predict Cushing WTI spot 20 trading sessions ahead using information available at the forecast origin. The strongest defensible point-forecast default is the observed rolling WTI futures quote: the predeclared development selection chose it. Learned models improved on the original LSTM in the test sample, but their small advantages over futures are not conclusive. The most useful extension is a volatility-scaled prediction interval, which captured more test outcomes at the cost of a wider range. This is a retrospective research result, not a proven trading strategy.

All prices and errors are in dollars per barrel. MAE is the average absolute forecast error; lower is better. Forecast origin is the date the prediction is made, target is the spot price 20 sessions later. Adjacent forecasts share much of their outcome window. Validation and test periods were repeatedly inspected; the 35-origin follow-up is short and overlapping. Do not treat the number of origins as the number of independent shocks.

## Suggested slides

### 1. Question and motivation

**Headline:** Can data improve on the market's forecast of oil prices, and can we communicate uncertainty?

Define spot, the 20-session horizon, MAE, and the two simple baselines: today's spot (persistence) and Yahoo's rolling CL=F futures quote. The quote is a strong market benchmark but is not necessarily the exact contract matching the target date. Show [WTI history](results/figures/wti_overview.png) for context.

### 2. Starting point: LSTM and LLM

The original LSTM processes 60-session windows of historical WTI/Brent prices and weekly supply, inventory and refinery data to predict the future price change. The original GPT experiment used price histories and weekly reports in prompts. On 20 shared validation origins, persistence MAE was $3.72, LSTM $3.78, GPT $3.75 and futures $3.63. These are a small, selected sample, not the full validation set. The GPT knowledge window overlaps those historical dates; historical recall cannot be excluded. See [matched LLM scores](model_v3/llm_scores.csv) and the [original notebook](notebooks/demo.ipynb).

**Transition:** Close baseline performance motivated stronger market benchmarks, change features, and more realistic chronological evaluation.

### 3. Research progression and methods

| Stage | Architecture, inputs and objective | Why include it? |
|---|---|---|
| Change-feature LSTM | Original sequence approach augmented with trailing changes, volatility, Brent spread and changes in weekly fundamentals. | Tests whether representing movement helps the original network. |
| v2 risk regression | Regularized market-risk regression predicts a correction to the futures anchor from market and risk features. | Simpler learned model; $8.25 test MAE versus $9.11 original LSTM. |
| v2 multi-horizon LSTM | Ensemble of three recurrent networks; 30 observations sampled every other session; market, refining-margin, dollar and volatility inputs; jointly predicts 5-, 10- and 20-session corrections to futures. | Tests shared learning across horizons; $8.35 test MAE. |
| v3 ridge | Regularized regression predicts future spot minus futures from lagged curve, refining, risk and macro features; training-only scaling and clipped residuals. | Tests incremental information beyond the market. |
| v4 two-part and intervals | Classifier estimates probability spot ends above futures; separate models estimate conditional upside and downside sizes. Empirical residual quantiles are also scaled by lagged oil implied volatility. | Separates direction from magnitude and turns a point forecast into a risk range. |
| v5 physical and language | Ridge corrections add stocks, flows and seasonal anomalies; local LLM extracts supply/demand signals from dated headlines. | Tests whether physical fundamentals and text add information beyond financial signals. |

### 4. Matched-date point forecast comparison

Use [matched point MAE chart](results/presentation/matched_point_mae.png); underlying recomputed [table](results/presentation/matched_mae.csv). It joins individual forecasts on date, checks actual targets agree and evaluates the common complete cases. Validation has 395 origins, test 229. Do not mix these with the 20- or 46-date LLM samples.

| Model | Validation | Test |
|---|---:|---:|
| Spot | 4.06 | 8.77 |
| Futures | 3.98 | 8.40 |
| Original LSTM | 3.95 | 9.11 |
| Change-feature LSTM | 3.93 | 8.68 |
| v2 risk regression | 4.15 | 8.25 |
| v2 multi-horizon LSTM | 4.48 | 8.35 |
| v3 ridge | 4.10 | 8.32 |
| v4 direction + predicted size | 4.04 | 8.48 |
| v5 full physical, revised data | 4.08 | 7.86 |

The last entry is exploratory and uses potentially revised physical data. Scores in the chart are computed directly from saved forecasts; rounding can differ by a cent from previously published tables. On 35 follow-up origins, futures scored $8.36, original LSTM $8.16, v2 risk $8.32 and v4 direction/size $7.76; see [benchmark](model_v2/benchmark.csv) and [v4 scores](model_v4/point_scores.csv). These short follow-up results were also inspected during development.

### 5. Which improvements are established?

The v2 risk model's test MAE improved by $0.86 versus the original LSTM; a descriptive paired 20-origin block bootstrap gave a $0.09 to $1.80 reduction. Against futures its $0.15 gain had an interval of −$0.38 to +$0.72. For v3, the $0.08 test gain over futures had a gain interval of −$0.28 to +$0.42. Neither establishes an advantage over futures; these intervals also do not correct for model selection and repeated inspection. The predeclared 2015–2019 development rule selected futures: $3.96 mean annual MAE versus $4.03 for the best learned candidate. Explain that an improvement *observed on a sample* is different from a reliable general improvement. [Paired v2 errors](model_v2/paired_errors.csv) · [v3 paired intervals](model_v3/paired_intervals.csv).

### 6. Largest failure: February–March 2026

Use [failure chart](results/presentation/february_2026_failure.png). On February 12, spot was $63.08 and futures $62.84; on March 13 spot was $98.48. The v3 ridge predicted only a $0.04 rise; futures implied a $0.24 fall, whereas spot rose $35.40. The futures miss was $35.64. The v4 sign model assigned 61.5% probability to spot exceeding futures, but estimated only $5.23 conditional upside. Its expected price was about $64.06. Correctly leaning upward did not anticipate the scale.

Spot reached $66.96 on February 27; about 89% of the net increase occurred afterward. EIA's later account linked the jump to military action beginning February 28 and interrupted Hormuz shipping. This is retrospective context, not information available on February 12. The interval shown in [episode data](model_v4/episodes.csv), $56.20–$69.62, also missed. Other non-overlapping examples include May–June 2025's $14.15 futures miss and August–September 2024's −$13.33 miss; the latter illustrates downside repricing. [Episode explanations and sources](model_v4/README.md) · [EIA March outlook](https://www.eia.gov/outlooks/steo/archives/Mar26.pdf).

Why magnitude failed: only 13 pre-2024 training residuals exceeded +$20 and 21 were below −$20 among 3,378 eligible cases. Ridge regularization and clipping the training residuals at the 1st/99th percentiles stabilize ordinary predictions while reducing rare extremes' influence. On test, actual positive futures errors averaged $9.84 versus a $6.26 conditional estimate. Overlapping origins around one shock are not independent examples. A model cannot infer a specific later shock from inputs that do not contain it.

### 7. Uncertainty is a forecast too

Use [coverage and width chart](results/presentation/interval_tradeoff.png), and optionally [target-date interval plot](model_v4/test_intervals.png). Both intervals nominally target 80% coverage on the same 229 test origins. The frozen fixed-dollar interval covered 67.2% with mean width $15.82; the frozen volatility-scaled interval covered 79.9% with mean width $28.09. Its interval score was 47.48 versus 54.27 for fixed dollars (lower combines width and penalties for misses). Scaling uses futures × lagged OVX/100 × √(20/252), floored at $1, then calibrates historical residual quantiles. The result describes this sample, not guaranteed future 80% coverage; the comparison was motivated by observed undercoverage. [Interval ablation](model_v4/interval_ablation.csv).

### 8. Probability of a large move

Define the event as an absolute spot change of at least $10 over 20 sessions. On the same 229 test origins, it occurred 29.3% of the time. Historical frequency predicted 11.6% on average (Brier loss 0.238); logistic regression predicted 19.7% (0.208); rolling implied-move model predicted 23.4% (0.202). Brier loss is the mean squared error of probabilities, so lower is better. The latter's descriptive gain interval versus historical frequency was −0.041 to +0.123 and includes zero. It predicted 35.6% on the follow-up versus 25.7% observed. Show these as risk warnings, not precise event timing. [Tail scores](model_v4/tail_scores.csv).

### 9. Physical fundamentals

v5 adds crude, gasoline and distillate inventory changes and seasonal deviations, production, imports, exports and refinery inputs to a futures-correction ridge. In 2017–2020 development folds, futures averaged $4.56 annual MAE and full physical $4.70; no physical candidate passed the predeclared selection threshold. In the inspected test sample, adding inventory features to financial inputs improved MAE by about $0.50, but worsened validation and follow-up by about $0.03 each. EIA denied archive access: available values can be revised and release dates are estimated, so this is not a strict real-time backtest. First-release replication remains outstanding. [Physical analysis](model_v5/README.md) · [ablation](model_v5/physical_ablation.csv).

### 10. LLM and headline findings

The original GPT blend scored $3.54 on 20 dates, but the sample and overlapping knowledge window prevent a clean claim. A cleaner experiment pinned a November 2024 SmolLM2-360M checkpoint, used post-release dates and rotated multiple-choice answer order. On 12 test dates the structured LLM scored $7.65 versus $7.53 futures; blending it with ridge worsened ridge from $6.90 to $7.08. On a separate 46-date sample, dated headlines gave $8.29 versus $8.30 for the market-information prompt and $8.31 futures. Headline gain versus the matched prompt was $0.012, with a descriptive interval −$0.038 to +$0.065. Structured headline signals versus a count-only correction to v3 gained $0.002, interval −$0.41 to +$0.40. Small, uncalibrated local-model outputs and retrospective archive limitations mean no reliable incremental LLM benefit was demonstrated. [Language scores](model_v4/language_scores.csv) · [event uncertainty](model_v5/event_uncertainty.csv).

### 11. Conclusion and next evaluation

Lead with futures as the current default; learned models outperform the original LSTM in test, but a repeatable edge over futures remains unproven. Volatility-scaled ranges improved observed coverage with a substantial width tradeoff. Exceptional shocks reveal a gap between predicting direction and magnitude. Physical and LLM experiments remain interesting but inconclusive. The proposed next assessment is a fixed, timestamped prospective ledger with first-release inputs and an explicitly matched futures contract. No prospective forecasts have yet been scored. [Protocol](model_v5/PROTOCOL.md).

## Reproduction and artifact audit

From the repository root in the existing environment:

```powershell
.\.venv\Scripts\python.exe presentation_charts.py
.\.venv\Scripts\python.exe -m unittest model_v2.test_temporal model_v3.test_replay model_v4.test_replay model_v5.test_replay
.\.venv\Scripts\python.exe -m model_v4.study --replay
.\.venv\Scripts\python.exe -m model_v3.predict --date 2026-10-20
.\.venv\Scripts\python.exe -m model_v2.network --date 2026-10-20
```

Chart generation reads archived predictions only, verifies matching targets and counts, and does no training or network access. The four replay/temporal suites passed nine tests; v4 replay reproduced 2,837 rows; v3 saved parameters produced a forecast for October 20. The v2 network command could not be verified in this environment: its Python process launch returned a Windows file-access error. Its archived predictions remain available for the charts; resolving the environment is necessary to confirm loading its saved weights here. The original GPT outputs are cached, but exact new GPT inference requires the external service; the pinned local LLM weights are separately downloaded and were not re-run. First-release physical archive inputs are missing. No new training or hyperparameter search was performed.

Sources and timing details: [project summary](PROJECT_SUMMARY.md), [v2](model_v2/README.md), [v3](model_v3/RESEARCH.md), [v4](model_v4/README.md), [v5](model_v5/README.md), and [environment manifest](model_v3/manifest.json).
