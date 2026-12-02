# WTI forecast risk and decision study

**The most actionable improvement was an estimate of how wide the forecast range should be.** On 229 test origins, a fixed dollar interval trained before 2024 covered 67% of realized prices. Expressing historical errors in units of the options-implied dollar move and converting them back at each origin raised coverage to 80%. The same fit covered 91% in validation and 91% in follow-up. The test fit to nominal coverage is encouraging, but the other periods show that calibration changes.

![Interval and event probability scores](risk_scores.png)

## What did separating sign and size reveal?

The estimated probability of spot settling **above the origin futures quote** averaged 59.5% on test, versus 57.2% realized. On the days spot actually finished above futures, predicted upside averaged $6.26 and realized upside averaged **$9.84**. On downside days the comparable figures were $6.00 and $6.46. The underprediction was concentrated in the upside size estimate. Directional discrimination varied too: the classifier's AUC was 0.46 in validation and 0.59 in test. This is distinct from correctly guessing the direction of spot relative to today's spot price.

| 20-session point forecast | Validation MAE (395) | Test MAE (229) | Subsequent MAE (35) |
|---|---:|---:|---:|
| Futures | 3.98 | 8.40 | 8.36 |
| Sign probability with historical side sizes | 4.02 | 8.27 | 8.09 |
| Sign probability with predicted side sizes | 4.04 | 8.48 | 7.76 |
| Use two-part correction only in historical high-volatility regime | 4.00 | 8.43 | 7.76 |
| Median of fitted sign-and-size distribution | 4.05 | 8.42 | 7.66 |

The regressions estimate the conditional size of a positive or negative futures error. Their probability-weighted sum gives a conditional mean point forecast. This reduced test bias from −$2.87 to −$1.44/barrel but increased test MAE. A follow-up fit used the empirical distribution of normalized sizes on each side to calculate the median, appropriate for absolute-error loss. It helped on the short subsequent period and still lost to futures on validation and test. In the five additional v3 extension origins the two-part mean scored $14.87, versus $15.34 for futures and $13.59 for the earlier quote-only model. The five horizons overlap and cover the same decline.

## When is a correction worth using?

We classified each origin from prior-session OVX using the training sample's upper quartile. The frozen cutoff was 42.67. A rule fitted only on matured 2015–2019 out-of-fold predictions chose futures in ordinary volatility and the two-part correction in stress. In stressed historical audit origins it helped in 2020, 2021 and 2023 and lost in 2022. It also lost on the 53 stressed validation origins ($2.73 versus $2.56) and 130 stressed test origins ($11.97 versus $11.91). It helped in the 35 follow-up origins, all classified as stressed. For the complete test period the paired 20-origin bootstrap interval for its MAE gain over futures ranged from −$0.66 to +$0.52.

**Decision:** retain futures as the default point forecast. Stress provides a reason to widen the interval, while the evidence for automatically moving the point forecast is weaker. The fitted gate is available for replication. Its development-period scores are retrospective because those years determined the gate.

## Ranges and large-move warnings

All intervals target the central 80% of future spot prices. The interval score adds the width and a tenfold penalty for the distance a realized price falls outside the bounds. Lower is better. The frozen empirical dollar benchmark scored **54.27** on test. With the same training history, scaling by the implied move improved it to **47.48**, with average width increasing from $15.82 to $28.09. A rolling 504-origin calibration in implied units scored 49.68 and covered 71%; recalibration on a shorter history alone (rolling dollar errors) scored 57.40. The earlier v2 interval scored 49.19 with 80% coverage. Direct quantile regression scored 52.51 with 69% coverage. More recent calibration did best in the 35-origin follow-up but lost some protection when entering the test shock.

The implied dollar scale is the absolute WTI futures quote times lagged OVX divided by 100 times the square root of 20/252, floored at $1. OVX is a proxy for oil volatility. Empirical calibration translates it into WTI spot-error units. Frozen scale calibration used 3,373 origins, with the last label on December 15, 2023. A two-by-two comparison holds either calibration window or measurement units fixed. [Factor comparison](interval_ablation.csv) · [Coverage, widths and quantile losses](interval_scores.csv)

A large move means **spot changes by at least $10/barrel in either direction**. On test, 29.3% of origins had such an outcome. The historical base rate forecast was 11.6%, versus 19.7% for logistic regression and 23.4% for the rolling implied-move model. Brier losses were 0.238, 0.208 and 0.202, respectively. The latter's improvement over climatology had a descriptive 20-origin bootstrap interval of −0.041 to +0.123. It overestimated follow-up frequency (35.6% versus 25.7%). These warnings convey risk but remain unreliable for precisely timing rare events.

![Test forecasts aligned to observed target dates](test_intervals.png)

## What caused the largest misses?

We ranked absolute futures errors and discarded overlapping outcome windows within each split so one price shock would not count as many discoveries. The event descriptions below are retrospective and were not fed back into the historical forecasts. [Episode data and origin risk estimates](episodes.csv)

- **February 12 to March 13, 2026:** WTI rose from $63.08 to $66.96 by February 27, then to $98.48. About 89% of the net $35.40 rise came after February 27. The sign model put 61.5% probability on an outcome above futures, yet expected a positive miss of only $5.23 conditional on that sign. The actual miss was $35.64. EIA's February 11 public outlook emphasized stock builds. Its March report described military action beginning February 28 and the interruption of oil shipping through Hormuz. The evidence points to a post-origin supply shock and a magnitude failure; forecasting a moderately higher price was insufficient. [Pre-origin EIA reporting](https://www.eia.gov/todayinenergy/detail.php?id=67164) · [March 2026 EIA outlook](https://www.eia.gov/outlooks/steo/archives/Mar26.pdf)
- **May 21 to June 20, 2025:** WTI rose $5.80 by June 12 and another $6.99 through the target date. The largest observed daily rise in the window, $5.11, was June 13. EIA's subsequent account links the mid-June jump in international prices to supply disruption risk following Israeli strikes on Iran. This helps explain the second leg. It does not account for the entire month's move. [EIA second-quarter review](https://www.eia.gov/TODAYinENERGY/detail.php?id=65884)
- **August 12 to September 10, 2024:** WTI finished $13.33 below the futures quote. At the target date EIA reported weakening expectations for demand, alongside production restraint, and expected a recovery. This episode illustrates opposing physical signals and a downward repricing, rather than the supply-shortage pattern seen in 2026. [September EIA outlook](https://www.eia.gov/outlooks/steo/archives/Sep24.pdf)
- **September 25 to October 23, 2026:** WTI gained $14.14 on the first observed step after the origin, out of a $24.49 total rise. The rolling scaled interval already reached $109.88 and captured the $109.72 outcome. Regional disruption was known before this origin. EIA described renewed export restrictions and tanker attacks in its September outlook. This context supports a wider range, but it does not isolate the cause of the September 28 jump. [September 2026 EIA outlook](https://www.eia.gov/outlooks/steo/archives/sep26.pdf)

The price-path chart illustrates a structural limitation: uncertainty estimates often widen only after a shock becomes visible in prices. An 80% interval is designed to miss some outcomes. Misses in one prolonged disruption also cluster because adjacent targets overlap.

## Does dated reporting improve the LLM?

We ran the same pinned November 2024 SmolLM2 checkpoint on **90 post-publication origins**: 37 validation, 46 test and seven follow-up, sampled every fifth usable origin within each split. Two matched prompts used lagged oil volatility, four-week momentum, the refining margin change and Brent–WTI spread. The second added the two latest available EIA crude-oil headlines strictly before the origin and no older than 30 calendar days. All 90 had at least one qualifying article. Three answer-order rotations per prompt produced 540 forward passes. This is a fresh matched experiment; its market-only prompt differs from v3's wording. The prompt asks for a move relative to the futures quote. The decoder multiplies its balanced directional score by prior realized volatility.

On the 46 test dates the market benchmark, fundamentals prompt and news prompt had MAE of **$8.31, $8.30 and $8.29**. The news forecast's mean absolute adjustment was $0.095. Its paired gain over the otherwise identical prompt was $0.012, with a four-week-block interval from −$0.038 to +$0.065. The news hybrid scored $8.256, only $0.006 better than averaging the same quantitative forecast with unmodified futures. The seven subsequent observations were too few for a meaningful block interval. The study found little incremental point-forecast information in this particular feed and checkpoint.

The source is a retrospective archive of dated EIA reporting. Strict date filtering and a checkpoint released before all origins reduce look-ahead risk. The archive does not establish its contemporaneous tag membership or guarantee unchanged headlines. Its specialist coverage can describe events well after breaking news, and refining margins proxy for physical fundamentals. The archive, links, selected sources, rendered prompts and response probabilities are saved. [EIA archive](https://www.eia.gov/todayinenergy/index.php?tg=crude%20oil) · [Paired LLM results](language_scores.csv)

## Reproduction

Use the environment and pinned checkpoint documented in model_v3/manifest.json and model_v3/requirements.txt. The headline fetch additionally uses beautifulsoup4. All quantitative methods use the previous 20-session target and lagged v3 quote snapshots. Supervised fits require the target date to be strictly earlier than the cutoff minus 14 calendar days. Historical years use expanding training sets; all validation, test and follow-up point models share the pre-2024 fit. Only explicitly rolling calibrations update from matured labels. The frozen and rolling comparison was motivated by observed undercoverage and remains exploratory. Previously inspected periods do not constitute a new prospective test.

From the repository root:

~~~powershell
python -m model_v4.study --replay
python -m model_v4.predict --date 2026-02-12
python -m model_v4.report
python -m unittest model_v4.test_replay
~~~

To retrain, run model_v4.study, model_v4.mixture, model_v4.scaled, model_v4.sensitivity, model_v4.direction and model_v4.extension with python -m, then model_v4.report. The trained states include scalers, thresholds, all regression coefficients, empirical distributions and the gate. The saved monthly states and pinned inputs reproduce the adaptive forecasts. To repeat LLM inference, run python -m model_v3.sources --llm if weights are absent, then python -m model_v4.language and python -m model_v4.report. The original code, prior scores, and root results command retain their original behavior.
