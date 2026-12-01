# WTI forecast experiments and trained models

Two models trained on pre-2024 outcomes are ready to run. The market-risk regression has the lowest test MAE among the preselected models. The multi-horizon LSTM has the lowest test RMSE and the strongest annual historical MAE in the sequence study. The previous change-feature LSTM leads on validation and the short subsequent period. See [the full benchmark](benchmark.csv), [comparison chart](forecast_comparison.png), and [forecast paths](forecast_path.png).

| Twenty-session forecast | Validation MAE (395) | Test MAE (229) | Subsequent MAE (35) |
|---|---:|---:|---:|
| Today's WTI spot | 4.06 | 8.77 | 7.96 |
| Yahoo rolling futures | 3.98 | 8.40 | 8.36 |
| Original LSTM | 3.95 | 9.11 | 8.16 |
| Previous change-feature LSTM | 3.93 | 8.68 | 7.87 |
| Previous futures correction | 4.02 | 8.33 | 8.88 |
| Market-risk regression | 4.15 | 8.25 | 8.32 |
| Multi-horizon LSTM | 4.48 | 8.35 | 8.96 |

All figures are dollars per barrel on identical origins within a column. The subsequent sample covers September 1 through October 20, 2026 forecast origins, each scored against an observed spot price 20 sessions later. The EIA workbook supplied labels for 20 origins that were previously too recent to evaluate.

## Run the trained models

From the repository root, activate the project environment and run the following. The three download commands populate ignored files in data/raw on a new checkout. Yahoo CL=F is a rolling contract quote. No API key is required.

~~~powershell
python -m pip install -r model_v2/requirements.txt
python -m src.download_yahoo
python -m model_v2.download_markets
python -m model_v2.download_reference
python -m model_v2.network --date 2026-10-20
python -m model_v2.risk_forecast --date 2026-10-20
~~~

The network returns 5-, 10-, and 20-session spot forecasts. The regression returns a 20-session forecast. Omitting the date uses the latest origin supported by the project's inputs. The archived weights are multi_horizon_lstm.npz and risk_weights.json. Adding --train to either command refits the frozen research specification. The latest training label for the network matured on December 29, 2023. Reload checks compare the saved model's forecasts with those from training.

## What improved and where it failed

The network starts with the day's WTI futures quote and learns a correction for each horizon. It reads 30 observations sampled every other session, including the forecast date, and averages three independently trained networks. Gasoline and heating-oil futures supply a refining-margin proxy, while the dollar, Brent spot and futures, WTI volatility, and the Cboe oil volatility index describe market conditions. We also tested inventory and refinery features, shallow trees, periodic refitting, and an estimate of the second-contract spread.

Across 2016-2023 the multi-horizon network at epoch 12 had the lowest average annual MAE of six sequence configurations. On shared historical origins, its MAE was $4.93, versus $5.07 for the risk regression and $5.17 for Yahoo. A retrospective replay choosing the specification using only matured outcomes from prior folds beat Yahoo in each of 2019-2023, averaging $5.63 versus $5.97. Candidate designs were developed during this research, so the replay measures the selection procedure within that candidate set. The validation and test periods had already been inspected in previous work.

The network's largest weakness was underprediction. Its mean signed error was -$2.62 in validation, -$4.05 in test, and -$6.11 in the subsequent sample. The regression helped most during ordinary-volatility test origins ($6.56 MAE versus $7.04 for Yahoo). On high-volatility test origins the network had $9.85 MAE versus $10.02 for Yahoo. All 35 subsequent origins were high-volatility by this training-period threshold.

Against the original LSTM the regression reduced test MAE by $0.86. A paired circular bootstrap with 20-origin blocks gave a descriptive 95% interval for the reduction of $0.09 to $1.80. Against Yahoo, the regression's $0.15 advantage had an interval from -$0.38 to $0.72. These intervals account approximately for overlapping 20-session outcomes and do not adjust for model selection. See [paired errors](paired_errors.csv) and [sampling-offset sensitivity](origin_sensitivity.csv).

An exploratory correction adds half the median signed residual from up to 252 previously matured forecasts. Applied to the network, it reached $8.09 test MAE and $8.57 subsequent MAE. The rule was developed after seeing evaluation-period bias and needs a new period for confirmation. Full results are in bias_forecasts.csv.

On the 20 cached LLM dates, the LLM had $3.75 MAE, the regression $3.71, and the new LSTM $4.17. This comparison uses the existing LLM responses. It does not evaluate a retrained or re-prompted LLM.

## Data checks and reproduction

The official EIA spot workbook matched all 4,410 shared observations. It also lacked observations for all 39 project calendar rows missing spot in April-July 2011. Restricting the calendar to independently quoted days after 2009 removed 11 EIA-only rows and changed 209 historical training target dates. It changed zero validation or test target dates. Retraining the selected network under that convention gave $4.53 validation and $8.38 test MAE. Delaying every learned input by one session while retaining the known Yahoo close yielded $4.47 and $8.38. EIA revisions and exact historical publication timestamps remain limitations.

For the historical studies, run the following modules with python -m in the order shown. The principal scores and charts are already included.

1. model_v2.walk_forward and model_v2.walk_forward --evaluation run the initial feature and model comparisons.
2. model_v2.refine selects the risk-regression specification and saves forecasts and empirical prediction intervals.
3. model_v2.sequence_study runs eight historical folds, two training objectives and three seeds. model_v2.network --train fits and saves the selected network.
4. model_v2.extend_prior scores the earlier models on the expanded subsequent sample and verifies agreement with their archived forecasts.
5. model_v2.report generates the main scores and figures. model_v2.robustness replays prior-year selection and computes volatility-specific scores.

Separate runs of model_v2.rolling, model_v2.curve_study, model_v2.bias_study, model_v2.audit, and model_v2.calendar_refit reproduce the sensitivity analyses. The 80% regression interval covered 86% of validation and 80% of test observations. Adjacent origins share outcomes, so coverage can vary substantially over short periods. The original futures-only experiment remains available via model_v2.experiment. Run python -m unittest model_v2.test_temporal to verify forecast-time ordering.
