# WTI Crude-Oil Forecasting: LSTM vs. LLM vs. the Futures Market

COMP 345 Term Project / Rice University / Fall 2026
Christopher Zhao and Stephan Hatem

## Yahoo futures data

Install dependencies with `python -m pip install -r requirements.txt -r requirements-yahoo.txt`, then run
`python -m src.download_yahoo`. It downloads Yahoo Finance's daily `CL=F` history
to `data/raw/yahoo_cl_futures.csv` (ignored by Git). The default starts in 2010
and excludes the current New York date, which may contain an incomplete daily
bar. Use `--start YYYY-MM-DD --end YYYY-MM-DD` to change the range; the end is
exclusive. Rerunning replaces the file only after a successful, nonempty download.

`CL=F` is a rolling-contract close, not necessarily the official settlement or
the delivery month closest to the forecast target. Yahoo's historical roll and
data corrections may differ from EIA. It is a useful additional market proxy,
not a replacement for a properly matched delivery contract. The dataset keeps it
in `yahoo_cl`, separately from the EIA `f1`–`f4` series, and does not fill missing
Yahoo dates. As with all features, define a forecast time that is after the data
used is available; same-date closing prices cannot be used for an earlier forecast.

## Validation experiment

Run `python -m src.validation_experiment` to compare persistence, Yahoo's proxy,
the original LSTM, and an optional LSTM using trailing price changes, volatility,
the Brent spread, and changes in weekly series. All scores use matching validation
dates. The selected epoch and feature experiment use validation data, so scores
are exploratory; choose the final model before inspecting the held-out test.
The LLM's historical validation may also reflect knowledge of that period.

Run the focused checks with `python -m unittest discover -s tests`.
## Reproduce the current research

The research question is whether a learner can improve the 20-session WTI spot forecast already implicit in the rolling WTI futures quote. The predeclared 2015–2019 selection rule retained the futures quote. Learned corrections helped in some later periods, including the large-movement test period, but no model reliably won across the original validation, test, and subsequent samples.

From the project root, run the following in your Python environment.

~~~powershell
python -m pip install -r model_v3/requirements.txt
python results.py
python -m model_v3.predict --date 2026-10-20
~~~

The first results command rebuilds the matched-date scores, regime and error diagnostics, and chart offline using the committed predictions. To retrain the v3 quantitative specifications and verify the saved fits against their predictions, run **python results.py --train**. Training uses the committed feature snapshots; raw downloads are optional for this path. The inference command loads saved coefficients and preprocessing parameters. Use **--model quotes_only** for the market-input-only sensitivity model. For inference on a new date, pass **--inputs** with date, yahoo_cl, and the model's already-lagged input columns in the units defined in model_v3/train.py or model_v3/quotes_only.py.

To rerun the actual language models used in the new prompt experiments:

~~~powershell
python -m model_v3.sources --llm
python results.py --llm
~~~

This downloads a pinned public SmolLM2 checkpoint (about 724 MB of model weights) and then runs inference locally, including the neutral control. It requires no API key. Original GPT forecasts come from the project's archived responses. Reference Python and package versions, source snapshots, and checkpoint SHA-256 hashes are in [the manifest](model_v3/manifest.json).

| 20-session forecast | Validation MAE (395 dates) | Test MAE (229 dates) | Subsequent MAE (35 dates) |
|---|---:|---:|---:|
| Persistence | 4.06 | 8.77 | 7.96 |
| Yahoo futures | 3.98 | 8.40 | 8.36 |
| Original LSTM | 3.95 | 9.11 | 8.16 |
| v2 change-feature LSTM | 3.93 | 8.68 | 7.87 |
| v2 risk regression | 4.15 | 8.25 | 8.32 |
| v3 full ridge | 4.10 | 8.32 | 8.12 |
| v3 quote-only ridge | 3.99 | 8.36 | 7.91 |

MAE is in dollars per barrel. Dates and observed targets match across each column. The original LLM is scored in a separate 20-origin head-to-head table that includes every principal quantitative model. Splits previously examined during the project remain retrospective. The five additional October origins overlap heavily and cover one decline.

- [Research progression, data availability, experiments and limitations](model_v3/RESEARCH.md)
- [Forecast comparison chart](model_v3/comparison.png), [full metrics](model_v3/comparison.csv), [matched LLM scores](model_v3/llm_scores.csv)
- [Group ablations](model_v3/ablations.csv), [variable importance](model_v3/variable_importance.csv), [market regimes](model_v3/regimes.csv), [largest misses](model_v3/largest_errors.csv)
- [Original notebook](notebooks/demo.ipynb) and [previous model experiments](model_v2/README.md)

## Final research package and prospective evaluation

The latest physical-market, structured-headline and tail-risk findings are documented in [model_v5/README.md](model_v5/README.md). Run `python results.py` to rebuild the principal v3, v4 and v5 tables and figures from saved predictions. The frozen point forecast is the Yahoo CL=F quote, with the v4 implied-volatility-scaled interval as an exploratory uncertainty overlay. The [selection protocol](model_v5/PROTOCOL.md) distinguishes retrospective evaluation from future recorded forecasts.

The physical-feature experiment currently relies on potentially revised EIA data. EIA archive access was denied during collection, so the first-release physical replication is incomplete. No prospective performance is reported. The prospective commands, data requirements and calendar limitations are described in the v5 research package.
