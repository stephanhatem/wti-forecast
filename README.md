# WTI Crude-Oil Forecasting: LSTM vs. LLM vs. the Futures Market

COMP 345 Term Project · Rice University · Fall 2026

| Team member | NetID |
|---|---|
| Christopher Zhao | cz85 |
| Stephan Hatem | sh216 |

We ask whether a specialized time-series model (an LSTM, plus later regression and
ensemble variants) or a general-purpose large language model can forecast the WTI
crude-oil spot price 20 trading days ahead more accurately than the forecast already
implied by the WTI futures market (Yahoo `CL=F`). Short answer: the futures quote is
very hard to beat. Our predeclared 2015–2019 selection rule kept the futures quote as
the final model. Learned corrections helped in some later periods, including the
large-movement test period, but no model won reliably across validation, test and
follow-up samples, and the LLM mostly anchored on the futures price it was shown.

## Reproducing the results

Everything below runs offline from files committed to this repository: no API keys,
no data downloads and no GPU. It was tested on a fresh clone with Python 3.13. Exact
package versions are recorded in [model_v3/manifest.json](model_v3/manifest.json).

### 1. Set up the environment

~~~bash
git clone https://github.com/stephanhatem/wti-forecast.git
cd wti-forecast
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r model_v3/requirements.txt
~~~

`model_v3/requirements.txt` includes all the other requirement files, so this one
command installs everything (including PyTorch).

### 2. Print the core results

~~~bash
python results.py
~~~

This takes about 15 seconds and prints labeled tables to the terminal (all errors are
in US dollars per barrel). Right after section 10 it prints every table of the final
written report under headings `REPORT TABLE 4` to `REPORT TABLE 9` (plus the
`REPORT FIGURE 4` bootstrap intervals), read directly from the committed prediction files:

| Sections | What they show |
|---|---|
| 1 | Main benchmark: persistence, futures, LSTMs and regressions on validation, test and follow-up periods |
| 2 | LLM vs. every model on the 20 matched LLM forecast dates |
| 3 | Multi-horizon LSTM vs. futures at 5-, 10- and 20-day horizons |
| 4–5 | Walk-forward annual errors for 2016–2023 and the prior-years model-selection replay |
| 6, 10 | Paired error differences with 95% intervals |
| 7–9 | LLM test and follow-up accuracy, 90% interval coverage, and sensitivity to seeing the futures price |
| Report Tables 4–9 | The tables in the final report: overall accuracy, bootstrap intervals (Figure 4), volatility regimes, quarterly comparison, disagreement correlations, interval calibration and hybrid experiments |
| 11–13 | Research extensions: v3 ridge and ensemble, LLM prompt experiments, v4–v5 physical-market and news features |

It also rebuilds the comparison CSVs and charts in `model_v3/`, `model_v4/` and
`model_v5/` from the saved predictions. Those files are rewritten on every run, so Git
may show them as modified with tiny floating-point differences. That is expected.

### 3. Run an inference example

~~~bash
python -m model_v3.predict --date 2026-10-20
python -m model_v3.predict --date 2026-10-20 --model quotes_only
~~~

This loads the saved model coefficients and preprocessing parameters and prints the
20-day-ahead forecast for the given origin date next to the futures price. Any trading
day in the committed snapshot can be used. To forecast a new date, pass `--inputs` with a
CSV containing `date`, `yahoo_cl` and the model's already-lagged input columns (units are
defined in `model_v3/train.py` and `model_v3/quotes_only.py`).

### 4. Optional: retrain and verify

~~~bash
python results.py --train          # refit the v3 models from committed feature snapshots
python -m unittest discover -s tests
python -m unittest model_v2.test_temporal model_v3.test_replay model_v4.test_replay model_v5.test_replay
~~~

Retraining reproduces the committed forecasts and scores to within about 1e-7 $/barrel.
The unit tests check data loading, forecast-time ordering (no look-ahead) and offline replay.

### 5. Optional: rerun the language models

~~~bash
python -m model_v3.sources --llm   # downloads a pinned SmolLM2-360M checkpoint (~724 MB)
python results.py --llm
~~~

This reruns the open-weight language-model prompt experiments locally, including the
neutral-prompt control. The original GPT-5.4-mini forecasts were collected through the
OpenAI API and are archived in `results/llm_logs/` and `results/llm_logs_v2/`, so they
are not re-queried.

### 6. Optional: rebuild from raw data

The raw Yahoo and EIA downloads are not committed (`data/raw/` is gitignored), and
nothing above needs them. To rebuild the earlier v1/v2 experiments from scratch:

~~~bash
python -m src.download_yahoo
python -m model_v2.download_markets
python -m model_v2.download_reference
python -m src.validation_experiment
~~~

Downloaded data can differ slightly from our snapshot because Yahoo and EIA revise
historical series. See [model_v2/README.md](model_v2/README.md) for the full v2 pipeline.

## Headline numbers

| 20-session forecast | Validation MAE (395 dates) | Test MAE (229 dates) | Follow-up MAE (35 dates) |
|---|---:|---:|---:|
| Persistence (today's spot) | 4.06 | 8.77 | 7.96 |
| Yahoo futures | 3.98 | 8.40 | 8.36 |
| Original LSTM | 3.95 | 9.11 | 8.16 |
| v2 change-feature LSTM | 3.93 | 8.68 | 7.87 |
| v2 risk regression | 4.15 | 8.25 | 8.32 |
| v3 full ridge | 4.10 | 8.32 | 8.12 |
| v3 quote-only ridge | 3.99 | 8.36 | 7.91 |

MAE is in dollars per barrel. Dates and observed targets match across each column.
Validation origins are Jan 2024 – Aug 2025, test origins Sep 2025 – Aug 2026, and
follow-up origins Sep 1 – Oct 20, 2026. The GPT-5.4-mini LLM is scored in separate
matched-date tables printed by `results.py`: its original 20 validation dates (section 2)
and every test and follow-up origin, with and without the futures price (section 7).

## Repository layout

The `model_v2` to `model_v5` folders are numbered in the order the experiments were run; each builds on the previous one.

| Path | Contents |
|---|---|
| `results.py` | Required entry point: prints all core results and rebuilds tables and charts |
| `benchmark_results.py` | Sections 1–10 of the printed report (called by `results.py`) |
| `src/` | Original pipeline: data loading, baselines, LSTM, LLM forecasting and evaluation |
| `model_v2/` | Futures-correction models, multi-horizon LSTM, walk-forward and robustness studies |
| `model_v3/` | Ridge and ensemble models, local LLM prompt experiments, saved weights and `predict.py` |
| `model_v4/` | Volatility-scaled intervals, direction and news-uncertainty studies |
| `model_v5/` | Physical-market and structured-news features, final frozen configuration |
| `results/` | Archived LLM responses and LLM test-set scores |
| `data/` | EIA source files used by `src/data.py` (raw downloads are gitignored) |
| `notebooks/demo.ipynb` | Original exploratory notebook |
| `presentation/`, `presentation_charts.py`, `trading_charts.py` | Slide figures and the scripts that draw them |
| `PROJECT_SUMMARY.md` | Summary of how the project changed from the original submission through v4 |

## Research details

### Data notes

`CL=F` is Yahoo's rolling front-month close, not necessarily the official settlement or
the delivery month closest to the forecast target, and Yahoo's roll and corrections may
differ from EIA. It is stored as `yahoo_cl`, separately from the EIA `f1`–`f4` futures
series, and missing Yahoo dates are not filled. Every feature is lagged so that it would
have been available at the forecast time; same-date closing prices are never used for an
earlier forecast.

### Evaluation caveats

The epoch and feature choices for the early LSTMs used validation data, so their
validation scores are exploratory. The original LLM's historical forecasts may reflect
knowledge of that period from its training data. Splits examined during the project remain
retrospective, and the five additional October origins overlap heavily and cover a single
decline.

### Final research package

The physical-market, structured-headline and tail-risk findings are documented in
[model_v5/README.md](model_v5/README.md). The frozen point forecast is the Yahoo `CL=F`
quote, with the v4 implied-volatility-scaled interval as an exploratory uncertainty
overlay. The [selection protocol](model_v5/PROTOCOL.md) separates retrospective evaluation
from future recorded forecasts. The physical-feature experiment relies on potentially
revised EIA data: EIA archive access was denied during collection, so the first-release
replication is incomplete, and no prospective performance is reported.

### Further reading

- [Research progression, data availability, experiments and limitations](model_v3/RESEARCH.md)
- [Forecast comparison chart](model_v3/comparison.png), [full metrics](model_v3/comparison.csv), [matched LLM scores](model_v3/llm_scores.csv)
- [Group ablations](model_v3/ablations.csv), [variable importance](model_v3/variable_importance.csv), [market regimes](model_v3/regimes.csv), [largest misses](model_v3/largest_errors.csv)
- [v2 model experiments](model_v2/README.md) · [v4 study](model_v4/README.md) · [v5 research package](model_v5/README.md)
