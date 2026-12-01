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
