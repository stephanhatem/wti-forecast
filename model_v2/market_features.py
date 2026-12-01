"""Shared forecast-origin data for rolling comparisons (end-of-day forecasts)."""
import numpy as np
import pandas as pd

from src.data import build_dataset
from .download_markets import CACHE


def load(quote_calendar=False):
    d, weekly = build_dataset()
    quotes = pd.read_csv(CACHE, parse_dates=["date"]).set_index("date")
    # Remove calendar placeholders only when neither source observed a price.
    from src.data import load_futures, HORIZON
    has_trade = d.wti_raw.notna() | load_futures().notna().any(axis=1).reindex(d.index, fill_value=False)
    if quote_calendar:
        observed = d.wti_raw.notna() | d.yahoo_cl.notna()
        has_trade &= (d.index < "2010-01-01") | observed
    d = d.loc[has_trade].copy()
    d["target_date"] = d.index.to_series().shift(-HORIZON)
    d["wti_target"] = d.wti_raw.shift(-HORIZON)
    d["usable"] = d.split.notna() & d.split.eq(d.split.shift(-HORIZON)) & d.wti_raw.notna() & d.wti_target.notna()
    q = quotes.reindex(d.index)
    x = pd.DataFrame(index=d.index)
    x["basis"] = d.yahoo_cl - d.wti_raw
    x["spread"] = d.brent - d.wti_raw
    x["trend"] = d.wti.diff(20)
    x["vol"] = d.wti.diff().rolling(20, min_periods=16).std()
    x["crack"] = 42 * (2 * q.gasoline + q.heating_oil) / 3 - d.yahoo_cl
    x["crack_change"] = x.crack.diff(20)
    x["dollar_move"] = q.dollar.diff(20)
    # Compare inventories with prior years in the same season before joining by release.
    stocks = weekly.commercial_crude_stocks
    prior = pd.concat([stocks.shift(52 * i) for i in (1, 2, 3)], axis=1)
    reports = pd.DataFrame({"inventory_anomaly": stocks / prior.mean(axis=1) - 1,
                            "draw": -stocks.diff(4) / stocks.shift(4),
                            "runs": weekly.refinery_utilization.diff(4)})
    reports.index = weekly.release_date
    for name in reports:
        x[name] = reports[name].reindex(d.index, method="ffill")
    return d, x.replace([np.inf, -np.inf], np.nan)
