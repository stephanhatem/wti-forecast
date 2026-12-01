"""Availability sensitivity using only market quote inputs and delayed training labels."""
import json
import pandas as pd
import numpy as np

from .train import OUT, fit, infer
from .sources import RAW


def design(x, close, risk, energy, macro):
    # All transformed inputs are delayed one observed project session. The only
    # same-day price used in the model is the traded WTI futures anchor.
    q = pd.DataFrame(index=close.index)
    q["returns20"] = close.diff(20)
    q["vol"] = close.diff().rolling(20,min_periods=16).std()
    q["brent_basis"] = risk.brent_future-close
    q["crack"] = 42*(2*energy.gasoline+energy.heating_oil)/3-close
    q["crack_change"] = q.crack.diff(20)
    q["oil_vol"] = risk.ovx
    q["dollar_move"] = energy.dollar.diff(20)
    q["rates"] = macro.ten_year.diff(20)
    q["fear"] = macro.vix-macro.vix.rolling(60,min_periods=40).median()
    q["copper"] = macro.copper.pct_change(20,fill_method=None)
    return q.shift(1)


def read(path):
    return pd.read_csv(path,index_col="date",parse_dates=["date"])


def main():
    d = read(OUT/"origin_snapshot.csv")
    d["target_date"] = pd.to_datetime(d.target_date)
    qpath = OUT/"quote_inputs.csv"
    if not qpath.exists():
        close = d.yahoo_cl
        risk = read(RAW/"yahoo_oil_risk.csv").reindex(d.index).ffill(limit=2)
        energy = read(RAW/"yahoo_energy_markets.csv").reindex(d.index)
        macro = read(RAW/"v3_macro.csv").reindex(d.index).ffill(limit=2)
        design(d,close,risk,energy,macro).to_csv(qpath)
    q = read(qpath)
    weights, parts = {},[]
    for period in [*range(2015,2024),"frozen"]:
        mask = d.index.year==period if isinstance(period,int) else d.split.isin(["val","test","live"])
        dates = d.index[d.usable & mask]
        start = dates.min() if isinstance(period,int) else pd.Timestamp("2024-01-01")
        state = fit(d,q,start-pd.Timedelta(days=14),(list(q),"ridge",1))
        state["forecast_start"] = str(start.date())
        weights[str(period)] = state
        parts.append(infer(state,d.yahoo_cl.loc[dates],q.loc[dates]))
    p = pd.concat(parts).rename("quotes_only")
    p.to_csv(OUT/"quote_forecasts.csv")
    path = OUT/"quote_weights.json"
    path.write_text(json.dumps(weights,indent=1))
    state = json.loads(path.read_text())["frozen"]
    dates = parts[-1].index
    np.testing.assert_allclose(p.loc[dates],infer(state,d.yahoo_cl.loc[dates],q.loc[dates]),equal_nan=True)


if __name__ == "__main__":
    main()
