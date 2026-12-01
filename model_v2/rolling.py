"""Quarterly refits and causal forecast calibration using only matured outcomes.

Run from the root with python -m model_v2.rolling. This is a separate simulation
of periodic deployment. Its later forecasts may use earlier evaluation outcomes.
"""
import numpy as np
import pandas as pd

from .refine import Spec, dataset, fit_predict, scale
from .walk_forward import OUT

SPEC = Spec("risk", risk=True)
LOOKBACK = 504


def rolling_forecasts(d, x):
    dates = d.index[(d.index >= "2014") & d.wti_raw.notna() & d.yahoo_cl.notna()]
    parts = []
    for quarter in dates.to_period("Q").unique():
        batch = dates[dates.to_period("Q") == quarter]
        pred = fit_predict(d, x, SPEC, batch.min(), batch)
        part = pd.DataFrame({"refit": pred, "fit_cutoff": batch.min()}, index=batch)
        parts.append(part)
    p = pd.concat(parts)
    p["market"], p["spot"], p["actual"] = d.yahoo_cl, d.wti_raw, d.wti_target
    p["target_date"], p["split"], p["scale"] = d.target_date, d.split, scale(x)
    p["half"] = (p.market + p.refit) / 2
    return p


def calibrate(p):
    # Online calibration uses up to two trading years of already settled errors.
    # Stable sort enables a causal lookup even when a calendar has missing labels.
    history = p.dropna(subset=["refit", "actual", "scale", "target_date"]).sort_values("target_date")
    completion = pd.DatetimeIndex(history.target_date)
    actual, market, refit, vol = (history[c].to_numpy() for c in ["actual", "market", "refit", "scale"])
    result = p.copy()
    output = []
    for date, row in p.iterrows():
        stop = completion.searchsorted(date, side="left")
        idx = slice(max(0, stop - LOOKBACK), stop)
        if stop < 126 or pd.isna(row.refit) or pd.isna(row.scale):
            output.append((np.nan,) * 6)
            continue
        # Select how far to move from the market in 25% increments. The
        # candidate weights and lookback are fixed for every forecast date.
        weights = np.arange(5) / 4
        residual = actual[idx] - market[idx]
        moves = refit[idx] - market[idx]
        losses = np.abs(residual[:, None] - moves[:, None] * weights)
        weight = weights[losses.mean(axis=0).argmin()]
        forecast = row.market + weight * (row.refit - row.market)
        # Calibrate the fixed half-blend separately; using that same historic
        # residual distribution avoids fitting weights on interval labels.
        signed = (actual[idx] - (market[idx] + .5 * moves)) / vol[idx]
        endpoints = row.half + row.scale * np.quantile(signed, [.10, .90, .025, .975])
        output.append((weight, forecast, *endpoints))
    columns = ["weight", "adaptive", "low80", "high80", "low95", "high95"]
    result[columns] = np.array(output)
    return result


def main():
    d, x = dataset()
    p = calibrate(rolling_forecasts(d, x))
    p = p.loc[d.usable.reindex(p.index) & (p.index >= "2016")]
    p.to_csv(OUT / "rolling.csv")
    errors = p[["market", "half", "refit", "adaptive"]].sub(p.actual, axis=0).abs().dropna()
    print(errors.groupby(p.split).mean().round(3))
    print(errors.loc[:"2023"].groupby(errors.loc[:"2023"].index.year).mean().round(3))


if __name__ == "__main__":
    main()
