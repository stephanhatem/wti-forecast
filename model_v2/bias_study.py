"""Exploratory online bias correction; fixed one-year window and half correction.

The rule was proposed after inspecting evaluation-period bias. Its date-by-date
inputs are causal but this historical evaluation is exploratory.
"""
import numpy as np
import pandas as pd

from .refine import dataset
from .report import read
from .walk_forward import OUT


def corrections(p, name):
    observed = p.dropna(subset=["actual", "target_date", name]).sort_values("target_date")
    times = pd.DatetimeIndex(observed.target_date)
    residuals = (observed.actual - observed[name]).to_numpy()
    offsets = []
    for cutoff in times.searchsorted(p.index, side="left"):
        past = residuals[max(0, cutoff-252):cutoff]
        offsets.append(.5 * np.median(past) if len(past) >= 126 else 0.)
    return pd.Series(offsets, index=p.index)


def main():
    d, _ = dataset()
    n = read("sequence_history.csv")
    h = read("risk_history.csv")[["risk", "market", "actual"]].copy()
    h["network"] = n.filter(regex="^multi_12_").mean(axis=1)
    f = read("selected_forecasts.csv").rename(columns={"forecast":"risk"})
    f["network"] = read("network_forecasts.csv").forecast_20d
    p = pd.concat([h, f[["risk", "market", "network", "actual"]]]).sort_index()
    p["target_date"] = d.target_date
    p["split"] = d.split
    for name in ["risk", "network", "market"]:
        p[name + "_offset"] = corrections(p, name)
        p[name + "_corrected"] = p[name] + p[name + "_offset"]
    p.to_csv(OUT / "bias_forecasts.csv")
    names = [n for n in p if n.endswith("_corrected")] + ["market", "risk", "network"]
    print(p[names].sub(p.actual,axis=0).abs().groupby(p.split).mean().round(3))


if __name__ == "__main__":
    main()
