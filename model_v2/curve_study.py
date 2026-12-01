"""Estimate the next-contract spread from observable markets for a research proxy.

Evaluate the estimate against EIA quotes wherever available and separately score
the resulting 20-session spot forecasts. The estimate is never labelled an
observed contract quote.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

from .refine import dataset
from .walk_forward import ENERGY, FUND, OUT


def fit_curve(d, x, cutoff, dates):
    cols = ENERGY + FUND + ["implied_vol", "brent_basis"]
    spread = d.f2 - d.f1
    mask = x[cols].notna().all(axis=1) & spread.notna() & (d.index < cutoff)
    # Extreme contract rolls in 2020 are real, but should not set the scale of
    # ordinary months. Median absolute loss estimates the central curve.
    z = RobustScaler().fit(x.loc[mask, cols])
    a = z.transform(x.loc[mask, cols]).clip(-5, 5)
    valid = x.loc[dates, cols].dropna()
    b = z.transform(valid).clip(-5, 5)
    actual = spread.loc[mask]
    linear = HuberRegressor(alpha=len(a)*.01, max_iter=300).fit(a, actual)
    tree = HistGradientBoostingRegressor(loss="absolute_error", max_leaf_nodes=6,
                    max_iter=80, min_samples_leaf=60, early_stopping=False,
                    random_state=13).fit(a, actual)
    out = pd.DataFrame(index=dates)
    out["true_slope"] = spread
    out["true_f2"] = d.f2
    out["market"] = d.yahoo_cl
    out.loc[valid.index, "linear_slope"] = linear.predict(b)
    out.loc[valid.index, "tree_slope"] = tree.predict(b)
    out["curve_linear"] = out.market + out.linear_slope
    out["curve_tree"] = out.market + out.tree_slope
    out["actual"] = d.wti_target
    return out


def main():
    d, x = dataset()
    parts = []
    for year in range(2016, 2024):
        dates = d.index[(d.index.year == year) & d.usable]
        part = fit_curve(d, x, dates[0], dates)
        part["period"] = str(year)
        parts.append(part)
    dates = d.index[d.split.isin(["val", "test", "live"]) & d.usable]
    part = fit_curve(d, x, pd.Timestamp("2024-01-01"), dates)
    part["period"] = d.split
    f = pd.concat([*parts, part])
    f.to_csv(OUT / "curve_study.csv")
    for field, others in [("true_slope", ["linear_slope", "tree_slope"]),
                          ("actual", ["market", "curve_linear", "curve_tree"])]:
        print(f[others].sub(f[field], axis=0).abs().groupby(f.period).mean().round(3))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
