"""Fit the refined market models and generate research and operational forecasts."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import RobustScaler

from src.data import HORIZON
from .download_reference import EIA_FILE, RISK_FILE
from .market_features import load
from .walk_forward import ENERGY, OUT


@dataclass(frozen=True)
class Spec:
    name: str
    risk: bool = False
    scaled: bool = False
    years: int = 0


SPECS = [Spec("markets"), Spec("scaled", scaled=True), Spec("recent", years=5),
         Spec("risk", risk=True), Spec("scaled_risk", risk=True, scaled=True),
         Spec("recent_scaled_risk", risk=True, scaled=True, years=5)]


def origin_data(quote_calendar=False):
    d, features = load(quote_calendar=quote_calendar)
    risk = pd.read_csv(RISK_FILE, parse_dates=["date"]).set_index("date")
    # A fresh crude quote is required; an index observation can lag by two sessions.
    features["implied_vol"] = risk.ovx.reindex(d.index).ffill(limit=2)
    features["brent_basis"] = risk.brent_future.reindex(d.index) - d.yahoo_cl
    return d, features


def dataset(quote_calendar=False):
    d, features = origin_data(quote_calendar=quote_calendar)
    # Fill previously unknown outcomes strictly AFTER the last project origin.
    official = pd.read_excel(EIA_FILE, sheet_name="Data 1", header=2, index_col=0).iloc[:, 0]
    extra = official.dropna().loc[lambda s: (s.index > d.index.max()) & (s.index <= "2026-11-24")]
    prices = pd.concat([d.wti_raw, extra])
    d["target_date"] = prices.index.to_series().shift(-HORIZON).reindex(d.index)
    d["wti_target"] = prices.shift(-HORIZON).reindex(d.index)
    live = d.split.eq("live")
    d.loc[live, "usable"] = (d.wti_raw.notna() & d.wti_target.notna())[live]
    return d, features


def scale(features):
    # A dollar floor keeps quiet periods and negative prices well-defined.
    return (np.sqrt(HORIZON) * features.vol).clip(lower=1)


def fit_predict(d, x, spec, cutoff, dates, export=None):
    cols = ENERGY + (["implied_vol", "brent_basis"] if spec.risk else [])
    train = d.usable & (d.target_date < cutoff) & x[cols].notna().all(axis=1)
    if spec.years:
        train &= d.index >= cutoff - pd.DateOffset(years=spec.years)
    target = d.wti_target - d.yahoo_cl
    size = scale(x) if spec.scaled else pd.Series(1., index=x.index)
    valid = train & target.notna() & size.notna()
    design = x.loc[valid, cols]
    scaler = RobustScaler().fit(design)
    reg = HuberRegressor(alpha=len(design)*.03, max_iter=250)
    reg.fit(scaler.transform(design).clip(-5, 5), (target / size)[valid])
    if export is not None:
        export.update(columns=cols, center=scaler.center_.tolist(), scale=scaler.scale_.tolist(),
                      coef=reg.coef_.tolist(), intercept=float(reg.intercept_), scaled=spec.scaled,
                      cutoff=str(cutoff.date()), training_rows=len(design))
    prediction = pd.Series(np.nan, index=dates)
    ready = x.loc[dates, cols].dropna()
    if len(ready):
        adjustment = reg.predict(scaler.transform(ready).clip(-5, 5))
        prediction.loc[ready.index] = d.yahoo_cl[ready.index] + adjustment * size[ready.index]
    return prediction


def history(d, x):
    frames = []
    for year in range(2016, 2024):
        dates = d.index[(d.index.year == year) & d.usable]
        cutoff = dates.min()
        frame = pd.DataFrame({s.name: fit_predict(d, x, s, cutoff, dates) for s in SPECS})
        frame["market"] = d.yahoo_cl
        frame["actual"] = d.wti_target
        frame["scale"] = scale(x)
        frames.append(frame)
    return pd.concat(frames)


def main():
    d, x = dataset()
    f = history(d, x).dropna()
    names = [s.name for s in SPECS]
    errors = f[names + ["market"]].sub(f.actual, axis=0).abs()
    annual = errors.groupby(errors.index.year).mean()
    leader = annual[names].mean().idxmin()
    spec = next(s for s in SPECS if s.name == leader)
    annual.to_csv(OUT / "annual_mae.csv")
    f.to_csv(OUT / "risk_history.csv")
    (OUT / "selected.json").write_text(json.dumps(asdict(spec), indent=2) + "\n")
    print(annual.mean().sort_values())
    print("Selected", spec.name)
    # Absolute residual quantiles for descriptive 80% and 95% prediction intervals.
    normalized = (f[leader] - f.actual).abs() / f.scale
    dates = d.index[d.split.isin(["val", "test", "live"]) & d.usable]
    p = pd.DataFrame(index=dates)
    p["forecast"] = fit_predict(d, x, spec, pd.Timestamp("2024-01-01"), dates)
    p["market"], p["spot"], p["actual"] = d.yahoo_cl, d.wti_raw, d.wti_target
    p["target_date"], p["split"] = d.target_date, d.split
    for coverage in (.8, .95):
        width = scale(x) * normalized.quantile(coverage)
        p[f"low{int(coverage*100)}"] = p.forecast - width
        p[f"high{int(coverage*100)}"] = p.forecast + width
    p.to_csv(OUT / "selected_forecasts.csv")
    print(p.groupby("split").size())


if __name__ == "__main__":
    main()
