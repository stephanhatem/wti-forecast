"""Run from the project root with python -m model_v2.experiment."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import build_dataset
from src.lstm_model import CHANGE_FEATURES, add_change_features, fit_lstm, lstm_forecast, make_windows

OUT = Path(__file__).parent


def inputs(d):
    f = add_change_features(d)
    x = pd.DataFrame(index=d.index)
    x["basis"] = d.yahoo_cl - d.wti
    x["spread"] = f.brent_wti_spread
    x["momentum"] = f.wti_change_20
    x["volatility"] = f.wti_volatility_20
    x["inventory_change"] = f.commercial_crude_stocks_change_20
    return x


def predict(d, x, cutoff, dates, columns, penalty):
    # Labels must have matured before the first forecast in the fold.
    train = d.usable & d.split.eq("train") & (d.target_date < cutoff)
    history = x.loc[train, columns].dropna()
    scale = history.std().clip(lower=1e-6)
    center = history.mean()
    z = ((history - center) / scale).clip(-4, 4)
    residual = (d.wti_target - d.yahoo_cl).loc[z.index]
    # Winsorize unusual training outcomes, including the negative-price episode.
    residual = residual.clip(*residual.quantile([0.025, 0.975]))
    coef = np.linalg.solve(z.T @ z + penalty * len(z) * np.eye(len(columns)),
                           z.T @ (residual - residual.mean()))
    adjustment = ((x.loc[dates, columns] - center) / scale).clip(-4, 4) @ coef
    return d.yahoo_cl.loc[dates] + adjustment + residual.mean()


def main():
    torch.set_num_threads(1)
    d, _ = build_dataset()
    x = inputs(d)
    if d.yahoo_cl.isna().all():
        raise SystemExit("Download the futures data first: python -m src.download_yahoo")
    folds = [d.index[d.usable & (d.index.year == year) & x.notna().all(axis=1)]
             for year in range(2018, 2024)]
    options = [(["basis"], 0.1), (["basis", "spread"], 0.5), (list(x), 1.0)]
    scores = []
    for cols, penalty in options:
        errors = [(predict(d, x, dates.min(), dates, cols, penalty)
                   - d.wti_target.loc[dates]).abs().mean() for dates in folds]
        scores.append(np.mean(errors))
        print(cols, penalty, "fold MAEs", np.round(errors, 2), "mean", round(scores[-1], 3))
    cols, penalty = options[np.argmin(scores)]
    print("Selected", cols, penalty)
    dates = d.index[d.usable & d.split.isin(["val", "test"])]
    p = pd.DataFrame({"actual": d.wti_target, "spot": d.wti, "market": d.yahoo_cl}).loc[dates]
    p["v2"] = predict(d, x, dates.min(), dates, cols, penalty)
    for name, data in [("original_lstm", make_windows(d)),
                       ("change_lstm", make_windows(add_change_features(d), CHANGE_FEATURES))]:
        model, _ = fit_lstm(data)
        p[name] = lstm_forecast(model, data)
    p["split"] = d.split
    p.to_csv(OUT / "forecasts.csv")
    metrics = []
    for split, group in p.dropna().groupby("split"):
        for name in ["spot", "market", "original_lstm", "change_lstm", "v2"]:
            error = group[name] - group.actual
            metrics.append((split, name, len(error), error.abs().mean(), np.sqrt((error**2).mean())))
    summary = pd.DataFrame(metrics, columns=["split", "model", "n", "MAE", "RMSE"])
    summary.to_csv(OUT / "scores.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

