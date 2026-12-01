"""Extend earlier-model predictions to newly matured live dates, checking parity."""
import numpy as np
import pandas as pd
import torch

from src.data import build_dataset
from src.lstm_model import add_change_features, CHANGE_FEATURES, make_windows, fit_lstm, lstm_forecast
from .experiment import inputs, predict
from .refine import dataset
from .walk_forward import OUT


def main():
    torch.set_num_threads(1)
    d, _ = build_dataset()
    extended, _ = dataset()
    live = d.split.eq("live")
    d.loc[live, ["wti_target", "usable"]] = extended.loc[live, ["wti_target", "usable"]]
    dates = d.index[d.usable & d.split.isin(["val", "test", "live"])]
    p = pd.DataFrame(index=dates)
    for name, data in [("original_lstm", make_windows(d)),
                       ("change_lstm", make_windows(add_change_features(d), CHANGE_FEATURES))]:
        model, _ = fit_lstm(data)
        p[name] = lstm_forecast(model, data)
    p["v2"] = predict(d, inputs(d), pd.Timestamp("2024-01-01"), dates, ["basis"], .1)
    original = pd.read_csv(OUT / "forecasts.csv", index_col="date", parse_dates=["date"])
    for name in p:
        np.testing.assert_allclose(p.loc[original.index, name], original[name], atol=1e-5)
    p.to_csv(OUT / "prior_extended.csv")


if __name__ == "__main__":
    main()
