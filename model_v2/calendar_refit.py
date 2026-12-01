"""Refit the selected network on the independently quoted trading calendar."""
import numpy as np
import pandas as pd
import torch

from .network import train
from .refine import dataset
from .sequence_study import run_fold, SEEDS
from .walk_forward import OUT


def main():
    torch.set_num_threads(1)
    d, x = dataset(quote_calendar=True)
    historical = []
    for year in range(2016, 2024):
        rows = np.flatnonzero(d.usable & (d.index.year == year))
        part = run_fold(d, x, d.index[rows[0]], rows, epochs=12, export={})
        historical.append(part[[f"multi_12_{s}" for s in SEEDS]].mean(axis=1))
        print("Historical fold", year, flush=True)
    past = pd.concat(historical).rename("forecast")
    past.to_frame().assign(actual=d.wti_target, target_date=d.target_date).to_csv(OUT/"quote_calendar_history.csv")
    evaluation = train(d, x, pd.Timestamp("2024-01-01"), OUT/"quote_calendar_lstm.npz")
    evaluation.rename(columns=lambda h:f"forecast_{h}d").to_csv(OUT/"quote_calendar_forecasts.csv")
    results = evaluation[20].sub(d.wti_target).abs().loc[d.usable]
    print(results.groupby(d.split).mean().dropna().round(3))


if __name__ == "__main__":
    main()
