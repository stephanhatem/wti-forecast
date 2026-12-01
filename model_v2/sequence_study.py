"""Compare single- and multi-horizon LSTMs with rolling fits and three seeds.

The network predicts residuals relative to the known futures quote. A second
variant shares the sequence representation across 5-, 10-, and 20-day tasks.
All three training labels must mature before the forecast cutoff. Both models
have the same input dates, parameter budget and optimizer settings.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler
from torch import nn

from .refine import dataset
from .walk_forward import ENERGY, OUT

SEEDS = (5, 17, 43)
COLS = ENERGY + ["implied_vol", "brent_basis"]
HORIZONS = (5, 10, 20)


class Network(nn.Module):
    def __init__(self, nout):
        super().__init__()
        self.encoder = nn.LSTM(len(COLS), 16, batch_first=True)
        self.head = nn.Linear(16, nout)

    def forward(self, x):
        return self.head(self.encoder(x)[0][:, -1])


def run_fold(d, features, cutoff, rows, epochs=20, export=None):
    x = features[COLS].ffill(limit=2)
    valid = x.notna().all(axis=1).rolling(60).sum().eq(60)
    labels = pd.DataFrame({h: d.wti_raw.shift(-h) - d.yahoo_cl for h in HORIZONS})
    # Historical training dates only; future official outcomes extend live scoring only.
    eligible = valid & d.usable & d.target_date.lt(cutoff) & labels.notna().all(axis=1)
    train = np.flatnonzero(eligible)
    origins = rows[valid.iloc[rows].to_numpy()]
    scaler = RobustScaler().fit(x.loc[x.index < cutoff].dropna())
    values = scaler.transform(x).clip(-5, 5)
    # Retain every other session from a 60-day window, newest observation included.
    offsets = np.arange(-58, 1, 2)
    def windows(which):
        return torch.from_numpy(values[which[:, None] + offsets].astype("float32"))
    train_x, check_x = windows(train), windows(origins)
    sigma = labels.loc[eligible].abs().median().clip(lower=1)
    normalized = (labels.iloc[train] / sigma).clip(-8, 8)
    forecasts = pd.DataFrame(index=d.index[rows])
    tasks = [("multi", list(HORIZONS))] if export is not None else [("single", [20]), ("multi", list(HORIZONS))]
    if export is not None:
        export.update(center=scaler.center_, scale=scaler.scale_, target_scale=sigma.to_numpy(),
                      columns=np.array(COLS), horizons=np.array(HORIZONS), seeds=np.array(SEEDS),
                      cutoff=np.array(str(cutoff.date())), last_label=np.array(str(d.loc[eligible, "target_date"].max().date())),
                      train_rows=np.array(len(train)))
    for name, horizons in tasks:
        y = torch.from_numpy(normalized[horizons].to_numpy(dtype="float32", copy=True))
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = Network(len(horizons))
            optim = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.01)
            for epoch in range(1, epochs + 1):
                for batch in torch.randperm(len(train)).split(128):
                    loss = nn.functional.smooth_l1_loss(model(train_x[batch]), y[batch])
                    optim.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optim.step()
                if epoch in (5, 12, 20):
                    with torch.no_grad():
                        change = model(check_x)[:, -1].numpy() * sigma[20]
                    forecasts.loc[d.index[origins], f"{name}_{epoch}_{seed}"] = (
                        d.yahoo_cl.iloc[origins] + change)
            if export is not None:
                for key, value in model.state_dict().items():
                    export[f"{seed}/{key}"] = value.detach().numpy().copy()
    return forecasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    d, x = dataset()
    groups = ["evaluation"] if args.evaluation else list(range(2016, 2024))
    output = []
    for group in groups:
        mask = d.index.year == group if isinstance(group, int) else d.split.isin(["val", "test", "live"])
        rows = np.flatnonzero(mask & d.usable)
        cutoff = d.index[rows[0]]
        frame = run_fold(d, x, cutoff, rows)
        frame["actual"] = d.wti_target
        frame["market"] = d.yahoo_cl
        frame["period"] = group if isinstance(group, int) else d.split.reindex(frame.index)
        output.append(frame)
        print(f"Completed {group}: {len(frame)} dates", flush=True)
    pd.concat(output).to_csv(OUT / ("sequence_eval.csv" if args.evaluation else "sequence_history.csv"))


if __name__ == "__main__":
    main()

