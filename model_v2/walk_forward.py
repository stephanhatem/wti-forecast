"""Annual out-of-sample predictions with fixed, pre-declared candidate designs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from .market_features import load

OUT = Path(__file__).parent
CORE = ["basis", "spread", "trend", "vol"]
ENERGY = CORE + ["crack", "crack_change", "dollar_move"]
FUND = ["inventory_anomaly", "draw", "runs"]


def neural(x, target, train, rows, seed):
    # Sample one observation per week across 12 weeks to avoid treating repeated
    # weekly fundamentals as independent reports.
    torch.manual_seed(seed)
    scaler = RobustScaler().fit(x.iloc[train])
    values = scaler.transform(x).clip(-5, 5)
    offsets = np.arange(-55, 1, 5)
    def windows(idx):
        return torch.tensor(values[idx[:, None] + offsets], dtype=torch.float32)
    xx, yy = windows(train), torch.tensor(target.iloc[train].clip(-20, 20).values / 5,
                                          dtype=torch.float32)
    lstm = nn.LSTM(x.shape[1], 12, batch_first=True)
    head = nn.Linear(12, 1)
    optimizer = torch.optim.AdamW([*lstm.parameters(), *head.parameters()], lr=.001)
    for _ in range(12):
        for batch in torch.randperm(len(train)).split(128):
            pred = head(lstm(xx[batch])[0][:, -1]).flatten()
            loss = nn.functional.smooth_l1_loss(pred, yy[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return 5 * head(lstm(windows(rows))[0][:, -1]).flatten().numpy()


def forecast_fold(d, x, rows, cutoff):
    residual = d.wti_target - d.yahoo_cl
    mask = (d.target_date < cutoff) & d.usable & x.notna().all(axis=1) & residual.notna()
    training = np.flatnonzero(mask)
    o = pd.DataFrame(index=d.index[rows])
    o["spot"] = d.wti.iloc[rows]
    o["market"] = d.yahoo_cl.iloc[rows]
    for name, cols in [("core", CORE), ("markets", ENERGY), ("fundamentals", CORE + FUND),
                       ("all", ENERGY + FUND)]:
        scaler = RobustScaler().fit(x[cols].iloc[training])
        a = scaler.transform(x[cols].iloc[training]).clip(-5, 5)
        b = scaler.transform(x[cols].iloc[rows]).clip(-5, 5)
        reg = HuberRegressor(alpha=len(a)*.03, max_iter=250).fit(a, residual.iloc[training])
        o[name] = o.market + reg.predict(b)
        if name == "all":
            tree = HistGradientBoostingRegressor(loss="absolute_error", max_iter=50,
                    max_leaf_nodes=5, min_samples_leaf=90, learning_rate=.04,
                    early_stopping=False, random_state=42).fit(a, residual.iloc[training])
            o["tree"] = o.market + tree.predict(b)
    o["sequence"] = np.nan
    sequence_x = x.ffill(limit=2)
    has_window = sequence_x.notna().all(axis=1).rolling(56).sum().eq(56).to_numpy()
    train_seq = training[has_window[training]]
    rows_seq = rows[has_window[rows]]
    if len(rows_seq):
        forecasts = [neural(sequence_x, residual, train_seq, rows_seq, seed) for seed in (13, 31, 47)]
        o.loc[d.index[rows_seq], "sequence"] = d.yahoo_cl.iloc[rows_seq] + np.mean(forecasts, axis=0)
    o["blend"] = o[["market", "all", "tree", "sequence"]].mean(axis=1, skipna=False)
    o["actual"] = d.wti_target.iloc[rows]
    return o


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    d, x = load()
    groups = ([(str(y), d.index.year == y) for y in range(2016, 2024)]
              if not args.evaluation else [(s, d.split.eq(s)) for s in ["val", "test", "live"]])
    frames = []
    for name, group in groups:
        rows = np.flatnonzero(group & d.usable & x.notna().all(axis=1))
        # Freeze evaluation fit at start of validation, matching the earlier LSTMs.
        cutoff = pd.Timestamp("2024-01-01") if args.evaluation else d.index[rows[0]]
        frame = forecast_fold(d, x, rows, cutoff)
        frame["period"] = name
        frames.append(frame)
        print(name, len(frame), flush=True)
    combined = pd.concat(frames)
    combined.to_csv(OUT / ("evaluation.csv" if args.evaluation else "historical.csv"))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

