"""Train, save, and run the fixed three-seed multi-horizon LSTM."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .refine import dataset, origin_data
from .sequence_study import COLS, HORIZONS, SEEDS, Network, run_fold
from .walk_forward import OUT

ARTIFACT = OUT / "multi_horizon_lstm.npz"


def predict(model_file, d, x, dates):
    """Return forecasts for supplied origin dates, even when outcomes are unknown."""
    values = x[COLS].ffill(limit=2)
    dates = pd.DatetimeIndex(dates)
    rows = values.index.get_indexer(dates)
    if (rows < 0).any():
        raise ValueError("Forecast origin is absent from the data")
    result = pd.DataFrame(index=dates, columns=HORIZONS, dtype=float)
    with np.load(model_file, allow_pickle=False) as checkpoint:
        if checkpoint["columns"].tolist() != COLS or checkpoint["horizons"].tolist() != list(HORIZONS):
            raise ValueError("Checkpoint feature or horizon order does not match")
        cutoff = pd.Timestamp(checkpoint["cutoff"].item())
        if (dates < cutoff).any():
            raise ValueError(f"This checkpoint is valid for origins on or after {cutoff.date()}")
        valid = values.notna().all(axis=1).rolling(60).sum().eq(60)
        rows = rows[valid.iloc[rows].to_numpy() & d.yahoo_cl.iloc[rows].notna().to_numpy()]
        if not len(rows):
            return result
        matrix = ((values.to_numpy() - checkpoint["center"]) / checkpoint["scale"]).clip(-5, 5)
        windows = torch.from_numpy(matrix[rows[:, None] + np.arange(-58, 1, 2)].astype("float32"))
        outputs = []
        for seed in checkpoint["seeds"]:
            net = Network(len(HORIZONS))
            net.load_state_dict({k: torch.from_numpy(checkpoint[f"{seed}/{k}"])
                                 for k in net.state_dict()})
            net.eval()
            with torch.inference_mode():
                outputs.append(net(windows).numpy())
        result.loc[d.index[rows], :] = (np.mean(outputs, axis=0) * checkpoint["target_scale"]
                                       + d.yahoo_cl.iloc[rows].to_numpy()[:, None])
    return result


def train(d, x, cutoff, artifact):
    packed = {}
    rows = np.flatnonzero((d.index >= cutoff) & d.wti_raw.notna() & d.yahoo_cl.notna())
    reference = run_fold(d, x, cutoff, rows, epochs=12, export=packed)
    temporary = artifact.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **packed)
    restored = predict(temporary, d, x, d.index[rows])
    original = reference[[f"multi_12_{s}" for s in SEEDS]].mean(axis=1)
    np.testing.assert_allclose(restored[20], original, atol=2e-5, equal_nan=True)
    temporary.replace(artifact)
    print(f"Saved {artifact.name} trained on {packed['train_rows']} origins; "
          f"latest matured training label {packed['last_label']}.")
    return restored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="refit the frozen research model")
    parser.add_argument("--date", help="as-of forecast date (default: last project origin)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    d, x = dataset() if args.train else origin_data()
    if args.train:
        research = train(d, x, pd.Timestamp("2024-01-01"), ARTIFACT)
        research.rename(columns=lambda n: f"forecast_{n}d").to_csv(OUT / "network_forecasts.csv")
    date = pd.Timestamp(args.date) if args.date else d.index.max()
    forecast = predict(ARTIFACT, d, x, [date]).loc[date]
    if forecast.isna().any():
        raise SystemExit("Insufficient recent market data for that forecast origin")
    print(json.dumps({"origin": str(date.date()), "spot": float(d.at[date, "wti_raw"]),
                      **{f"forecast_{h}d": round(v, 2) for h, v in forecast.items()}}, indent=2))


if __name__ == "__main__":
    main()
