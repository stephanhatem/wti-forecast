"""Replay model selection using only earlier folds and score conditional errors."""
import pandas as pd

from .refine import dataset
from .report import read
from .walk_forward import OUT


def main():
    d, x = dataset()
    n = read("sequence_history.csv")
    h = read("risk_history.csv")
    candidates = h[["market", "markets", "risk"]].copy()
    for task in ("single", "multi"):
        for epoch in (5, 12, 20):
            candidates[f"{task}_{epoch}"] = n.filter(regex=f"^{task}_{epoch}_").mean(axis=1)
    candidates = candidates.dropna()
    losses = candidates.sub(d.wti_target.reindex(candidates.index), axis=0).abs()
    replay = []
    for year in range(2019, 2024):
        cutoff = pd.Timestamp(year, 1, 1)
        past = losses.loc[d.target_date.reindex(losses.index) < cutoff]
        winner = past.groupby(past.index.year).mean().mean().idxmin()
        future = losses.loc[str(year)]
        replay.append((year, winner, len(future), future[winner].mean(), future.market.mean()))
    table = pd.DataFrame(replay, columns=["year","selected_from_prior_years","n","selected_MAE","market_MAE"])
    table.to_csv(OUT / "selection_replay.csv", index=False)
    print(table.round(3))
    p = read("selected_forecasts.csv")
    p["network"] = read("network_forecasts.csv").forecast_20d
    p["change_lstm"] = read("prior_extended.csv").change_lstm
    threshold = x.loc[d.split.eq("train"), "vol"].quantile(.75)
    p["volatility"] = x.vol.gt(threshold).map({True:"upper_quartile", False:"ordinary"})
    rows = []
    for (split, vol), g in p.groupby(["split","volatility"]):
        for name in ("forecast","market","network","change_lstm"):
            error = g[name]-g.actual
            rows.append([split, vol, name, len(error), error.abs().mean(), error.mean(),threshold])
    pd.DataFrame(rows,columns=["split","volatility","model","n","MAE","bias","training_threshold"]
                 ).to_csv(OUT / "volatility_scores.csv", index=False)


if __name__ == "__main__":
    main()
