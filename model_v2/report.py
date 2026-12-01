"""Produce matched comparisons, uncertainty estimates, and presentation figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .refine import dataset
from .walk_forward import OUT

LABELS = {"spot": "Today's spot", "market": "Yahoo futures", "original_lstm": "Original LSTM",
          "change_lstm": "Change-feature LSTM", "v2": "Earlier futures model",
          "risk": "Risk regression", "network": "Multi-horizon LSTM"}


def read(name):
    return pd.read_csv(OUT / name, index_col="date", parse_dates=["date"])


def bootstrap(values, block=20):
    """Paired circular block bootstrap of mean loss difference; CI is descriptive."""
    a = np.asarray(values)
    rng = np.random.default_rng(345)
    starts = rng.integers(0, len(a), size=(5000, int(np.ceil(len(a) / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % len(a)).reshape(5000, -1)[:, :len(a)]
    return np.quantile(a[idx].mean(axis=1), [.025, .975])


def summaries(p):
    metrics, differences, phases = [], [], []
    for split, group in p.groupby("split", sort=False):
        models = [name for name in LABELS if group[name].notna().any()]
        g = group.dropna(subset=models + ["actual"])
        for name in models:
            errors = g[name] - g.actual
            direction = g[name] - g.spot
            calls = direction.ne(0)
            hit = (np.sign(direction[calls]) == np.sign((g.actual - g.spot)[calls])).mean()
            metrics.append([split, name, len(g), errors.abs().mean(), np.sqrt((errors**2).mean()),
                            errors.mean(), int(calls.sum()), hit])
        for name in ("network", "risk"):
            for ref in [n for n in ["market", "original_lstm", "v2"] if n in models]:
                paired = (g[name]-g.actual).abs() - (g[ref]-g.actual).abs()
                # A 35-origin series contains too few complete 20-day blocks for a useful CI.
                for block in (20, 40):
                    lo, hi = bootstrap(paired, block) if len(g) >= 4*block else (np.nan, np.nan)
                    differences.append([split, name, ref, block, len(g), paired.mean(), lo, hi])
                # Phase sensitivity of approximately non-overlapping origin schedules.
                for phase in range(20):
                    s = paired.iloc[phase::20]
                    phases.append([split, name, ref, phase, len(s), s.mean()])
    metrics = pd.DataFrame(metrics, columns=["split","model","n","MAE","RMSE","bias","calls","direction"])
    metrics.to_csv(OUT / "benchmark.csv", index=False)
    pd.DataFrame(differences, columns=["split","model","reference","block","n","difference","lo95","hi95"]
                 ).to_csv(OUT / "paired_errors.csv", index=False)
    pd.DataFrame(phases, columns=["split","model","reference","phase","n","difference"]
                 ).to_csv(OUT / "origin_sensitivity.csv", index=False)
    return metrics


def charts(p, metrics):
    names = list(LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained", sharey=True)
    for ax, split in zip(axes, ["val", "test"]):
        s = metrics.query("split == @split").set_index("model").loc[names]
        bars = ax.barh(range(len(names)), s.MAE,
                       color=["#a7afb4"]*5 + ["#167661", "#355c9a"])
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
        ax.set_xlim(0, s.MAE.max()*1.18)
        ax.set_title(f"{'Validation' if split == 'val' else 'Test'} · {s.n.iloc[0]} origins")
        ax.set_xlabel("Mean absolute error ($/barrel)")
        ax.spines[["right","top"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("WTI spot forecasts, 20 trading days ahead", fontsize=15)
    fig.savefig(OUT / "forecast_comparison.png", dpi=180)
    plt.close(fig)
    chart = p.set_index("target_date").sort_index()
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout="constrained",
                             gridspec_kw={"height_ratios":[2,1]}, sharex=True)
    for name, color, label in [("actual","#24282b","Observed spot"),("network","#456bab","LSTM forecast"),
                               ("risk","#00856b","Regression forecast")]:
        for i, (_, segment) in enumerate(chart.groupby("split", sort=False)):
            axes[0].plot(segment.index, segment[name], color=color,
                         label=label if i == 0 else None, lw=1.2)
    axes[0].legend(ncol=3)
    axes[0].set_ylabel("$/barrel")
    axes[0].set_title("Forecasts aligned to the day the price was observed")
    for name, color in [("risk","#00856b"), ("network","#456bab")]:
        gains = (chart.market-chart.actual).abs() - (chart[name]-chart.actual).abs()
        for _, s in gains.groupby(chart.split, sort=False):
            axes[1].plot(s.index, s.rolling(20).mean(), color=color)
    axes[1].axhline(0, lw=1, color="#555")
    axes[1].set_ylabel("$/barrel")
    axes[1].set_title("20-origin average error reduction versus Yahoo futures (higher is better)")
    fig.savefig(OUT / "forecast_path.png", dpi=180)
    plt.close(fig)


def main():
    p = read("selected_forecasts.csv").rename(columns={"forecast":"risk"})
    p["target_date"] = pd.to_datetime(p.target_date)
    p["network"] = read("network_forecasts.csv").forecast_20d
    prior = read("forecasts.csv")
    np.testing.assert_allclose(prior.actual, p.loc[prior.index, "actual"])
    extended = read("prior_extended.csv")
    for n in ("original_lstm", "change_lstm", "v2"):
        p[n] = extended[n]
    metrics = summaries(p)
    charts(p, metrics)
    logs = [json.loads(path.read_text()) for path in
            (OUT.parent / "results" / "llm_logs").glob("*_gpt-5.4-mini_*.json")]
    llm = pd.Series({pd.Timestamp(item["date"]):item["forecast"] for item in logs})
    common = p.reindex(llm.index).assign(llm=llm).dropna(subset=[*LABELS, "llm"])
    common[[*LABELS,"llm"]].sub(common.actual,axis=0).abs().mean().rename("MAE").to_csv(OUT / "llm_dates.csv")
    d, _ = dataset()
    pred = read("network_forecasts.csv")
    by_horizon = []
    for h in (5, 10, 20):
        if h == 20:
            actual = d.wti_target
        else:
            actual = d.wti_raw.shift(-h)
        for split in ("val","test"):
            same_split = d.split.eq(split) & d.split.shift(-h).eq(split)
            group = pd.concat([pred[f"forecast_{h}d"], actual, d.yahoo_cl],axis=1,sort=False).loc[same_split].dropna()
            for col, name in ((0,"network"), (2,"market")):
                by_horizon.append((h, split, name, len(group), (group.iloc[:,col]-group.iloc[:,1]).abs().mean()))
    pd.DataFrame(by_horizon, columns=["horizon","split","model","n","MAE"]).to_csv(OUT/"horizons.csv",index=False)
    for split, s in p.groupby("split"):
        biggest = (s.actual-s.spot).abs().nlargest(3).index
        print(split, "largest moves by origin:", biggest.strftime("%Y-%m-%d").tolist())
    print(metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
