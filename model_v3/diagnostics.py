"""Paired uncertainty and importance diagnostics using saved annual model fits."""
import json

import numpy as np
import pandas as pd

from .train import OUT, infer


def main():
    p = pd.read_csv(OUT/"forecasts.csv",index_col="date",parse_dates=["date"])
    x = pd.read_csv(OUT/"origin_snapshot.csv",index_col="date",parse_dates=["date"])
    p["adaptive"] = pd.read_csv(OUT/"ensemble.csv",index_col="date",parse_dates=["date"]).adaptive
    states = json.loads((OUT/"weights.json").read_text())
    p["period"] = p.split.where(p.split.ne("train"),p.index.year.astype(str))
    rng = np.random.default_rng(345)
    importance, intervals = [],[]
    for period,part in p.groupby("period"):
        f = part.dropna(subset=["full","market","wti_target"])
        xx = x.loc[f.index]
        state = states[period if period.isdigit() else "frozen"]["full"]
        original = (f.full-f.wti_target).abs().mean()
        for name in state["columns"]:
            scores = []
            for shift in (20,40,60):
                if len(f)<2*shift:
                    continue
                shuffled = xx.copy()
                shuffled[name] = np.roll(xx[name],shift)
                pred = infer(state,f.market,shuffled)
                scores.append((pred-f.wti_target).abs().mean()-original)
            if scores:
                importance.append([period,name,len(f),np.mean(scores),min(scores),max(scores)])
        for name in ["core","full","half","tails","direction","adaptive"]:
            loss = ((f[name]-f.wti_target).abs()-(f.market-f.wti_target).abs()).dropna().to_numpy()
            for block in (20,40):
                if len(loss)<4*block:
                    continue
                starts = rng.integers(len(loss),size=(2000,int(np.ceil(len(loss)/block))))
                samples = (starts[:,:,None]+np.arange(block))%len(loss)
                means = loss[samples.reshape(2000,-1)[:,:len(loss)]].mean(axis=1)
                intervals.append([period,name,block,len(loss),loss.mean(),*np.quantile(means,[.025,.975])])
    pd.DataFrame(importance,columns=["period","variable","n","mean_MAE_increase","min","max"]).to_csv(
        OUT/"variable_importance.csv",index=False)
    pd.DataFrame(intervals,columns=["period","model","block","n","MAE_minus_market","low95","high95"]).to_csv(
        OUT/"paired_intervals.csv",index=False)


if __name__ == "__main__":
    main()
