"""Print the project's core numerical results and rebuild the comparison tables and charts.

python results.py           prints the core benchmark (sections 1-10), then the v3-v5
                            research extensions (sections 11-13). Offline, ~15 seconds.

python results.py --train refits the v3 quant models from the downloaded sources.
python results.py --llm reruns the pinned local checkpoint (see README for setup).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


def header(text):
    print("\n" + "=" * len(text))
    print(text)
    print("=" * len(text))
V2, OUT = ROOT/"model_v2", ROOT/"model_v3"


def read(folder, name):
    return pd.read_csv(folder/name,index_col="date",parse_dates=["date"])


def score(frame, names, period):
    g = frame.dropna(subset=names+["wti_target","wti_raw","market"])
    rows = []
    for name in names:
        err = g[name]-g.wti_target
        move = g[name]-g.wti_raw
        actual_move = g.wti_target-g.wti_raw
        calls = move.abs().gt(.005)
        correct = np.sign(move[calls]).eq(np.sign(actual_move[calls]))
        rows.append(dict(period=period,model=name,eligible=len(frame),n=len(g),MAE=err.abs().mean(),
                         RMSE=np.sqrt(err.pow(2).mean()),bias=err.mean(),calls=int(calls.sum()),
                         direction=correct.mean(),up_call_rate=move[calls].gt(0).mean(),
                         up_actual_rate=actual_move[calls].gt(0).mean(),
                         gain_vs_market=(g.market-g.wti_target).abs().mean()-err.abs().mean()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--llm",action="store_true")
    args = parser.parse_args()
    modules = (["train","ensemble","quotes_only"] if args.train else []) + (["llm","llm_control"] if args.llm else [])
    for mod in modules:
        subprocess.run([sys.executable,"-m","model_v3."+mod],check=True,cwd=ROOT)
    from model_v3.diagnostics import main as diagnostics
    diagnostics()
    f = read(OUT,"forecasts.csv")
    x = read(OUT,"origin_snapshot.csv")
    f["adaptive"] = read(OUT,"ensemble.csv").adaptive
    f["quotes_only"] = read(OUT,"quote_forecasts.csv").quotes_only
    f["persistence"] = f.wti_raw
    reference = read(V2,"selected_forecasts.csv")
    np.testing.assert_allclose(f.loc[reference.index,"wti_target"],reference.actual)
    np.testing.assert_allclose(f.loc[reference.index,"market"],reference.market)
    assert pd.to_datetime(f.loc[reference.index,"target_date"]).equals(pd.to_datetime(reference.target_date))
    prior = read(V2,"prior_extended.csv")
    f = f.join(prior)
    f["v2_risk"] = read(V2,"selected_forecasts.csv").forecast
    f["v2_network"] = read(V2,"network_forecasts.csv").forecast_20d
    f["period"] = f.split.where(f.split.ne("train"),f.index.year.astype(str))
    old = [json.loads(p.read_text()) for p in sorted((ROOT/"results"/"llm_logs").glob("*_gpt-5.4-mini_*.json"))]
    f["original_llm"] = pd.Series({pd.Timestamp(r["date"]):r["forecast"] for r in old})
    local = read(OUT,"llm_forecasts.csv")
    f = f.join(local[["trend_llm","structured_llm"]])
    f = f.join(read(OUT,"llm_control.csv"))
    f["hybrid"] = .5*f.structured_llm + .5*f.full
    f["original_hybrid"] = .5*f.original_llm + .5*f.full
    f["post_release"] = f.index > pd.Timestamp("2024-11-05")
    quant = ["persistence","market","original_lstm","change_lstm","v2","v2_risk","v2_network",
             "selected","core","full","half","tails","direction","quotes_only","adaptive"]
    models = ["market","core","full","half","tails","direction","selected","quotes_only","adaptive"]
    rows, groups, importance, extremes = [],[],[],[]
    historic = f.index < "2024-01-01"
    limit = (x.wti_target-x.wti_raw).abs().loc[x.usable & x.target_date.lt("2015-01-01")].quantile(.9)
    vol_limit = x.loc[x.index < "2015","vol"].quantile(.75)
    for period,g in f.groupby("period",sort=False):
        is_hist = str(period).isdigit()
        names = models if is_hist else quant
        if is_hist and int(period)<2017:
            names = [n for n in names if n!="adaptive"]
        rows.extend(score(g,names,period))
        if not is_hist:
            for label,mask in {"large realized move":(g.wti_target-g.wti_raw).abs()>=limit,
                               "ordinary realized move":(g.wti_target-g.wti_raw).abs()<limit,
                               "high origin volatility":x.vol.reindex(g.index)>vol_limit,
                               "ordinary origin volatility":x.vol.reindex(g.index)<=vol_limit}.items():
                groups += [dict(**r,regime=label) for r in score(g.loc[mask],names,period)]
            for name in ["full","adaptive","original_lstm","market"]:
                misses = g.loc[(g[name]-g.wti_target).abs().nlargest(5).index]
                for date,r in misses.iterrows():
                    extremes.append(dict(period=period,model=name,date=date.date(),target_date=r.target_date,
                        predicted_change=r[name]-r.wti_raw,observed_change=r.wti_target-r.wti_raw,
                        error=r[name]-r.wti_target,futures_change=r.market-r.wti_raw,
                        prior_trend=x.at[date,"trend"],prior_vol=x.at[date,"vol"]))
        ab = ["full","omit_curve","omit_refining","omit_risk","omit_macro","inventory_diagnostic"]
        a = g.dropna(subset=ab)
        for name in ab[1:]:
            diff = (a[name]-a.wti_target).abs()-(a.full-a.wti_target).abs()
            importance.append(dict(period=period,variant=name,n=len(a),MAE_change=diff.mean()))
    extension = read(OUT,"extension.csv")
    extension["persistence"] = extension.wti_raw
    rows += score(extension,["market","persistence","quotes_only"],"extension_5")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(groups).to_csv(OUT/"regimes.csv",index=False)
    pd.DataFrame(extremes).to_csv(OUT/"largest_errors.csv",index=False)
    pd.DataFrame(importance).to_csv(OUT/"ablations.csv",index=False)
    rows = []
    for label,mask,include_old in [("original_20",f.original_llm.notna(),True),
                    ("post_release_val",f.post_release & f.split.eq("val"),True),
                    ("post_release_test",f.split.eq("test"),False),("post_release_live",f.split.eq("live"),False)]:
        names = quant+["trend_llm","structured_llm","hybrid","neutral_llm","debiased_llm"]
        if include_old:
            names += ["original_llm","original_hybrid"]
        rows += score(f.loc[mask & f.structured_llm.notna()],names,label)
    lm = pd.DataFrame(rows)
    lm.to_csv(OUT/"llm_scores.csv",index=False)
    oldrows = f.dropna(subset=["original_llm"])
    trend = oldrows.wti_raw - x.wti_raw.shift(20).reindex(oldrows.index)
    tracking = pd.DataFrame({"previous_move":trend,"predicted_move":oldrows.original_llm-oldrows.wti_raw,
                             "realized_move":oldrows.wti_target-oldrows.wti_raw})
    tracking.to_csv(OUT/"momentum_diagnostic.csv")
    f.loc[f.structured_llm.notna()].to_csv(OUT/"matched_llm_predictions.csv")
    plot = metrics[metrics.period.isin(["val","test","live"])].pivot(index="model",columns="period",values="gain_vs_market")
    fig,axes = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    plot.loc[["original_lstm","change_lstm","v2_network","v2_risk","full","adaptive"],
             ["val","test","live"]].plot.barh(ax=axes[0],color=["#9aabba","#006e83","#ce8440"])
    axes[0].set_yticks(range(6),["Original LSTM","Change-feature LSTM","v2 multi-horizon LSTM","v2 risk regression","v3 ridge regression","v3 adaptive ensemble"])
    axes[0].axvline(0,color="black",lw=.7)
    axes[0].set(xlabel="Reduction in MAE vs futures ($/barrel)",ylabel="",title="Quantitative models · shared dates")
    lp = lm.pivot(index="model",columns="period",values="gain_vs_market")
    lp.loc[["original_llm","original_hybrid","trend_llm","structured_llm","full","hybrid"],
           ["original_20","post_release_test"]].plot.barh(ax=axes[1],color=["#9aabba","#006e83"])
    axes[1].set_yticks(range(6),["Original LLM","Original LLM + ridge","Trend prompt","Structured prompt","Ridge regression","Structured LLM + ridge"])
    axes[1].legend(["Original dates (20)","Post-release test (12)"],fontsize=8)
    axes[1].axvline(0,color="black",lw=.7)
    axes[1].set(xlabel="Reduction in MAE vs futures ($/barrel)",ylabel="",title="Language model experiments · sampled dates")
    fig.savefig(OUT/"comparison.png",dpi=165)
    plt.close(fig)
    header("11. Research extension v3: ridge and adaptive ensemble vs. futures (MAE, $/barrel)")
    print("Selected model:",json.loads((OUT/"weights.json").read_text())["winner"])
    print(metrics[metrics.model.isin(["persistence","market","full","adaptive","original_lstm"]) &
                  metrics.period.isin(["val","test","live"])].pivot(index="model",columns="period",values="MAE").round(3))
    header("12. Language-model prompt experiments on sampled dates (MAE, $/barrel)")
    print(lm[lm.model.isin(["original_llm","trend_llm","structured_llm","full","hybrid","market"])].pivot(
        index="model",columns="period",values="MAE").round(3))
    print("Original LLM trend correlation:",round(tracking.previous_move.corr(tracking.predicted_move),3))
    # Rebuild the later risk and physical research from saved forecasts, offline.
    header("13. Research extensions v4-v5: physical-market and structured-news features (MAE, $/barrel)")
    sys.stdout.flush()
    for module in ("model_v4.report", "model_v5.analysis", "model_v5.report"):
        subprocess.run([sys.executable,"-m",module],check=True,cwd=ROOT)


if __name__ == "__main__":
    # Core benchmark first (sections 1-10), then the research extensions (11-13).
    subprocess.run([sys.executable, str(ROOT / "benchmark_results.py")], check=True)
    main()
