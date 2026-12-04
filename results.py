"""Print the project's core numerical results and rebuild the comparison tables and charts.

python results.py           prints the core benchmark (sections 1-10), then every table of the
                            final written report (Report Tables 4-9 and the Figure 4 intervals),
                            then the v3-v5 research extensions (sections 11-13). Offline, ~15 seconds.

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


def report_tables():
    """Print Tables 4-9 and the Figure 4 intervals of the final written report.

    Everything is read from committed prediction and score files, so this needs only
    pandas and numpy (no PyTorch, no downloads) and runs in a few seconds.
    """
    V4, V5, RES = ROOT/"model_v4", ROOT/"model_v5", ROOT/"results"
    ovx_limit = json.loads((V4/"weights.json").read_text())["frozen"]["threshold"]
    llm = read(RES, "llm_test_forecasts.csv")
    v4 = read(V4, "forecasts.csv")
    v3 = read(OUT, "forecasts.csv")
    net = read(V2, "network_forecasts.csv")
    point = pd.read_csv(V4/"point_scores.csv", dtype={"period": str})
    scores = pd.read_csv(RES/"llm_test_scores.csv")

    # Matched test frame: every model on the same 229 origins.
    t = llm[llm.split.eq("test")].copy()
    t["two_part"] = v4.two_part.reindex(t.index)
    t["sign_only"] = v4.sign_only.reindex(t.index)
    t["v3_full"] = v3.full.reindex(t.index)
    t["stress"] = v4.stress.reindex(t.index).astype(bool)
    assert len(t) == 229 and t[["two_part", "sign_only", "v3_full"]].notna().all().all()

    names = {"spot": "Persistence", "market": "Futures", "original_lstm": "Original LSTM",
             "change_lstm": "LSTM + change features", "network": "Multi-horizon LSTM",
             "risk": "Risk regression", "v3_full": "Extended ridge", "sign_only": "Direction + fixed size",
             "two_part": "Two-part model", "llm_no_futures": "GPT (no futures)",
             "llm_with_futures": "GPT + futures"}
    alias = {"spot": "spot", "market": "market", "original_lstm": "original_lstm",
             "change_lstm": "change_lstm", "network": "v2_lstm", "v3_full": "v3_full",
             "sign_only": "sign_only", "two_part": "two_part"}

    header("REPORT TABLE 4. Accuracy on matched origins ($/barrel)")
    mm = pd.read_csv(RES/"presentation"/"matched_mae.csv")
    val_mae = dict(zip(mm[mm.period.eq("Validation")].model, mm[mm.period.eq("Validation")].mae))
    val_map = {"spot": "Spot", "market": "Futures", "original_lstm": "Original LSTM",
               "change_lstm": "Change LSTM", "network": "v2 multi-horizon LSTM",
               "risk": "v2 risk regression", "v3_full": "v3 ridge", "two_part": "v4 direction + size"}
    live = scores[scores.split.eq("live")].set_index("model")
    rows = []
    for key, label in names.items():
        e = t[key] - t.actual
        move, real = t[key] - t.spot, t.actual - t.spot
        calls = move.abs().gt(.005)
        direction = np.nan if key == "spot" else np.sign(move[calls]).eq(np.sign(real[calls])).mean()
        if key in val_map:
            val = val_mae[val_map[key]]
        elif key == "sign_only":
            val = point.query("period=='val' and regime=='all' and model=='sign_only'").MAE.item()
        else:
            val = np.nan
        if key in live.index:
            follow = live.at[key, "MAE"]
        else:
            follow = point.query(f"period=='live' and regime=='all' and model=='{key}'").MAE.item()
        rows.append({"Model": label, "Val MAE": val, "Test MAE": e.abs().mean(),
                     "Test RMSE": np.sqrt((e**2).mean()), "Bias": e.mean(),
                     "Direction": "—" if np.isnan(direction) else f"{direction:.1%}",
                     "Follow-up MAE": follow})
    print(pd.DataFrame(rows).round(2).to_string(index=False, na_rep="—"))
    print("Validation n = 395 (GPT not run on all validation origins); test n = 229; follow-up n = 35.")

    header("REPORT FIGURE 4. Paired 95% block-bootstrap intervals, model MAE minus futures MAE (test)")
    pe = pd.read_csv(V2/"paired_errors.csv").query("split=='test' and reference=='market' and block==20")
    pi = pd.read_csv(OUT/"paired_intervals.csv").query("period=='test' and model=='full' and block==20")
    pl = pd.read_csv(RES/"llm_test_paired.csv").query("split=='test' and reference=='market'")
    boot = pd.concat([
        pe.assign(Model=pe.model.map({"risk": "Risk regression", "network": "Multi-horizon LSTM"}))
          [["Model", "difference", "lo95", "hi95"]],
        pi.assign(Model="Extended ridge (v3 ridge)").rename(columns={"MAE_minus_market": "difference",
                  "low95": "lo95", "high95": "hi95"})[["Model", "difference", "lo95", "hi95"]],
        pl.assign(Model=pl.model.map({"llm_with_futures": "GPT + futures", "llm_no_futures": "GPT (no futures)"}))
          [["Model", "difference", "lo95", "hi95"]]])
    print(boot.round(2).to_string(index=False))
    print("Negative values favor the model. Circular blocks of 20 origins.")

    header("REPORT TABLE 5. Test MAE by OVX regime at origin and by realized direction ($/barrel)")
    print(f"High volatility = prior-session OVX at or above {ovx_limit:.2f} (training upper quartile).")
    assert int(t.stress.sum()) == 130, "unexpected regime split"
    rising = t.actual > t.spot
    rows = []
    for key in ["market", "original_lstm", "network", "risk", "two_part", "llm_no_futures", "llm_with_futures"]:
        e = (t[key] - t.actual).abs()
        rows.append({"Model": names[key], f"Ordinary (n={int((~t.stress).sum())})": e[~t.stress].mean(),
                     f"High (n={int(t.stress.sum())})": e[t.stress].mean(),
                     f"Rising (n={int(rising.sum())})": e[rising].mean(),
                     f"Falling (n={int((~rising).sum())})": e[~rising].mean()})
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("Direction groups use the outcome and are diagnostic only.")

    header("REPORT TABLE 6. Quarterly comparison of futures and the multi-horizon LSTM")
    q = v4[["market", "spot", "actual", "period"]].join(net.forecast_20d, how="inner")
    q = q[q.period.isin(["val", "test"])]
    q["quarter"] = q.index.to_period("Q")
    rows = []
    for quarter, g in q.groupby("quarter"):
        if str(quarter) not in {"2025Q1", "2025Q3", "2025Q4", "2026Q1", "2026Q2"}:
            continue
        rows.append({"Quarter": str(quarter), "n": len(g),
                     "Share falling": f"{(g.actual < g.spot).mean():.1%}",
                     "Realized chg": (g.actual - g.spot).mean(), "Futures chg": (g.market - g.spot).mean(),
                     "LSTM chg": (g.forecast_20d - g.spot).mean(),
                     "Futures MAE": (g.market - g.actual).abs().mean(),
                     "LSTM MAE": (g.forecast_20d - g.actual).abs().mean(),
                     "Origins": "/".join(f"{k} {v}" for k, v in g.period.value_counts().sort_index(ascending=False).items())})
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("Changes are relative to origin spot ($/barrel).")

    header("REPORT TABLE 7. Correlation of each model's deviation from futures with the futures error (test)")
    err = t.actual - t.market
    rows = [{"Model": names[k], "corr": np.corrcoef(t[k] - t.market, err)[0, 1]}
            for k in ["original_lstm", "change_lstm", "network", "risk", "v3_full",
                      "llm_no_futures", "llm_with_futures"]]
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("Multi-horizon LSTM, correlation of absolute values:",
          round(np.corrcoef((t.network - t.market).abs(), err.abs())[0, 1], 2))

    header("REPORT TABLE 8. Prediction-interval calibration on 229 test origins")
    iv = pd.read_csv(RES/"llm_test_intervals.csv").query("split=='test' and volatility=='all'")
    isc = pd.read_csv(V4/"interval_scores.csv").query("period=='test' and regime=='all'").set_index("model")
    rows = [{"Interval": f"GPT ({'no futures' if r.condition == 'no_futures' else '+ futures'}), self-reported",
             "Nominal": "90%", "Coverage": f"{r.coverage90:.1%}", "Mean width": r.mean_width}
            for r in iv.itertuples()]
    rows += [{"Interval": "Fixed historical futures errors", "Nominal": "80%",
              "Coverage": f"{isc.at['base', 'coverage']:.1%}", "Mean width": isc.at["base", "width"]},
             {"Interval": "Volatility-scaled futures errors (frozen)", "Nominal": "80%",
              "Coverage": f"{isc.at['fixed', 'coverage']:.1%}", "Mean width": isc.at["fixed", "width"]}]
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("\nGPT 90% coverage by OVX regime (same split as Table 5):")
    for cond in ["no_futures", "with_futures"]:
        inside = (t.actual >= t["low90_" + cond]) & (t.actual <= t["high90_" + cond])
        print(f"  {cond:13s} high volatility {inside[t.stress].mean():.1%}   ordinary {inside[~t.stress].mean():.1%}")
    gap = pd.read_csv(RES/"llm_test_sensitivity.csv").query("split=='test'").iloc[0]
    print(f"\nGPT anchoring: mean |forecast - futures| {gap.mean_gap_to_futures_without:.2f} -> "
          f"{gap.mean_gap_to_futures_with:.2f}; moved toward futures {gap.share_moved_toward_futures:.1%}; "
          f"corr with futures-implied change {gap.corr_predicted_move_with_futures_move_WITHOUT:+.2f} -> "
          f"{gap.corr_predicted_move_with_futures_move_WITH:+.2f}")

    header("REPORT TABLE 9. Hybrid experiments, each on its own matched sample (MAE, $/barrel)")
    ls = pd.read_csv(OUT/"llm_scores.csv").set_index(["period", "model"]).MAE
    ev = pd.read_csv(V5/"event_scores.csv").set_index(["period", "model"]).MAE
    n12 = int(pd.read_csv(OUT/"llm_scores.csv").query("period=='post_release_test'").n.iloc[0])
    n46 = int(pd.read_csv(V5/"event_scores.csv").query("period=='test'").n.iloc[0])
    print(pd.DataFrame([
        {"Experiment": "50/50 GPT + extended ridge, original dates (20)",
         "Comparison": f"GPT {ls['original_20', 'original_llm']:.2f}; ridge {ls['original_20', 'full']:.2f}; "
                       f"futures {ls['original_20', 'market']:.2f}",
         "Hybrid MAE": f"{ls['original_20', 'original_hybrid']:.2f}"},
        {"Experiment": f"Local LLM + ridge, after LLM release ({n12})",
         "Comparison": f"Ridge {ls['post_release_test', 'full']:.2f}; futures {ls['post_release_test', 'market']:.2f}",
         "Hybrid MAE": f"{ls['post_release_test', 'hybrid']:.2f}"},
        {"Experiment": f"LLM-extracted headline signals in ridge ({n46})",
         "Comparison": f"Ridge + headline count {ev['test', 'quant_count']:.3f}",
         "Hybrid MAE": f"{ev['test', 'quant_extracted']:.3f}"},
    ]).to_string(index=False))
    print(f"Extracted-signal correction alone: {ev['test', 'extracted']:.2f} vs futures {ev['test', 'market']:.2f}"
          f" on the same {n46} origins.")
    sys.stdout.flush()


if __name__ == "__main__":
    # Core benchmark first (sections 1-10), then the tables of the final written report
    # (pandas/numpy only), then the research extensions (11-13).
    subprocess.run([sys.executable, str(ROOT / "benchmark_results.py")], check=True)
    report_tables()
    main()
