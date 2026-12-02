"""Generate matched-date scores, forecast audits and presentation figures offline."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .study import OUT,V3,load


def read(path):
    return pd.read_csv(path,index_col="date",parse_dates=["date"])


def tables():
    f = read(OUT/"forecasts.csv").join(read(OUT/"scaled.csv")).join(read(OUT/"mixture.csv"))
    f = f.join(read(OUT/"fixed_scale_forecasts.csv").add_prefix("fixed_"))
    prior = read(V3/"forecasts.csv")
    f["v3_full"] = prior.full
    f["v3_quotes"] = read(V3/"quote_forecasts.csv").quotes_only
    v2 = read(V3.parent/"model_v2/selected_forecasts.csv")
    f["v2_lo"],f["v2_hi"] = v2.low80,v2.high80
    f["v2_mid"] = v2.forecast
    f["original_lstm"] = read(V3.parent/"model_v2/prior_extended.csv").original_lstm
    f["v2_lstm"] = read(V3.parent/"model_v2/network_forecasts.csv").forecast_20d
    points, intervals, events, size = [],[],[],[]
    for label,group in f.groupby("period",sort=False):
        for regime,g in [("all",group),("normal",group[~group.stress]),("stress",group[group.stress])]:
            if g.empty:
                continue
            names = ["spot","market","sign_only","two_part","gated","qr_mid","mix_mid","v3_full","v3_quotes"]
            if label in ("val","test","live"):
                names.extend(["original_lstm","v2_lstm"])
            matched = g.dropna(subset=names)
            for name in names:
                a = matched
                err = a[name]-a.actual
                call = (a[name]-a.spot).abs()>.005
                correct = np.sign(a.loc[call,name]-a.spot[call])==np.sign(a.actual[call]-a.spot[call])
                points.append([label,regime,name,len(a),err.abs().mean(),np.sqrt((err**2).mean()),err.mean(),int(call.sum()),correct.mean()])
            for tag in ["base","regime","qr","scaled","mix"]+(["fixed","v2"] if label in ("val","test","live") else []):
                lo,mid,hi = [g[tag+"_"+key] for key in ("lo","mid","hi")]
                assert lo.notna().all() and (lo<=mid).all() and (mid<=hi).all()
                w = hi-lo
                score = w+10*((lo-g.actual).clip(lower=0)+(g.actual-hi).clip(lower=0))
                losses = [np.maximum(q*(g.actual-p),(q-1)*(g.actual-p)).mean() for q,p in zip([.1,.5,.9],[lo,mid,hi])]
                intervals.append([label,regime,tag,len(g),g.actual.between(lo,hi).mean(),w.mean(),score.mean(),*losses])
            event = ((g.actual-g.spot).abs()>=10).astype(float)
            for key in ["base_p","regime_p","p_large","scaled_p"]:
                p = g[key]
                events.append([label,regime,key,len(g),event.mean(),p.mean(),((p-event)**2).mean()])
            for key in ["base_size","regime_size","size"]:
                real = (g.actual-g.market).abs()
                size.append([label,regime,key,len(g),real.mean(),g[key].mean(),(real-g[key]).abs().mean()])
    def save(rows,cols,name):
        t = pd.DataFrame(rows,columns=cols.split())
        t.to_csv(OUT/(name+".csv"),index=False)
        return t
    ps = save(points,"period regime model n MAE RMSE bias calls direction","point_scores")
    iv = save(intervals,"period regime model n coverage width interval_score pin10 pin50 pin90","interval_scores")
    ev = save(events,"period regime model n observed predicted brier","tail_scores")
    save(size,"period regime model n observed_size predicted_size magnitude_MAE","size_scores")
    return f,ps,iv,ev


def episodes(f):
    d,_ = load()
    rows = []
    for period,g in f.groupby("period",sort=False):
        if period not in ["val","test","live"]:
            continue
        # Rank episodes once using benchmark error; exclude overlapping outcome windows.
        used = []
        for date in (g.actual-g.market).abs().sort_values(ascending=False).index:
            r = g.loc[date]
            end = pd.Timestamp(r.target_date)
            if any(date<b and end>a for a,b in used):
                continue
            used.append((date,end))
            path = d.wti_raw.loc[date:end].dropna()
            jump = path.diff().abs().idxmax()
            rows.append([period,date,end,r.market,r.spot,r.actual,r.actual-r.market,r.two_part-r.market,
                         r.p_up,r.up_size,r.down_size,r.p_large,r.scaled_p,r.scaled_lo,r.scaled_hi,
                         jump,path.diff().loc[jump],r.stress])
            if len(used)==3:
                break
    pd.DataFrame(rows,columns="period origin target futures spot actual futures_miss expected_correction p_above up_size down_size logistic_large scaled_large lo80 hi80 largest_observed_step_end observed_step stress".split()).to_csv(OUT/"episodes.csv",index=False)


def charts(f,ps,iv,ev):
    periods = ["val","test","live"]
    fig,axs=plt.subplots(1,3,figsize=(14,4.4),layout="constrained")
    for ax,metric,table,title in [(axs[0],"coverage",iv,"80% interval coverage"),(axs[1],"interval_score",iv,"Interval score (lower is better)"),(axs[2],"brier",ev,"Large-move Brier (lower is better)")]:
        t=table[(table.regime=="all") & table.period.isin(periods)].pivot(index="period",columns="model",values=metric)
        if metric=="brier":
            labels={"base_p":"Historical rate","regime_p":"Regime rate","p_large":"Logistic","scaled_p":"Rolling implied"}
        else:
            labels={"base":"Fixed dollars","qr":"Quantile fit","fixed":"Fixed implied","scaled":"Rolling implied","v2":"v2 interval"}
        t=t.reindex(periods)[list(labels)].rename(columns=labels)
        t.plot.bar(ax=ax,rot=0,width=.85,fontsize=9)
        ax.set(xlabel="",title=title)
        if metric=="coverage":
            ax.axhline(.8,color="black",ls=":",lw=1)
            ax.set_ylim(0,1.03)
        ax.legend(fontsize=7,loc="best")
    fig.savefig(OUT/"risk_scores.png",dpi=160)
    plt.close(fig)
    g=f[f.period=="test"].copy()
    fig,ax=plt.subplots(figsize=(10,4.4),layout="constrained")
    t=pd.to_datetime(g.target_date)
    ax.fill_between(t,g.scaled_lo,g.scaled_hi,color="#bbd9db",label="Implied-move 80% interval")
    ax.plot(t,g.market,color="#456",label="Futures at forecast origin",lw=1.1)
    ax.plot(t,g.actual,color="#9e4433",label="Observed WTI",lw=1.4)
    ax.set(title="Test forecasts aligned to target date",ylabel="$/barrel")
    ax.legend(ncol=3,fontsize=8)
    fig.savefig(OUT/"test_intervals.png",dpi=160)
    plt.close(fig)


def language(f):
    p=read(OUT/"language.csv").join(f[["market","two_part","actual","spot"]],how="inner")
    p["hybrid"]=(p.two_part+p.news_llm)/2
    p["half_market"]=(p.two_part+p.market)/2
    p["v3_ridge"]=read(V3/"forecasts.csv").full
    p["original_lstm"]=read(V3.parent/"model_v2/prior_extended.csv").original_lstm
    rows=[]
    for period,g in p.groupby("split"):
        for name in ["spot","market","original_lstm","v3_ridge","two_part","market_llm","news_llm","half_market","hybrid"]:
            e=g[name]-g.actual
            rows.append([period,name,len(g),e.abs().mean(),np.sqrt((e*e).mean()),e.mean(),(g[name]-g.market).abs().mean()])
    scores=pd.DataFrame(rows,columns="period model n MAE RMSE bias mean_absolute_adjustment".split())
    scores.to_csv(OUT/"language_scores.csv",index=False)
    # Weekly origins overlap by roughly four weeks. Resample contiguous weekly blocks.
    rng=np.random.default_rng(345)
    gains=[]
    for period,g in p.groupby("split"):
        for name,ref in [("news_llm","market_llm"),("hybrid","half_market")]:
            diff=((g[ref]-g.actual).abs()-(g[name]-g.actual).abs()).to_numpy()
            for block in (4,8):
                lo,hi=np.nan,np.nan
                if len(g)>=4*block:
                    starts=rng.integers(len(g),size=(3000,int(np.ceil(len(g)/block))))
                    idx=((starts[:,:,None]+np.arange(block))%len(g)).reshape(3000,-1)[:,:len(g)]
                    lo,hi=np.quantile(diff[idx].mean(1),[.025,.975])
                gains.append([period,name,ref,len(g),block,diff.mean(),lo,hi])
    pd.DataFrame(gains,columns=["period","model","reference","n","block","gain","lo95","hi95"]).to_csv(OUT/"news_uncertainty.csv",index=False)
    p.to_csv(OUT/"language_comparison.csv")


if __name__=="__main__":
    f,p,i,e=tables()
    episodes(f)
    charts(f,p,i,e)
    language(f)





