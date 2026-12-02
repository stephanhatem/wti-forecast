"""Build final research charts and tables from archived, frozen predictions."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model_v4.study import OUT as V4
from .download_eia import OUT


def main():
    f=pd.read_csv(OUT/"revised_forecasts.csv",index_col="date",parse_dates=["date"])
    p=[]
    for split,g in f.groupby("fold"):
        for name in ["futures","financial","stocks","flows","physical","selected"]:
            e=g[name]-g.wti_target
            delta=g[name]-g.wti_raw
            calls=delta.abs()>.005
            p.append(dict(period=split,model=name,n=len(g),MAE=e.abs().mean(),RMSE=np.sqrt((e**2).mean()),
                          bias=e.mean(),direction=(np.sign(delta[calls])==np.sign((g.wti_target-g.wti_raw)[calls])).mean()))
    scores=pd.DataFrame(p)
    scores.to_csv(OUT/"physical_scores.csv",index=False)
    # Tail distribution is measured only from training labels that were eligible for the frozen fit.
    x=pd.read_csv(OUT.parent/"model_v3/origin_snapshot.csv",parse_dates=["date","target_date"])
    training=x[x.usable & (x.target_date<"2023-12-18")].copy()
    y=training.wti_target-training.yahoo_cl
    summary={"n":len(y),"mean":y.mean(),"median":y.median(),"p01":y.quantile(.01),
             "p99":y.quantile(.99),"p_positive":(y>0).mean(),
             "upper_gt_20":int((y>20).sum()),"lower_lt_minus20":int((y< -20).sum())}
    pd.Series(summary,name="training_residual").to_csv(OUT/"tail_training.csv")
    evals=pd.read_csv(OUT/"event_forecasts.csv",index_col="date")
    results=[]
    for split,g in evals.groupby("period"):
        for n in ["market","v3_quant","count","extracted","quant_count","quant_extracted","direct_news_llm"]:
            same=g.dropna(subset=["actual",n])
            error=same[n]-same.actual
            results.append((split,n,len(same),error.abs().mean(),np.sqrt((error**2).mean()),error.mean()))
    pd.DataFrame(results,columns=["period","model","n","MAE","RMSE","bias"]).to_csv(OUT/"event_scores.csv",index=False)
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    sub=scores[(scores.period.isin(["val","test","live"])) & scores.model.isin(["futures","financial","stocks","flows","physical"])]
    sub.pivot(index="period",columns="model",values="MAE").reindex(["val","test","live"]).plot.bar(ax=ax[0,0],rot=0)
    ax[0,0].set(title="Physical model MAE",ylabel="$/barrel",xlabel="")
    sub.pivot(index="period",columns="model",values="bias").reindex(["val","test","live"]).plot.bar(ax=ax[0,1],rot=0)
    ax[0,1].axhline(0,color="black",lw=.6)
    ax[0,1].set(title="Signed forecast error",ylabel="$/barrel",xlabel="")
    sub.pivot(index="period",columns="model",values="direction").reindex(["val","test","live"]).plot.bar(ax=ax[1,0],rot=0)
    ax[1,0].set(title="Direction accuracy",ylabel="Fraction correct",xlabel="",ylim=(0,1))
    gains=sub.pivot(index="period",columns="model",values="MAE")
    gains=gains.sub(gains.futures,axis=0).drop(columns="futures")
    gains.reindex(["val","test","live"]).plot.bar(ax=ax[1,1],rot=0)
    ax[1,1].axhline(0,color="black",lw=.6)
    ax[1,1].set(title="MAE change from futures",ylabel="$/barrel; lower is better",xlabel="")
    for a in ax.flat:
        a.legend(fontsize=6)
    fig.savefig(OUT/"physical_comparison.png",dpi=150)
    plt.close(fig)
    print(scores[scores.period.isin(["val","test","live"])].pivot(index="model",columns="period",values="MAE").round(3))


if __name__=="__main__":
    main()
