"""Calculate comparative test loss and conditional physical ablations."""
import pandas as pd
import numpy as np
from .download_eia import OUT


def main():
    p=pd.read_csv(OUT/"revised_forecasts.csv",index_col="date",parse_dates=["date"])
    rows=[]
    for fold,g in p.groupby("fold"):
        for variant in ["financial","stocks","flows","physical"]:
            err=(g[variant]-g.wti_target).abs()-(g.financial-g.wti_target).abs()
            rows.append((fold,variant,len(g),err.mean()))
    pd.DataFrame(rows,columns=["period","variant","n","MAE_change_vs_financial"]).to_csv(OUT/"physical_ablation.csv",index=False)
    y=(p.wti_target-p.yahoo_cl)
    q=np.quantile(abs(y[p.fold.isin(["2017","2018","2019","2020"])]),.9)
    stats=[]
    for fold,g in p.groupby("fold"):
        actual=g.wti_target-g.yahoo_cl
        tail=actual.abs()>=q
        for label,m in [("all",actual.notna()),("large",tail),("other",~tail)]:
            stats.append((fold,label,int(m.sum()),actual[m].mean(),(actual[m]>0).mean(),
                          actual[m].abs().mean(),q))
    pd.DataFrame(stats,columns=["period","regime","n","mean_futures_error","up_rate","magnitude","tail_threshold"]).to_csv(OUT/"regime_summary.csv",index=False)


if __name__=="__main__":
    main()
