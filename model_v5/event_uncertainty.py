"""Paired uncertainty on sparse weekly language-model evaluations."""
import numpy as np
import pandas as pd
from .download_eia import OUT


def main():
    f=pd.read_csv(OUT/"event_forecasts.csv",parse_dates=["date"]).sort_values("date")
    rng=np.random.default_rng(57)
    rows=[]
    for period,g in f.groupby("period"):
        for name,ref in [("extracted","market"),("extracted","count"),
                         ("quant_extracted","v3_quant"),("quant_extracted","quant_count")]:
            loss=(g[ref]-g.actual).abs()-(g[name]-g.actual).abs()
            for block in (4,8):
                lo=hi=np.nan
                if len(g)>=4*block:
                    starts=rng.integers(len(g),size=(5000,int(np.ceil(len(g)/block))))
                    idx=((starts[:,:,None]+np.arange(block))%len(g)).reshape(5000,-1)[:,:len(g)]
                    lo,hi=np.quantile(loss.to_numpy()[idx].mean(1),[.025,.975])
                rows.append((period,name,ref,len(g),loss.mean(),block,lo,hi))
    pd.DataFrame(rows,columns=["period","model","reference","n","MAE_gain","block","low95","high95"]).to_csv(
        OUT/"event_uncertainty.csv",index=False)


if __name__=="__main__":
    main()
