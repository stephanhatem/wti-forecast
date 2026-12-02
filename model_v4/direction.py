"""Distinguish predicting the sign of the futures error from forecasting spot direction."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .study import OUT,load


def main():
    f=pd.read_csv(OUT/"forecasts.csv",index_col="date",parse_dates=["date"])
    d,x=load()
    rows=[]
    for label,g in f.groupby("period",sort=False):
        year=int(label) if label.isdigit() else 2024
        cutoff=pd.Timestamp(year,1,1)-pd.Timedelta(days=14)
        past=d.loc[d.usable & d.target_date.lt(cutoff) & d.yahoo_cl.notna() & x.notna().all(axis=1)]
        reference=(past.wti_target>past.yahoo_cl).mean()
        for regime,sub in [("all",g),("normal",g[~g.stress]),("stress",g[g.stress])]:
            if not len(sub):
                continue
            move=sub.actual-sub.market
            up=move>0
            positive=move[up]
            negative=-move[~up]
            rows.append([label,regime,len(sub),reference,sub.p_up.mean(),up.mean(),
                         ((reference-up)**2).mean(),((sub.p_up-up)**2).mean(),
                         roc_auc_score(up,sub.p_up) if up.nunique()==2 else np.nan,
                         positive.mean(),sub.loc[up,"up_size"].mean(),
                         negative.mean(),sub.loc[~up,"down_size"].mean()])
    pd.DataFrame(rows,columns="period regime n historical_up predicted_up observed_up historical_brier model_brier auc actual_positive_size predicted_positive_size actual_negative_size predicted_negative_size".split()).to_csv(OUT/"direction_diagnostic.csv",index=False)


if __name__=="__main__":
    main()
