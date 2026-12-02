"""Attribution of interval changes and uncertainty of paired score differences."""
import json
import numpy as np
import pandas as pd

from .study import OUT,load


def main():
    d,x=load()
    f=pd.read_csv(OUT/"forecasts.csv",index_col="date",parse_dates=["date"])
    scale=(d.yahoo_cl.abs()*x.oil_vol/100*np.sqrt(20/252)).clip(lower=1)
    hist=pd.DataFrame({"target":d.target_date,"residual":d.wti_target-d.yahoo_cl,"scale":scale}).loc[d.usable].dropna()
    hold=f[f.period.isin(["val","test","live"])]
    fixed=hist[hist.target<pd.Timestamp("2024-01-01")-pd.Timedelta(days=14)]
    unit=fixed.residual/fixed.scale
    state={"last_label":str(fixed.target.max().date()),"n":len(fixed),
           "quantiles":unit.quantile([.1,.5,.9]).tolist()}
    state_path=OUT/"fixed_scale.json"
    state_path.write_text(json.dumps(state,indent=1))
    weights=json.loads(state_path.read_text())
    fixed_predictions=pd.DataFrame({key:hold.market+scale.loc[hold.index]*value
                         for key,value in zip(["lo","mid","hi"],weights["quantiles"])})
    fixed_predictions.to_csv(OUT/"fixed_scale_forecasts.csv")
    pairs=[]
    for month,g in hold.groupby(hold.index.to_period("M")):
        for window in ("fixed","rolling"):
            cutoff=pd.Timestamp("2024-01-01") if window=="fixed" else g.index.min()
            past=hist[hist.target<cutoff-pd.Timedelta(days=14)]
            if window=="rolling":
                past=past.tail(504)
            for units in ("dollars","scaled"):
                samples=past.residual if units=="dollars" else past.residual/past.scale
                lo,hi=samples.quantile([.1,.9])
                mult=1 if units=="dollars" else scale.loc[g.index]
                bottom,top=g.market+lo*mult,g.market+hi*mult
                if window=="fixed" and units=="scaled":
                    np.testing.assert_allclose(fixed_predictions.lo.loc[g.index],bottom)
                    np.testing.assert_allclose(fixed_predictions.hi.loc[g.index],top)
                score=(top-bottom)+10*((bottom-g.actual).clip(lower=0)+(g.actual-top).clip(lower=0))
                pairs.append(pd.DataFrame({"period":g.period,"window":window,"units":units,"width":top-bottom,
                                          "covered":g.actual.between(bottom,top),"score":score}))
    pd.concat(pairs).groupby(["period","window","units"])[["width","covered","score"]].mean().to_csv(OUT/"interval_ablation.csv")
    scored=hold.join(pd.read_csv(OUT/"scaled.csv",index_col="date",parse_dates=["date"]))
    rng=np.random.default_rng(345)
    ci=[]
    for period,g in scored.groupby("period"):
        actual_large=(g.actual-g.spot).abs().ge(10).astype(float)
        gains={"gate_MAE":(g.market-g.actual).abs()-(g.gated-g.actual).abs(),
               "large_Brier":(g.base_p-actual_large)**2-(g.scaled_p-actual_large)**2}
        for k,s in gains.items():
            for block in (20,40):
                if len(g)<4*block:
                    continue
                starts=rng.integers(len(s),size=(3000,int(np.ceil(len(s)/block))))
                indices=((starts[:,:,None]+np.arange(block))%len(s)).reshape(3000,-1)[:,:len(s)]
                ci.append([period,k,block,s.mean(),*np.quantile(s.to_numpy()[indices].mean(1),[.025,.975])])
    pd.DataFrame(ci,columns=["period","metric","block","gain","lo95","hi95"]).to_csv(OUT/"uncertainty.csv",index=False)


if __name__=="__main__":
    main()

