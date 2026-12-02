"""Train final-protocol physical-market candidates and retain every fit."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler
from model_v3.train import OUT as V3
from .download_eia import OUT

BASE=["returns20","vol","brent_basis","crack_change","oil_vol","dollar_move"]
STOCK=["crude_stock_change4","gasoline_stock_change4","distillate_stock_change4",
       "crude_stock_season","gasoline_stock_season","distillate_stock_season"]
FLOWS=["production_change4","imports_change4","exports_change4","refinery_change4",
       "net_supply","stock_flow_discrepancy","refinery_minus_output"]
SPECS={"futures":[],"financial":BASE,"stocks":BASE+STOCK,"flows":BASE+FLOWS,"physical":BASE+STOCK+FLOWS}


def fit(d,x,cols,cutoff):
    keep=d.usable & d.target_date.lt(cutoff-pd.Timedelta(days=14)) & d.yahoo_cl.notna()
    if cols:
        keep &= x[cols].notna().all(axis=1)
    state={"features":cols,"cutoff":str(cutoff.date()),"last_label":str(d.target_date[keep].max().date()),"n":int(keep.sum())}
    if cols:
        scale=RobustScaler().fit(x.loc[keep,cols])
        z=scale.transform(x.loc[keep,cols]).clip(-4,4)
        y=(d.wti_target-d.yahoo_cl)[keep]
        model=Ridge(alpha=len(y)*.5).fit(z,y.clip(*y.quantile([.01,.99])))
        state.update(center=scale.center_.tolist(),scale=scale.scale_.tolist(),
                     coef=model.coef_.tolist(),intercept=float(model.intercept_))
    return state


def predict(state,market,x):
    if not state["features"]:
        return market.copy()
    z=((x[state["features"]].to_numpy()-state["center"])/state["scale"]).clip(-4,4)
    return market+z@state["coef"]+state["intercept"]


def run(revised=False):
    d=pd.read_csv(V3/"origin_snapshot.csv",index_col="date",parse_dates=["date","target_date"])
    x=pd.read_csv(V3/"quote_inputs.csv",index_col="date",parse_dates=["date"])[BASE]
    physical=pd.read_csv(OUT/("revised_inputs.csv" if revised else "physical_inputs.csv"),index_col="date",parse_dates=["date","release"])
    x=x.join(physical[STOCK+FLOWS])
    saved,frames={},[]
    for fold in [*range(2017,2024),"frozen"]:
        mask=(d.index.year==fold) if isinstance(fold,int) else d.split.isin(["val","test","live"])
        dates=d.index[mask & d.usable & d.yahoo_cl.notna() & x[list(dict.fromkeys(BASE+STOCK+FLOWS))].notna().all(axis=1)]
        cutoff=pd.Timestamp(fold if isinstance(fold,int) else 2024,1,1)
        saved[str(fold)]={}
        frame=d.loc[dates,["wti_raw","wti_target","yahoo_cl","split","target_date"]].copy()
        frame["fold"]=str(fold) if isinstance(fold,int) else frame.split
        for name,cols in SPECS.items():
            state=fit(d,x,cols,cutoff)
            saved[str(fold)][name]=state
            frame[name]=predict(state,frame.yahoo_cl,x.loc[dates])
        frames.append(frame)
    f=pd.concat(frames)
    dev=f[f.fold.isin(["2017","2018","2019","2020"])]
    scores=dev[list(SPECS)].sub(dev.wti_target,axis=0).abs().groupby(dev.fold).mean()
    mean=scores.mean()
    candidates=[n for n in SPECS if n!="futures" and ((scores.futures-scores[n])>0).sum()>=3 and mean.futures-mean[n]>=.1]
    chosen=min(candidates,key=lambda n:mean[n]) if candidates else "futures"
    saved["selection"]={"winner":chosen,"development_mean_mae":mean.to_dict(),"eligible":candidates}
    path=OUT/("revised_trained.json" if revised else "trained.json")
    path.write_text(json.dumps(saved,indent=1))
    loaded=json.loads(path.read_text())
    for fold,g in f.groupby("fold"):
        key=fold if fold.isdigit() else "frozen"
        for name in SPECS:
            np.testing.assert_allclose(predict(loaded[key][name],g.yahoo_cl,x.loc[g.index]),g[name])
    f["selected"]=f[chosen]
    f.to_csv(OUT/("revised_forecasts.csv" if revised else "physical_forecasts.csv"))
    scores.to_csv(OUT/("revised_development.csv" if revised else "development.csv"))
    print("Chosen",chosen,"mean annual errors",mean.round(3).to_dict())
    print("origins",f.groupby("fold").size().to_dict())


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--revised",action="store_true")
    run(parser.parse_args().revised)
