"""Point-in-time designs and transparent fitted parameter bundles."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import RobustScaler

from model_v2.refine import dataset
from .sources import RAW

OUT = Path(__file__).parent
GROUPS = {"curve":["basis","spread","brent_basis"], "refining":["crack","crack_change"],
          "risk":["vol","implied_vol","trend"], "macro":["dollar_move","rates","copper","fear"]}
FULL = sum(GROUPS.values(), [])
SPECS = {"market":([], "market", 0), "core":(FULL[:-4],"ridge",1),
         "full":(FULL,"ridge",1), "half":(FULL,"ridge",.5),
         "tails":(FULL,"tails",1), "direction":(FULL,"direction",1)}
for group, subset in GROUPS.items():
    SPECS["omit_"+group] = ([c for c in FULL if c not in subset],"ridge",1)
SPECS["inventory_diagnostic"] = (FULL+["draw","runs","inventory_anomaly"],"ridge",1)
CANDIDATES = ["market","core","full","half","tails","direction"]


def prepare():
    d,x = dataset()
    m = pd.read_csv(RAW/"v3_macro.csv",index_col="date",parse_dates=["date"]).reindex(d.index).ffill(limit=2)
    x["rates"] = m.ten_year.diff(20)
    x["copper"] = m.copper.pct_change(20,fill_method=None)
    x["fear"] = m.vix - m.vix.rolling(60,min_periods=40).median()
    x = x.shift(1)
    return d, x


def fit(d,x,cutoff,spec):
    cols, objective, strength = spec
    keep = d.usable & d.target_date.lt(cutoff) & d.yahoo_cl.notna()
    if cols:
        keep &= x[cols].notna().all(axis=1)
    pack = dict(columns=cols,objective=objective,strength=strength,cutoff=str(cutoff.date()),
                last_label=str(d.loc[keep,"target_date"].max().date()),n=int(keep.sum()))
    if not cols:
        return pack
    scaler = RobustScaler().fit(x.loc[keep,cols])
    z = scaler.transform(x.loc[keep,cols]).clip(-4,4)
    y = (d.wti_target-d.yahoo_cl)[keep].to_numpy()
    if objective == "direction":
        model = LogisticRegression(C=10/len(y),max_iter=300).fit(z,y>0)
        pack.update(up=float(np.median(y[y>0])),down=float(np.median(y[y<=0])))
    else:
        weights = np.where(np.abs(y)>np.quantile(abs(y),.85),2.,1.) if objective=="tails" else None
        model = Ridge(alpha=len(y)*.5).fit(z,np.clip(y,*np.quantile(y,[.01,.99])),sample_weight=weights)
    pack.update(center=scaler.center_.tolist(),scale=scaler.scale_.tolist(),
                coef=model.coef_.reshape(-1).tolist(),intercept=float(np.asarray(model.intercept_).item()))
    return pack


def infer(pack,market,x):
    cols = pack["columns"]
    if not cols:
        return market.copy()
    z = ((x[cols].to_numpy()-pack["center"])/pack["scale"]).clip(-4,4)
    move = z @ pack["coef"] + pack["intercept"]
    if pack["objective"]=="direction":
        prob = 1/(1+np.exp(-move))
        move = prob*pack["up"] + (1-prob)*pack["down"]
    return market + pack["strength"]*move


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-inputs",action="store_true")
    args = parser.parse_args()
    path = OUT/"origin_snapshot.csv"
    fields = ["wti_raw","yahoo_cl","wti_target","target_date","split","usable"]
    if args.refresh_inputs or not path.exists():
        d,x = prepare()
        x.join(d[fields]).to_csv(path)
    data = pd.read_csv(path,index_col="date",parse_dates=["date","target_date"])
    d,x = data[fields],data.drop(columns=fields)
    forecasts,weights = [],{}
    for period in [*range(2015,2024),"frozen"]:
        mask = d.index.year==period if isinstance(period,int) else d.split.isin(["val","test","live"])
        dates = d.index[mask & d.usable]
        cutoff = dates.min() if isinstance(period,int) else pd.Timestamp("2024-01-01")
        frame = d.loc[dates,["wti_raw","wti_target","target_date","split"]].copy()
        weights[str(period)] = {}
        for name,spec in SPECS.items():
            pack = fit(d,x,cutoff,spec)
            weights[str(period)][name] = pack
            frame[name] = infer(pack,d.yahoo_cl.loc[dates],x.loc[dates])
        forecasts.append(frame)
    f = pd.concat(forecasts)
    dev = f.loc[:"2019"].loc[lambda a:a.target_date < "2020-01-01"].dropna(subset=CANDIDATES)
    mae = dev[CANDIDATES].sub(dev.wti_target,axis=0).abs().groupby(dev.index.year).mean()
    winner = mae.mean().idxmin()
    weights["winner"] = winner
    bundle = OUT/"weights.json"
    bundle.write_text(json.dumps(weights,indent=2))
    loaded = json.loads(bundle.read_text())
    for name in SPECS:
        dates = forecasts[-1].index
        np.testing.assert_allclose(infer(loaded["frozen"][name],d.yahoo_cl.loc[dates],x.loc[dates]),
                                   f.loc[dates,name],equal_nan=True)
    f["selected"] = f[winner]
    f.to_csv(OUT/"forecasts.csv")
    mae.to_csv(OUT/"selection.csv")
    print("Selected",winner,mae.mean().round(3).to_dict())
    print(f.loc["2020":"2023",CANDIDATES].sub(f.wti_target,axis=0).abs().dropna().mean().round(3))


if __name__ == "__main__":
    main()

