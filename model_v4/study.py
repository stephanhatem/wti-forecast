"""Train frozen direction, size and distribution forecasts. Run with -m model_v4.study."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, QuantileRegressor, Ridge

OUT = Path(__file__).parent
V3 = OUT.parent/"model_v3"
COLUMNS = ["returns20","vol","brent_basis","crack_change","oil_vol","dollar_move"]
LEVELS = (.1,.5,.9)


def load():
    data = pd.read_csv(V3/"origin_snapshot.csv",index_col="date",parse_dates=["date","target_date"])
    x = pd.read_csv(V3/"quote_inputs.csv",index_col="date",parse_dates=["date"])
    return data,x[COLUMNS]


def params(model):
    return [float(np.asarray(model.intercept_).item()),*model.coef_.reshape(-1).tolist()]


def empirical(residual,large):
    return dict(q=np.quantile(residual,LEVELS).tolist(),p=float(large.mean()),
                size=float(np.mean(np.abs(residual))))


def fit(data,x,cutoff):
    valid = data.usable & data.target_date.lt(cutoff-pd.Timedelta(days=14)) & data.yahoo_cl.notna() & x.notna().all(axis=1)
    a = x.loc[valid]
    residual = (data.wti_target-data.yahoo_cl)[valid].to_numpy()
    large = ((data.wti_target-data.wti_raw)[valid].abs()>=10).to_numpy()
    center,scale = a.median(),(a.quantile(.75)-a.quantile(.25)).clip(lower=1e-4)
    z = ((a-center)/scale).clip(-5,5)
    stress = a.oil_vol>=a.oil_vol.quantile(.75)
    state = dict(cols=COLUMNS,center=center.tolist(),scale=scale.tolist(),
                 threshold=float(a.oil_vol.quantile(.75)),last_label=str(data.target_date[valid].max().date()),
                 n=len(z),base=empirical(residual,large),regimes={})
    for flag,label in [(False,"normal"),(True,"stress")]:
        idx = stress.eq(flag).to_numpy()
        state["regimes"][label] = empirical(residual[idx],large[idx])
    for key,outcome in [("up",residual>0),("large",large)]:
        model = LogisticRegression(C=10/len(z),max_iter=300).fit(z,outcome)
        state[key] = params(model)
    for flag,label in [(True,"positive"),(False,"negative")]:
        idx = (residual>0)==flag
        sizes = abs(residual[idx])
        # Conditional means keep economically meaningful dollars; limit training influence of isolated spikes.
        state[label] = params(Ridge(alpha=idx.sum()*.5).fit(z[idx],np.minimum(sizes,np.quantile(sizes,.99))))
        state[label+"_mean"] = float(np.minimum(sizes,np.quantile(sizes,.99)).mean())
    state["quantiles"] = [params(QuantileRegressor(quantile=q,alpha=.035,solver="highs").fit(z,residual)) for q in LEVELS]
    return state


def predict(state,x,market):
    z = ((x[state["cols"]].to_numpy()-state["center"])/state["scale"]).clip(-5,5)
    def linear(weights):
        return weights[0]+z@weights[1:]
    def probability(key):
        return 1/(1+np.exp(-linear(state[key])))
    f = pd.DataFrame(index=x.index)
    f["market"] = market
    f["stress"] = x.oil_vol.ge(state["threshold"])
    f["p_up"], f["p_large"] = probability("up"), probability("large")
    pos,neg = np.maximum(0,linear(state["positive"])),np.maximum(0,linear(state["negative"]))
    f["up_size"],f["down_size"] = pos,neg
    f["size"] = f.p_up*pos+(1-f.p_up)*neg
    f["two_part"] = market+f.p_up*pos-(1-f.p_up)*neg
    f["sign_only"] = market+f.p_up*state["positive_mean"]-(1-f.p_up)*state["negative_mean"]
    for tag in ["base","regime"]:
        for i,q in enumerate(["lo","mid","hi"]):
            value = state["base"]["q"][i] if tag=="base" else np.where(f.stress,
                 state["regimes"]["stress"]["q"][i],state["regimes"]["normal"]["q"][i])
            f[tag+"_"+q] = market+value
        for key in ["size","p"]:
            f[tag+"_"+key] = (state["base"][key] if tag=="base" else np.where(f.stress,
                 state["regimes"]["stress"][key],state["regimes"]["normal"][key]))
    qpred = np.sort(np.column_stack([linear(w) for w in state["quantiles"]]),axis=1)
    for i,key in enumerate(["lo","mid","hi"]):
        f["qr_"+key] = market+qpred[:,i]
    return f


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--date",help="forecast one stored input row from saved weights")
    args = parser.parse_args()
    data,x = load()
    path = OUT/"weights.json"
    states = json.loads(path.read_text()) if args.replay or args.date else {}
    if args.date:
        day = pd.Timestamp(args.date)
        year = str(day.year) if day.year<2024 else "frozen"
        if year not in states or day not in x.index or x.loc[day].isna().any():
            raise SystemExit("No supported forecast for this date")
        row = predict(states[year],x.loc[[day]],data.yahoo_cl.loc[[day]])
        print(row.T.round(3))
        return
    parts = []
    for period in [*range(2015,2024),"frozen"]:
        key = str(period)
        span = data.index.year==period if isinstance(period,int) else data.split.isin(["val","test","live"])
        dates = data.index[span & data.usable & x.notna().all(axis=1) & data.yahoo_cl.notna()]
        cutoff = pd.Timestamp(year=period if isinstance(period,int) else 2024,month=1,day=1)
        if not args.replay:
            states[key] = fit(data,x,cutoff)
        f = predict(states[key],x.loc[dates],data.yahoo_cl.loc[dates])
        f["actual"],f["spot"],f["target_date"] = data.wti_target,data.wti_raw,data.target_date
        f["period"] = key if isinstance(period,int) else data.split.loc[dates]
        parts.append(f)
    full = pd.concat(parts)
    dev = full.loc[:"2019"].loc[lambda p:p.target_date < "2019-12-18"]
    gain = (dev.market-dev.actual).abs()-(dev.two_part-dev.actual).abs()
    by_year = gain.groupby([dev.index.year,dev.stress]).mean().unstack()
    gate = {str(bool(k)):bool(v>0) for k,v in by_year.mean().items()}
    if args.replay:
        assert gate==states["gate"]
    states["gate"] = gate
    full["gated"] = np.where(full.stress.map(lambda b:gate[str(b)]),full.two_part,full.market)
    if args.replay:
        saved = pd.read_csv(OUT/"forecasts.csv",index_col="date",parse_dates=["date","target_date"])
        pd.testing.assert_frame_equal(full,saved,check_freq=False,check_dtype=False)
        print("Replayed",len(full),"rows")
    else:
        path.write_text(json.dumps(states,indent=1))
        full.to_csv(OUT/"forecasts.csv")
        by_year.to_csv(OUT/"gate_development.csv")
        print("Gate decisions",gate)


if __name__=="__main__":
    main()
