"""Calibrate the dollar risk scale using completed outcomes and the lagged oil-volatility index."""
import json
import numpy as np
import pandas as pd
from .study import OUT,load


def main():
    d,x = load()
    f = pd.read_csv(OUT/"forecasts.csv",index_col="date",parse_dates=["date"])
    scale = (d.yahoo_cl.abs()*x.oil_vol/100*np.sqrt(20/252)).clip(lower=1)
    hist = pd.DataFrame({"target_date":d.target_date,"unit_error":(d.wti_target-d.yahoo_cl)/scale,
                         "unit_move":(d.wti_target-d.wti_raw).abs()/scale}).loc[d.usable].dropna()
    states,parts = {},[]
    for key,batch in f.groupby(f.index.to_period("M")):
        cutoff = batch.index.min()-pd.Timedelta(days=14)
        past = hist.loc[hist.target_date<cutoff].tail(504)
        s = dict(last_label=str(past.target_date.max().date()),n=len(past),
                 quantiles=past.unit_error.quantile([.1,.5,.9]).tolist(),
                 move=np.sort(past.unit_move).tolist())
        states[str(key)] = s
        parts.append(infer(s,batch.market,scale.loc[batch.index]))
    file = OUT/"scaled_states.json"
    file.write_text(json.dumps(states,separators=(",",":")))
    restored = json.loads(file.read_text())
    p = pd.concat(parts)
    for month,b in f.groupby(f.index.to_period("M")):
        np.testing.assert_allclose(infer(restored[str(month)],b.market,scale.loc[b.index]),p.loc[b.index])
    p.to_csv(OUT/"scaled.csv")


def infer(state,market,scale):
    p = pd.DataFrame(index=market.index)
    for key,value in zip(["scaled_lo","scaled_mid","scaled_hi"],state["quantiles"]):
        p[key] = market+scale*value
    p["scaled_p"] = 1-np.searchsorted(state["move"],10/scale,side="left")/state["n"]
    return p


if __name__=="__main__":
    main()
