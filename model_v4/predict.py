"""Load a v4 saved fit for an archived origin, including optional monthly calibration."""
import argparse
import json
import numpy as np
import pandas as pd
from . import mixture,scaled
from .study import OUT,V3,load,predict


def forecast(day):
    data,x=load()
    day=pd.Timestamp(day)
    if day not in x.index and day>data.index.max():
        extra=pd.read_csv(V3/"extension_inputs.csv",index_col="date",parse_dates=["date"])
        obs=pd.read_csv(V3/"extension.csv",index_col="date",parse_dates=["date"])
        x=extra[x.columns]
        data=obs.rename(columns={"market":"yahoo_cl"})
    year=str(day.year) if day.year<2024 else "frozen"
    states=json.loads((OUT/"weights.json").read_text())
    if year not in states or day not in x.index or x.loc[day].isna().any():
        raise ValueError("No complete archived inputs or model for that origin")
    weights=states[year]
    if pd.Timestamp(weights["last_label"])>=day-pd.Timedelta(days=14):
        raise ValueError("Training outcomes did not clear the release buffer")
    market=data.yahoo_cl.loc[[day]]
    if market.isna().any():
        raise ValueError("Missing origin futures quote")
    f=predict(weights,x.loc[[day]],market)
    if day.year>=2020:
        use=states["gate"][str(bool(f.stress.iloc[0]))]
        f["gated"]=f.two_part if use else f.market
    m=json.loads((OUT/"mixture_states.json").read_text())[year]
    f=f.join(mixture.infer(m,f))
    monthly=json.loads((OUT/"scaled_states.json").read_text()).get(str(day.to_period("M")))
    if monthly and pd.Timestamp(monthly["last_label"])<day-pd.Timedelta(days=14):
        scale=(market.abs()*x.oil_vol.loc[[day]]/100*np.sqrt(20/252)).clip(lower=1)
        f=f.join(scaled.infer(monthly,market,scale))
    if day.year>=2024:
        trained=json.loads((OUT/"fixed_scale.json").read_text())
        width=(market.abs()*x.oil_vol.loc[[day]]/100*np.sqrt(20/252)).clip(lower=1)
        for key,q in zip(["lo","mid","hi"],trained["quantiles"]):
            f["fixed_scaled_"+key]=market+width*q
    return f


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--date",required=True)
    print(forecast(parser.parse_args().date).T.round(3))


