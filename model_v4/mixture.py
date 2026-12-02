"""Follow-up: distinguish a distribution's mean from its MAE-optimal median."""
import json
import numpy as np
import pandas as pd
from .study import OUT,load


def infer(state,frame):
    p=frame.p_up.to_numpy()
    out=pd.DataFrame(index=frame.index)
    levels=state["levels"]
    for q,label in [(.1,"lo"),(.5,"mid"),(.9,"hi")]:
        # Lower-tail ordering is reversed when sampling a negative magnitude.
        neg=np.interp(1-q/np.maximum(1-p,1e-12),levels,state["negative"])
        pos=np.interp((q-(1-p))/np.maximum(p,1e-12),levels,state["positive"])
        out["mix_"+label]=frame.market+np.where(q<=1-p,-frame.down_size*neg,frame.up_size*pos)
    return out


def main():
    d,x=load()
    base=pd.read_csv(OUT/"forecasts.csv",index_col="date",parse_dates=["date"])
    parts, states=[],{}
    for key in [*range(2015,2024),"frozen"]:
        cutoff=pd.Timestamp(key if isinstance(key,int) else 2024,1,1)
        keep=d.usable & d.target_date.lt(cutoff-pd.Timedelta(days=14)) & x.notna().all(axis=1)
        residual=(d.wti_target-d.yahoo_cl)[keep].dropna()
        levels=np.linspace(0,1,101)
        state={"levels":levels.tolist(),"last_label":str(d.target_date[keep].max().date())}
        for name,side in [("positive",residual[residual>0]),("negative",-residual[residual<=0])]:
            scale=side.clip(upper=side.quantile(.99)).mean()
            state[name]=(side/scale).quantile(levels).tolist()
        rows=base[base.index.year==key] if isinstance(key,int) else base[base.index.year>=2024]
        parts.append(infer(state,rows))
        states[str(key)]=state
    path=OUT/"mixture_states.json"
    path.write_text(json.dumps(states,indent=1))
    result=pd.concat(parts)
    for key,state in json.loads(path.read_text()).items():
        rows=base[base.index.year==int(key)] if key.isdigit() else base[base.index.year>=2024]
        np.testing.assert_allclose(result.loc[rows.index],infer(state,rows))
    result.to_csv(OUT/"mixture.csv")


if __name__=="__main__":
    main()
