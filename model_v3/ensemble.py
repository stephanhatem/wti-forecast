"""Second iteration: learn conservative ensemble weights from settled forecasts."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .train import OUT


def apply(state, f):
    # Start from futures. A convex blend also permits persistence and nonlinear signals.
    corrections = f[["prior_spot","full","direction"]].sub(f.market,axis=0)
    return f.market + corrections.to_numpy() @ state["weights"] + state["offset"]


def main():
    f = pd.read_csv(OUT/"forecasts.csv",index_col="date",parse_dates=["date","target_date"])
    snapshot = pd.read_csv(OUT/"origin_snapshot.csv",index_col="date",parse_dates=["date"])
    f["prior_spot"] = snapshot.wti_raw.ffill(limit=2).shift(1)
    parts,states = [],{}
    for month, batch in f.loc["2017":].groupby(f.loc["2017":].index.to_period("M")):
        cutoff = batch.index.min()
        past = f.loc[f.target_date.lt(cutoff-pd.Timedelta(days=14))].dropna(subset=["prior_spot","market","full","direction","wti_target"]).tail(756)
        z = past[["prior_spot","full","direction"]].sub(past.market,axis=0).to_numpy()
        y = (past.wti_target-past.market).to_numpy()
        # Stabilize offset and weights given that successive 20-day labels overlap.
        def loss(b):
            e = y - z @ b[:3] - b[3]
            return np.sqrt(e*e+.25).mean() + .25*np.sum(b[:3]**2) + .1*b[3]**2
        fit = minimize(loss,np.zeros(4),method="SLSQP",bounds=[(0,1)]*3+[(-3,3)],
                       constraints=[{"type":"ineq","fun":lambda b:1-b[:3].sum()}])
        if not fit.success:
            raise RuntimeError(fit.message)
        state = dict(weights=fit.x[:3].tolist(),offset=fit.x[3],
                     last_label=str(past.target_date.max().date()),n=len(past))
        states[str(month)] = state
        parts.append(apply(state,batch).rename("adaptive"))
    path = OUT/"ensemble_states.json"
    path.write_text(json.dumps(states,indent=1))
    p = pd.concat(parts)
    for m,b in f.loc["2017":].groupby(f.loc["2017":].index.to_period("M")):
        np.testing.assert_allclose(apply(json.loads(path.read_text())[str(m)],b),p.loc[b.index],equal_nan=True)
    p.to_csv(OUT/"ensemble.csv")


if __name__ == "__main__":
    main()
