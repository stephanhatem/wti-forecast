"""Evaluate fixed-weight headline extraction against count and futures controls."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from model_v3.train import OUT as V3
from .download_eia import OUT


def main():
    events=pd.read_csv(OUT/"events.csv",parse_dates=["published"])
    prompts=pd.read_csv(OUT.parent/"model_v4/language.csv",parse_dates=["date"])
    d=pd.read_csv(V3/"origin_snapshot.csv",index_col="date",parse_dates=["date","target_date"])
    old=pd.read_csv(V3/"forecasts.csv",index_col="date",parse_dates=["date"])
    rows=[]
    for date in prompts.date:
        news=events[(events.published<date)&(events.published>=date-pd.Timedelta(days=30))]
        if news.empty:
            continue
        rows.append(dict(date=date,count=len(news),
             supply=(news.supply_up-news.supply_down).mean(),
             demand=(news.demand_up-news.demand_down).mean()))
    x=pd.DataFrame(rows).set_index("date")
    models={"count":["count"],"extracted":["count","supply","demand"],
            "quant_count":["count"],"quant_extracted":["count","supply","demand"]}
    states, output = {},[]
    for period,cutoff,end in [("development","2025-03-01","2025-08-31"),
                               ("test","2025-09-01","2026-08-31"),("live","2026-09-01","2026-10-20")]:
        cutoff=pd.Timestamp(cutoff)
        past=x.index[(x.index<cutoff)&(d.target_date.reindex(x.index)<cutoff-pd.Timedelta(days=14))]
        dates=x.index[(x.index>=cutoff)&(x.index<=end)]
        state={}
        frame=pd.DataFrame(index=dates)
        frame["actual"]=d.wti_target
        frame["market"]=d.yahoo_cl
        frame["direct_news_llm"]=pd.read_csv(OUT.parent/"model_v4/language.csv",index_col="date",parse_dates=["date"]).news_llm
        frame["v3_quant"]=old.full
        for name,cols in models.items():
            anchor = old.full if name.startswith("quant_") else d.yahoo_cl
            training = past[anchor.reindex(past).notna()]
            y=(d.wti_target-anchor).loc[training]
            center=x.loc[training,cols].mean()
            scale=x.loc[training,cols].std().fillna(1).clip(lower=.01)
            z=((x.loc[training,cols]-center)/scale).clip(-4,4)
            model=Ridge(alpha=len(training)*2).fit(z,y)
            frame[name]=anchor.reindex(dates)+model.predict(((x.loc[dates,cols]-center)/scale).clip(-4,4))
            state[name]=dict(cols=cols,center=center.tolist(),scale=scale.tolist(),coef=model.coef_.tolist(),
                             intercept=float(model.intercept_),n=len(training),
                             last_label=str(d.target_date.loc[training].max().date()))
        frame["period"]=period
        states[period]=state
        output.append(frame)
    f=pd.concat(output)
    path=OUT/"event_weights.json"
    path.write_text(json.dumps(states,indent=2))
    stored=json.loads(path.read_text())
    for period,g in f.groupby("period"):
        for name,s in stored[period].items():
            z=((x.loc[g.index,s["cols"]]-s["center"])/s["scale"]).clip(-4,4)
            anchor=g.v3_quant if name.startswith("quant_") else g.market
            np.testing.assert_allclose(g[name],anchor+z.to_numpy()@s["coef"]+s["intercept"])
    f.to_csv(OUT/"event_forecasts.csv")
    x.to_csv(OUT/"event_inputs.csv")
    print(f.groupby("period").size())
    print(f[["market","v3_quant","count","extracted","direct_news_llm"]].sub(f.actual,axis=0).abs().groupby(f.period).mean())


if __name__=="__main__":
    main()
