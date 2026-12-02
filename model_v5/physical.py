"""Convert weekly first-release reports into strictly lagged balance signals."""
import numpy as np
import pandas as pd
from model_v3.train import OUT as V3
from .download_eia import OUT


def features(source="first_release_reports.csv",output="physical_inputs.csv"):
    r = pd.read_csv(OUT/source,parse_dates=["release"]).set_index("release").sort_index()
    required=["crude_stock","gasoline_stock","distillate_stock","production","imports","exports","refinery"]
    r=r[required]
    # Thousands b/d and million barrels from EIA table 1.
    r["implied_build"] = (r.production+r.imports-r.exports-r.refinery)/1000
    f=pd.DataFrame(index=r.index)
    for n in ["crude_stock","gasoline_stock","distillate_stock"]:
        f[n+"_change4"]=(r[n]-r[n].shift(4))/r[n].shift(4)
        past=pd.concat([r[n].shift(i) for i in (52,104,156)],axis=1)
        # All values are drawn from separately archived contemporaneous reports.
        f[n+"_season"]=(r[n]-past.mean(axis=1))/past.mean(axis=1)
        f[n+"_season"] = f[n+"_season"].where(past.notna().sum(axis=1)>=2)
    for n in ["production","imports","exports","refinery","implied_build"]:
        f[n+"_change4"]=(r[n]-r[n].shift(4))/1000
    f["net_supply"]=(r.production+r.imports-r.exports-r.refinery)/1000
    f["stock_flow_discrepancy"]=(r.crude_stock-r.crude_stock.shift(1))/7-f.net_supply
    f["refinery_minus_output"]=(r.refinery-r.production)/1000
    f=f.replace([np.inf,-np.inf],np.nan)
    d=pd.read_csv(V3/"origin_snapshot.csv",parse_dates=["date"]).set_index("date")
    # One-day lag removes any intraday publication-time ambiguity.
    joined=pd.merge_asof(pd.DataFrame({"date":d.index}),f.reset_index().sort_values("release"),
                         left_on="date",right_on="release",direction="backward",allow_exact_matches=False).set_index("date")
    joined["report_age"]=(joined.index-joined.release).dt.days
    joined.loc[joined.report_age>14,f.columns]=np.nan
    joined.to_csv(OUT/output)
    return joined


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--revised",action="store_true")
    args=parser.parse_args()
    features("revised_reports.csv","revised_inputs.csv") if args.revised else features()
