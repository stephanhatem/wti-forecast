"""Apply the unchanged fit to the five additional origins already examined in v3."""
import pandas as pd
from .predict import forecast
from .study import OUT,V3


def main():
    data=pd.read_csv(V3/"extension.csv",index_col="date",parse_dates=["date"])
    p=pd.concat([forecast(origin) for origin in data.index])
    p["actual"],p["spot"],p["target_date"]=data.wti_target,data.wti_raw,data.target_date
    p["v3_quotes"]=data.quotes_only
    p.to_csv(OUT/"extension.csv")
    print(p[["spot","market","sign_only","two_part","gated","mix_mid","v3_quotes"]].sub(p.actual,axis=0).abs().mean())


if __name__=="__main__":
    main()
