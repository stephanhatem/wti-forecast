"""Load a saved fit for a historical origin; all input columns are already lagged."""
import argparse
import json

import pandas as pd

from .ensemble import apply
from .train import OUT, infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date",required=True)
    args = parser.parse_args()
    day = pd.Timestamp(args.date)
    weights = json.loads((OUT/"weights.json").read_text())
    key = str(day.year) if 2015 <= day.year < 2024 else "frozen"
    if day < pd.Timestamp(weights[key]["full"]["cutoff"]):
        raise SystemExit("Date precedes the archived fit")
    x = pd.read_csv(OUT/"origin_snapshot.csv",index_col="date",parse_dates=["date"]).loc[[day]]
    f = pd.DataFrame({"market":x.yahoo_cl,"wti_raw":x.wti_raw})
    for name in ("full","direction",weights["winner"]):
        f[name] = infer(weights[key][name],x.yahoo_cl,x)
    states = json.loads((OUT/"ensemble_states.json").read_text())
    state = states.get(str(day.to_period("M")))
    if state and pd.Timestamp(state["last_label"]) < day:
        f["adaptive"] = apply(state,f)
    print(f.round(3).to_string())


if __name__ == "__main__":
    main()
