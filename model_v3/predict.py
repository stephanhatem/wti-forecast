"""Predict from the archived fit using the saved origin snapshot or new features."""
import argparse
import json

import pandas as pd

from .ensemble import apply
from .train import OUT, infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date",required=True)
    parser.add_argument("--inputs",help="CSV of already lagged features with date and yahoo_cl")
    parser.add_argument("--model",choices=["all","selected","full","direction","quotes_only"],default="all")
    args = parser.parse_args()
    day = pd.Timestamp(args.date)
    weights = json.loads((OUT/"weights.json").read_text())
    key = str(day.year) if 2015 <= day.year < 2024 else "frozen"
    if day < pd.Timestamp(weights[key]["full"]["cutoff"]):
        raise SystemExit("Date precedes the archived fit")
    path = args.inputs or OUT/"origin_snapshot.csv"
    snapshot = pd.read_csv(path,index_col="date",parse_dates=["date"]).sort_index()
    if day not in snapshot.index or not snapshot.index.is_unique:
        raise SystemExit("Expected one input row for the requested date")
    x = snapshot.loc[[day]]
    market = x.yahoo_cl
    f = pd.DataFrame({"market":market})
    if args.model=="quotes_only":
        q = x if args.inputs else pd.read_csv(OUT/"quote_inputs.csv",index_col="date",parse_dates=["date"]).loc[[day]]
        pack = json.loads((OUT/"quote_weights.json").read_text())[key]
        f["quotes_only"] = infer(pack,market,q)
    else:
        for name in (["selected","full","direction"] if args.model=="all" else [args.model]):
            spec = weights["winner"] if name=="selected" else name
            f[name] = infer(weights[key][spec],market,x)
        if args.model=="all" and not args.inputs:
            f["prior_spot"] = snapshot.wti_raw.ffill(limit=2).shift(1).loc[[day]]
            states = json.loads((OUT/"ensemble_states.json").read_text())
            state = states.get(str(day.to_period("M")))
            if state and pd.Timestamp(state["last_label"]) < day:
                f["adaptive"] = apply(state,f)
            f = f.drop(columns="prior_spot")
    if f.isna().any().any():
        raise SystemExit("Missing market quote or required features at forecast origin")
    print(f.round(3).to_string())


if __name__ == "__main__":
    main()
