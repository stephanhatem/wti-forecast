"""Use the saved market-risk regression, or refit it from pre-2024 labels."""
import argparse
import json

import numpy as np
import pandas as pd

from .refine import Spec, dataset, fit_predict, origin_data
from .walk_forward import OUT

FILE = OUT / "risk_weights.json"


def predict_saved(d, x, dates, weights):
    if dates.min() < pd.Timestamp(weights["cutoff"]):
        raise ValueError("Origin precedes the fit cutoff")
    if weights["scaled"]:
        raise ValueError("Unexpected target scaling in risk regression weights")
    z = ((x.loc[dates, weights["columns"]].to_numpy()-weights["center"])/weights["scale"]).clip(-5,5)
    return d.yahoo_cl.loc[dates] + z @ np.asarray(weights["coef"]) + weights["intercept"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--date")
    args = parser.parse_args()
    if args.train:
        d, x = dataset()
        spec = Spec(**json.loads((OUT / "selected.json").read_text()))
        cutoff = pd.Timestamp("2024-01-01")
        dates = d.index[d.index >= cutoff]
        weights = {}
        expected = fit_predict(d, x, spec, cutoff, dates, export=weights)
        restored = predict_saved(d, x, dates, weights)
        np.testing.assert_allclose(expected, restored, equal_nan=True)
        FILE.write_text(json.dumps(weights, indent=2) + "\n")
    else:
        d, x = origin_data()
    date = pd.Timestamp(args.date) if args.date else d.index.max()
    if date not in d.index:
        raise SystemExit("No origin data for this date")
    value = predict_saved(d, x, pd.DatetimeIndex([date]), json.loads(FILE.read_text())).iloc[0]
    if pd.isna(value):
        raise SystemExit("Insufficient market data on the requested date")
    print(f"{date.date()} 20-session forecast: ${value:.2f}/barrel")


if __name__ == "__main__":
    main()
