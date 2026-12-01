"""Audit source gaps, trading calendar sensitivity, and lagged-input performance."""
import pandas as pd
import torch

from src.data import build_dataset, HORIZON
from .refine import dataset
from .download_reference import EIA_FILE
from .network import ARTIFACT, predict
from .walk_forward import OUT


def main():
    torch.set_num_threads(1)
    old, _ = build_dataset()
    d, x = dataset()
    official = pd.read_excel(EIA_FILE, sheet_name="Data 1", header=2, index_col=0).iloc[:, 0]
    gap = old.loc["2011-04":"2011-07"].query("wti_raw != wti_raw")
    print(f"2011 calendar rows missing spot: {len(gap)}; observed in reference: "
          f"{official.reindex(gap.index).notna().sum()}.")
    overlap = old.wti_raw.dropna().to_frame("local").join(official.rename("reference")).dropna()
    print(f"Overlapping spot observations: {len(overlap)}; largest absolute discrepancy: "
          f"{(overlap.local-overlap.reference).abs().max():.2f}.")
    # A stricter calendar drops EIA-only dates if both independent quotes are absent.
    # This is a sensitivity analysis: lack of a quote alone cannot prove a closure.
    periods = d.loc["2010":].copy()
    quote_days = periods.index[periods.wti_raw.notna() | periods.yahoo_cl.notna()]
    comparison = pd.DataFrame(index=periods.index)
    comparison["project_target"] = periods.index.to_series().shift(-HORIZON)
    comparison["quote_target"] = quote_days.to_series().shift(-HORIZON)
    both = comparison.dropna()
    both["changed"] = both.project_target.ne(both.quote_target)
    print("Removed EIA-only rows:", len(periods) - len(quote_days))
    print("Changed target dates by split:", both.changed.groupby(periods.split).sum().to_dict())
    both.loc[both.changed].to_csv(OUT / "calendar_sensitivity.csv")
    dates = d.index[d.usable & d.split.isin(["val","test","live"])]
    # Hold the known Yahoo market close fixed. Stress-test all learned inputs
    # together; this is deliberately conservative about spot publication timing.
    rows = []
    for lag in (0, 1, 2):
        f = predict(ARTIFACT, d, x.shift(lag), dates)[20]
        for split, s in f.groupby(d.split):
            error = (s - d.wti_target.loc[s.index]).dropna()
            rows.append([lag, split, len(error), error.abs().mean(), error.mean()])
    results = pd.DataFrame(rows, columns=["feature_lag_sessions","split","n","MAE","bias"])
    results.to_csv(OUT / "timing_sensitivity.csv", index=False)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
