"""Regression checks for maturity, forecast replay and the market benchmark."""
import json
import unittest
import numpy as np
import pandas as pd

from .train import OUT, infer


class SavedResearchTests(unittest.TestCase):
    def test_frozen_forecasts_use_only_origin_inputs(self):
        w = json.loads((OUT/"weights.json").read_text())
        p = pd.read_csv(OUT/"forecasts.csv",index_col="date")
        x = pd.read_csv(OUT/"origin_snapshot.csv",index_col="date")
        dates = p.index[p.split.eq("test")]
        for name,fit in w["frozen"].items():
            self.assertLess(fit["last_label"],fit["cutoff"])
            estimate = infer(fit,x.loc[dates,"yahoo_cl"],x.loc[dates,fit["columns"]])
            np.testing.assert_allclose(estimate,p.loc[dates,name],equal_nan=True,atol=1e-6)

    def test_monthly_ensemble_observes_label_embargo(self):
        states = json.loads((OUT/"ensemble_states.json").read_text())
        rows = pd.read_csv(OUT/"ensemble.csv",parse_dates=["date"]).date
        for month,dates in rows.groupby(rows.dt.to_period("M")):
            state = states[str(month)]
            self.assertLess(pd.Timestamp(state["last_label"]),dates.min()-pd.Timedelta(days=14))
            self.assertLessEqual(sum(state["weights"]),1.000001)
