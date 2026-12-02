"""Checks for archived inputs, parameter replay and prospective guardrails."""
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from .download_eia import OUT,parse
from .experiment import predict


class Checks(unittest.TestCase):
    def test_first_release_parser_and_units(self):
        text='"Commercial (Excluding SPR)","431.1","430"\n"Crude Oil Supply ","(1) Domestic Production","13,200"\n'
        parsed=parse(text)
        self.assertEqual(parsed["crude_stock"],431.1)
        self.assertEqual(parsed["production"],13200)

    def test_saved_models_and_maturity(self):
        states=json.loads((OUT/"revised_trained.json").read_text())
        f=pd.read_csv(OUT/"revised_forecasts.csv",index_col="date",parse_dates=["date"])
        q=pd.read_csv(OUT.parent/"model_v3/quote_inputs.csv",index_col="date",parse_dates=["date"])
        p=pd.read_csv(OUT/"revised_inputs.csv",index_col="date",parse_dates=["date","release"])
        x=q.join(p.drop(columns="release"))
        for fold,g in f.groupby("fold"):
            key=fold if fold.isdigit() else "frozen"
            for name,state in states[key].items():
                self.assertLess(pd.Timestamp(state["last_label"]),pd.Timestamp(state["cutoff"])-pd.Timedelta(days=14))
                np.testing.assert_allclose(g[name],predict(state,g.yahoo_cl,x.loc[g.index]),atol=1e-6)
            self.assertTrue((p.loc[g.index,"release"]<g.index).all())

    def test_event_sources_precede_all_forecasts(self):
        if not (OUT/"event_inputs.csv").exists():
            self.skipTest("Event extraction not complete")
        dates=pd.read_csv(OUT/"event_inputs.csv",parse_dates=["date"]).date
        events=pd.read_csv(OUT/"events.csv",parse_dates=["published"])
        self.assertTrue((events.published>pd.Timestamp("2024-11-05")).all())
        self.assertTrue((dates>pd.Timestamp("2024-11-05")).all())


if __name__=="__main__":
    unittest.main()
