"""Temporal and artifact replay checks."""
import json
import unittest
import numpy as np
import pandas as pd
from .predict import forecast
from .study import OUT


class ResearchChecks(unittest.TestCase):
    def test_inference_matches_saved_distributions(self):
        day="2026-02-12"
        fresh=forecast(day).iloc[0]
        for filename in ["forecasts","mixture","scaled"]:
            archived=pd.read_csv(OUT/(filename+".csv"),index_col="date").loc[day]
            common=fresh.index.intersection(archived.index)
            np.testing.assert_allclose(fresh[common].astype(float),archived[common].astype(float))

    def test_air_gap_and_news_alignment(self):
        headlines=pd.read_csv(OUT/"news.csv",parse_dates=["published"]).set_index("url").published
        for row in json.loads((OUT/"language_log.json").read_text()):
            day=pd.Timestamp(row["date"])
            self.assertGreater(day,pd.Timestamp("2024-11-05"))
            for url in row["sources"]:
                self.assertLess(headlines[url],day)
                self.assertGreaterEqual(headlines[url],day-pd.Timedelta(days=30))
        for month,fit in json.loads((OUT/"scaled_states.json").read_text()).items():
            g=pd.Period(month,freq="M")
            self.assertLess(pd.Timestamp(fit["last_label"]),g.start_time)
