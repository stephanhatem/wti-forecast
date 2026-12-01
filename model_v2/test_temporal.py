"""Regression checks for temporal ordering and the shipped model."""
import unittest

import numpy as np
import pandas as pd
import torch

from .bias_study import corrections
from .network import ARTIFACT, predict
from .sequence_study import COLS


class ForecastTests(unittest.TestCase):
    def test_saved_model_predicts_without_labels_or_future_rows(self):
        torch.set_num_threads(1)
        dates = pd.bdate_range("2024-01-01", periods=70)
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.normal(size=(70,len(COLS))), index=dates, columns=COLS)
        d = pd.DataFrame({"yahoo_cl":np.linspace(70, 72, 70)}, index=dates)
        origin = dates[64]
        expected = predict(ARTIFACT, d, x, [origin])
        actual = predict(ARTIFACT, d.loc[:origin], x.loc[:origin], [origin])
        pd.testing.assert_frame_equal(expected, actual)
        self.assertTrue(actual.notna().all().all())
        x.loc[dates[55:60]] = np.nan
        self.assertTrue(predict(ARTIFACT, d, x, [origin]).isna().all().all())

    def test_unsettled_outcomes_cannot_adjust_bias(self):
        dates = pd.bdate_range("2020-01-01", periods=220)
        p = pd.DataFrame({"actual":2., "guess":1., "target_date":dates.shift(20)},index=dates)
        origin = dates[185]
        original = corrections(p,"guess").at[origin]
        p.loc[p.target_date >= origin, "actual"] = 1000.
        self.assertEqual(original, .5)
        self.assertEqual(corrections(p,"guess").at[origin], original)
