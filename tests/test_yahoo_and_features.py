import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.download_yahoo import download
from src.lstm_model import add_change_features


class YahooAndFeaturesTests(unittest.TestCase):
    def test_download_preserves_calendar_dates_and_writes_close(self):
        dates = pd.date_range("2024-04-04", periods=2, tz="America/New_York")
        history = pd.DataFrame({"Close": [85.0, 86.0]}, index=dates)
        with tempfile.TemporaryDirectory() as directory, patch("src.download_yahoo.yf.Ticker") as ticker:
            ticker.return_value.history.return_value = history
            path = Path(directory) / "futures.csv"
            download("2024-04-01", "2024-05-01", path)
            saved = pd.read_csv(path)
        self.assertEqual(saved["date"].tolist(), ["2024-04-04", "2024-04-05"])
        self.assertEqual(saved["close"].tolist(), [85.0, 86.0])

    def test_empty_download_does_not_overwrite_existing_data(self):
        with tempfile.TemporaryDirectory() as directory, patch("src.download_yahoo.yf.Ticker") as ticker:
            ticker.return_value.history.return_value = pd.DataFrame()
            path = Path(directory) / "futures.csv"
            path.write_text("existing")
            with self.assertRaises(ValueError):
                download(output=path)
            self.assertEqual(path.read_text(), "existing")

    def test_features_use_only_current_and_past_values(self):
        n = 100
        daily = pd.DataFrame({name: np.arange(n, dtype=float) for name in
                              ["wti", "brent", "commercial_crude_stocks",
                               "crude_production", "refinery_crude_input"]})
        before = add_change_features(daily)
        daily.loc[81:, :] = -1000
        after = add_change_features(daily)
        pd.testing.assert_frame_equal(before.iloc[:81], after.iloc[:81])
        self.assertEqual(before.loc[80, "wti_change_60"], 60)


if __name__ == "__main__":
    unittest.main()
