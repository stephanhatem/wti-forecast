"""Compare the original and optional change-feature LSTMs on validation only."""
import torch

from .baselines import persistence_forecast, yahoo_futures_forecast
from .data import build_dataset
from .evaluate import compare
from .lstm_model import (CHANGE_FEATURES, add_change_features, fit_lstm,
                         lstm_forecast, make_windows)


def main():
    torch.set_num_threads(1)
    daily, _ = build_dataset()
    original = make_windows(daily)
    changed = make_windows(add_change_features(daily), features=CHANGE_FEATURES)
    original_model, original_history = fit_lstm(original)
    changed_model, changed_history = fit_lstm(changed)
    forecasts = {
        "persistence": persistence_forecast(daily),
        "yahoo_cl": yahoo_futures_forecast(daily),
        "lstm": lstm_forecast(original_model, original),
        "lstm_changes": lstm_forecast(changed_model, changed),
    }
    if daily["yahoo_cl"].isna().all():
        del forecasts["yahoo_cl"]
        print("Yahoo data absent; run python -m src.download_yahoo to add it.")
    print("Selected epochs:", original_history.val_loss.idxmin(),
          changed_history.val_loss.idxmin())
    print(compare(daily, forecasts, splits=("val",), same_rows=True).round(3))


if __name__ == "__main__":
    main()
