"""Print the core numerical results of the COMP 345 WTI forecasting project.

Usage (from the repository root):
    python results.py

Reads the saved experiment outputs in model_v2/ (no downloads, training, or API
keys needed). All errors are in US dollars per barrel of WTI spot crude.
To regenerate the CSVs from scratch, see model_v2/README.md.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "model_v2"

NAMES = {
    "spot": "Persistence (today's spot)",
    "market": "Futures market (Yahoo CL=F)",
    "original_lstm": "Original LSTM",
    "change_lstm": "Change-feature LSTM",
    "v2": "Futures-correction model",
    "risk": "Market-risk regression",
    "network": "Multi-horizon LSTM (3-seed)",
    "llm": "LLM (gpt-5.4-mini)",
}
SPLITS = {"val": "Validation (Jan 2024 - Aug 2025 origins)",
          "test": "Test (Sep 2025 - Aug 2026 origins)",
          "live": "Follow-up (Sep 1 - Oct 20, 2026 origins)"}

pd.set_option("display.width", 120)
pd.set_option("display.float_format", lambda v: f"{v:.2f}")


def header(text):
    print("\n" + "=" * len(text))
    print(text)
    print("=" * len(text))


def read(name, **kw):
    return pd.read_csv(OUT / name, **kw)


def main():
    header("1. Main benchmark: 20-trading-day-ahead WTI spot forecasts")
    bench = read("benchmark.csv")
    for split, title in SPLITS.items():
        s = bench[bench.split == split].copy()
        s["model"] = s.model.map(NAMES)
        s["direction"] = (s.direction * 100).map(lambda v: "" if pd.isna(v) else f"{v:.1f}%")
        s = s.sort_values("MAE")[["model", "n", "MAE", "RMSE", "bias", "direction"]]
        s.columns = ["Model", "Origins", "MAE", "RMSE", "Mean signed error", "Direction acc."]
        print(f"\n{title}")
        print(s.to_string(index=False))

    header("2. LLM vs. other models on the 20 matched LLM forecast dates (MAE)")
    llm = read("llm_dates.csv", index_col=0)["MAE"].rename(index=NAMES).sort_values()
    print(llm.to_frame("MAE").to_string())

    header("3. Multi-horizon LSTM vs. futures market by horizon (MAE)")
    h = read("horizons.csv").pivot_table(index=["horizon", "split"], columns="model", values="MAE")
    h = h.rename(columns=NAMES)[[NAMES["network"], NAMES["market"]]]
    print(h.to_string())

    header("4. Expanded historical evaluation: annual MAE, 2016-2023 walk-forward folds")
    annual = read("annual_mae.csv", index_col="date")
    annual = annual.rename(columns={"market": "futures (Yahoo)"})
    print(annual.to_string())
    print("\nMean over years:")
    print(annual.mean().sort_values().to_frame("mean MAE").to_string())

    header("5. Selection replay: model chosen using only prior years vs. futures")
    replay = read("selection_replay.csv")
    print(replay.to_string(index=False))
    print(f"\nAverage: selected {replay.selected_MAE.mean():.2f} vs futures {replay.market_MAE.mean():.2f}")

    header("6. Paired |error| difference, model minus reference (negative = model better)")
    pe = read("paired_errors.csv")
    pe = pe[(pe.block == 20) & pe.lo95.notna()].copy()
    pe["model"] = pe.model.map(NAMES)
    pe["reference"] = pe.reference.map(NAMES)
    print(pe[["split", "model", "reference", "n", "difference", "lo95", "hi95"]].to_string(index=False))


if __name__ == "__main__":
    main()
