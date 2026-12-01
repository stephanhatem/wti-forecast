"""Cache independent energy-market closing quotes for the forecasting experiments."""
from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE = Path(__file__).resolve().parents[1] / "data" / "raw" / "yahoo_energy_markets.csv"
SYMBOLS = {"gasoline": "RB=F", "heating_oil": "HO=F", "dollar": "DX-Y.NYB"}


def main():
    quotes = {}
    for name, symbol in SYMBOLS.items():
        series = yf.Ticker(symbol).history(start="2009-01-01", end="2026-12-01",
                                           auto_adjust=False, actions=False)["Close"].dropna()
        if series.empty or series.index.has_duplicates:
            raise ValueError(f"Missing or duplicate observations for {symbol}")
        series.index = series.index.tz_localize(None).normalize()
        quotes[name] = series
        print(name, len(series), series.index.min(), series.index.max())
    frame = pd.DataFrame(quotes).sort_index().rename_axis("date")
    temporary = CACHE.with_suffix(".tmp")
    frame.to_csv(temporary)
    temporary.replace(CACHE)


if __name__ == "__main__":
    main()
