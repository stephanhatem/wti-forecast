"""Download Yahoo's CL=F daily history into data/raw.

Run: python -m src.download_yahoo [--start 2010-01-01] [--end YYYY-MM-DD]
The end date is exclusive. CL=F is Yahoo's rolling quoted contract; its
contract selection and close are not equivalent to a particular CME delivery
month or necessarily the official settlement price.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

from .data import ROOT

OUTPUT = ROOT / "data" / "raw" / "yahoo_cl_futures.csv"


def download(start: str = "2010-01-01", end: str | None = None,
             output: Path = OUTPUT) -> pd.DataFrame:
    # Exclude today's potentially incomplete candle unless the caller chooses an end.
    end = end or pd.Timestamp.now(tz="America/New_York").date().isoformat()
    frame = yf.Ticker("CL=F").history(start=start, end=end, interval="1d",
                                       auto_adjust=False, actions=False, raise_errors=True)
    if frame.empty or "Close" not in frame:
        raise ValueError("Yahoo returned no CL=F closing prices; existing file was not changed")
    frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
    frame.index.name = "date"
    frame.columns = [str(c).lower().replace(" ", "_") for c in frame.columns]
    frame = frame.sort_index()
    if frame.index.has_duplicates or frame["close"].isna().any():
        raise ValueError("Yahoo returned duplicate dates or missing closes; existing file was not changed")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, float_format="%.6f")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", help="exclusive end date (default: today in New York)")
    args = parser.parse_args()
    frame = download(args.start, args.end)
    print(f"Saved {len(frame):,} rows ({frame.index.min().date()} to "
          f"{frame.index.max().date()}) to {OUTPUT}")


if __name__ == "__main__":
    main()
