"""Download and validate additional historical reference series for the follow-up."""
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from .download_markets import CACHE

RAW = CACHE.parent
EIA_FILE = RAW / "eia_wti_reference.xls"
EIA_URL = "https://www.eia.gov/dnav/pet/hist_xls/RWTCd.xls"
RISK_FILE = RAW / "yahoo_oil_risk.csv"


def main():
    response = requests.get(EIA_URL, timeout=30)
    response.raise_for_status()
    table = pd.read_excel(BytesIO(response.content), sheet_name="Data 1", header=2)
    if "Cushing" not in table.columns[1] or len(table) < 4000:
        raise ValueError("Unexpected EIA workbook")
    tmp = EIA_FILE.with_suffix(".tmp")
    tmp.write_bytes(response.content)
    tmp.replace(EIA_FILE)
    risk = {}
    for column, symbol in [("ovx", "^OVX"), ("brent_future", "BZ=F")]:
        s = yf.Ticker(symbol).history(start="2009-01-01", end="2026-12-01",
                                      auto_adjust=False, actions=False)["Close"].dropna()
        if s.empty or s.index.has_duplicates:
            raise ValueError(f"Invalid history for {symbol}")
        s.index = s.index.tz_localize(None).normalize()
        risk[column] = s
    tmp = RISK_FILE.with_suffix(".tmp")
    pd.DataFrame(risk).rename_axis("date").to_csv(tmp)
    tmp.replace(RISK_FILE)


if __name__ == "__main__":
    main()
