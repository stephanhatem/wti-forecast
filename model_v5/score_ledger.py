"""Score a previously frozen forecast after 20 observed future WTI sessions."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .prospective import OUT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--origin",required=True)
    parser.add_argument("--prices",required=True,help="CSV with date and observed WTI spot columns")
    args=parser.parse_args()
    date=pd.Timestamp(args.origin)
    path=OUT/"prospective"/(str(date.date())+".json")
    if not path.exists():
        raise SystemExit("No previously recorded forecast for that origin")
    forecast=json.loads(path.read_text())
    if pd.Timestamp(forecast["frozen_at"]).date()<date.date():
        raise ValueError("Invalid freeze time")
    prices=pd.read_csv(args.prices,parse_dates=["date"]).sort_values("date")
    if prices.date.duplicated().any():
        raise ValueError("Duplicate dates in observed price file")
    prices=prices.loc[(prices.date>date) & prices.wti.notna()]
    if len(prices)<20:
        raise SystemExit("Outcome has not matured: fewer than 20 observed price sessions")
    target=prices.iloc[19]
    now=datetime.now(timezone.utc)
    if target.date.date()>=now.date():
        raise SystemExit("Target price must be from an earlier date")
    payload={"origin":str(date.date()),"target_date":str(target.date.date()),"actual":float(target.wti),
             "forecast":forecast["prediction"],"error":forecast["prediction"]-float(target.wti),
             "inside_80":forecast["low80"]<=float(target.wti)<=forecast["high80"],
             "scored_at":now.isoformat(),"price_file_sha256":hashlib.sha256(Path(args.prices).read_bytes()).hexdigest(),
             "forecast_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
             "calendar_note":"Target is the 20th subsequent observed price date in the supplied file; verify exchange holidays and missing prices."}
    dest=path.with_name(path.stem+".outcome.json")
    fd=os.open(dest,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as out:
        json.dump(payload,out,indent=2)
    print(json.dumps(payload,indent=2))


if __name__=="__main__":
    main()
