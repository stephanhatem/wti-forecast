"""Create an append-only prospective ledger for the frozen futures/interval decision."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

OUT=Path(__file__).parent
LEDGER=OUT/"prospective_ledger.jsonl"
CONFIG=OUT/"final_config.json"


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",required=True,help="CSV with origin, observed_at, yahoo_cl, oil_vol, oil_vol_observed_at")
    parser.add_argument("--record",action="store_true",help="append forecast after validating times and data")
    args=parser.parse_args()
    path=Path(args.input)
    data=pd.read_csv(path)
    if len(data)!=1:
        raise ValueError("Input must contain exactly one origin")
    row=data.iloc[0]
    now=datetime.now(timezone.utc)
    origin=pd.Timestamp(row.origin).date()
    if origin!=pd.Timestamp(now).tz_convert("America/New_York").date():
        raise ValueError("Origin must be the current New York date; historical backfills are forbidden")
    start=pd.Timestamp(origin,tz="America/New_York")+pd.Timedelta(hours=17)
    observed=pd.Timestamp(row.observed_at)
    vol_observed=pd.Timestamp(row.oil_vol_observed_at)
    if observed.tzinfo is None or vol_observed.tzinfo is None:
        raise ValueError("Both observation timestamps must include timezone offsets")
    if pd.Timestamp(now)<start or observed<start or observed>pd.Timestamp(now):
        raise ValueError("Futures close must be observed after 17:00 New York and no later than now")
    if vol_observed>observed or vol_observed.date()>=origin or (observed-vol_observed)>pd.Timedelta(days=7):
        raise ValueError("Oil volatility must be observed before the origin, within seven days")
    quote,vol=float(row.yahoo_cl),float(row.oil_vol)
    if not np.isfinite([quote,vol]).all() or vol<=0:
        raise ValueError("Invalid market inputs")
    config=json.loads(CONFIG.read_text())
    width=max(1,abs(quote)*vol/100*np.sqrt(20/252))
    q=config["interval_quantiles"]
    payload={"origin":str(origin),"frozen_at":now.isoformat(),"observed_at":str(observed),
             "oil_vol_observed_at":str(vol_observed),"futures":quote,"oil_vol":vol,
             "prediction":quote,"low80":quote+q[0]*width,"high80":quote+q[2]*width,
             "input_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
             "config_sha256":hashlib.sha256(CONFIG.read_bytes()).hexdigest(),"actual":None}
    print(json.dumps(payload,indent=2))
    if args.record:
        # O_EXCL prevents concurrent overwrite and preserves a single record for each origin.
        directory=OUT/"prospective"
        directory.mkdir(exist_ok=True)
        dest=directory/(str(origin)+".json")
        fd=os.open(dest,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w",encoding="utf-8") as file:
            json.dump(payload,file,indent=2)


if __name__=="__main__":
    run()
