"""Fetch EIA's archived first-release weekly petroleum balance sheets."""
import asyncio
import csv
import hashlib
import io
import re
from urllib.parse import urljoin

import aiohttp
import pandas as pd
import requests
from bs4 import BeautifulSoup

from pathlib import Path
OUT = Path(__file__).parent
INDEX = "https://www.eia.gov/petroleum/supply/weekly/archive/"


def parse(text):
    rows = list(csv.reader(io.StringIO(text)))
    values = {}
    for row in rows:
        if len(row) < 3:
            continue
        label = re.sub(r"^\(\d+\)\s*", "",row[1]).strip().lower()
        sector = row[0].strip().lower()
        mapping = {
            ("crude oil supply","domestic production"):"production",
            ("crude oil supply","imports"):"imports",
            ("crude oil supply","exports"):"exports",
            ("crude oil supply","crude oil input to refineries"):"refinery",
        }
        key=mapping.get((sector,label))
        if key is None and row[0].strip().lower() in ("commercial (excluding spr)","total motor gasoline","distillate fuel oil"):
            key={"commercial (excluding spr)":"crude_stock","total motor gasoline":"gasoline_stock",
                 "distillate fuel oil":"distillate_stock"}[row[0].strip().lower()]
            value=row[1]
        elif key:
            value=row[2]
        else:
            continue
        try:
            values[key]=float(value.replace(",",""))
        except ValueError:
            pass
    return values


async def main():
    response=requests.get(INDEX,timeout=60)
    response.raise_for_status()
    links={}
    for a in BeautifulSoup(response.content,"html.parser").select("a[href]"):
        match=re.search(r"/archive/(\d{4})/(\d{4}_\d{2}_\d{2})/wpsr_",a["href"])
        if match and 2012<=int(match[1])<=2026:
            date=pd.Timestamp(match[2].replace("_","-"))
            if date<=pd.Timestamp("2026-11-24"):
                links[date]=urljoin("https://www.eia.gov",a["href"]).rsplit("/",1)[0]+"/csv/table1.csv"
    sem=asyncio.Semaphore(8)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20), trust_env=True) as session:
        async def one(date,url):
            async with sem:
                for attempt in range(3):
                    try:
                        async with session.get(url) as r:
                            r.raise_for_status()
                            content=await r.read()
                        return {"release":date,"source":url,"sha256":hashlib.sha256(content).hexdigest(),
                                **parse(content.decode("latin1"))}
                    except (aiohttp.ClientError,asyncio.TimeoutError):
                        await asyncio.sleep(attempt+1)
                return {"release":date,"source":url,"error":"download failed"}
        records=await asyncio.gather(*(one(d,u) for d,u in links.items()))
    df=pd.DataFrame(records).sort_values("release")
    if df.release.duplicated().any():
        raise ValueError("Duplicate release dates")
    if len(df)<100 or df["crude_stock"].notna().sum()<100:
        raise RuntimeError("Archive incomplete or access denied; no output written")
    df.to_csv(OUT/"first_release_reports.csv",index=False)
    print("Archive reports",len(df),"physical fields",df.notna().sum().to_dict())


if __name__=="__main__":
    asyncio.run(main())
