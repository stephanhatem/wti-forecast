"""Fetch free, fixed-window market inputs and a pinned 2024 language model."""
from pathlib import Path
import argparse
import hashlib
import requests
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REV = "4873f67095301d304753fae05bc09ec766634e50"
MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
LOCAL = RAW / REV


def checkpoint():
    LOCAL.mkdir(parents=True, exist_ok=True)
    for name in ["config.json","tokenizer.json","tokenizer_config.json","model.safetensors"]:
        path = LOCAL / name
        url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}"
        if path.exists():
            continue
        tmp = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1024*1024):
                    f.write(chunk)
        tmp.replace(path)
        print("Downloaded",name,flush=True)


def markets():
    series = {}
    for name, ticker in {"vix":"^VIX","ten_year":"^TNX","copper":"HG=F"}.items():
        data = yf.Ticker(ticker).history(start="2009-01-01",end="2026-12-01",auto_adjust=False)
        s = data.Close.dropna()
        if len(s)<4000 or not s.index.is_unique:
            raise ValueError(f"Incomplete history for {ticker}")
        s.index = s.index.tz_localize(None).normalize()
        series[name] = s
    pd.DataFrame(series).rename_axis("date").to_csv(RAW/"v3_macro.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--llm",action="store_true")
    args = p.parse_args()
    checkpoint() if args.llm else markets()
