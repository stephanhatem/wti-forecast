"""Weekly post-checkpoint comparison using dated EIA crude-oil reporting."""
import json
import re
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
import torch
from bs4 import BeautifulSoup
from transformers import AutoModelForCausalLM, AutoTokenizer
from model_v3.sources import LOCAL, REV

OUT = Path(__file__).parent
SOURCE = "https://www.eia.gov/todayinenergy/index.php?tg=crude%20oil"


def articles():
    cache = OUT/"news.csv"
    if not cache.exists():
        r = requests.get(SOURCE, timeout=45)
        r.raise_for_status()
        soup = BeautifulSoup(r.content,"html.parser")
        rows = []
        for link in soup.select(".tag-view h2 a"):
            date = pd.Timestamp(link.parent.find_previous_sibling("span",class_="date").get_text(strip=True))
            if pd.Timestamp("2024-10-01") <= date <= pd.Timestamp("2026-10-20"):
                rows.append((date,link.get_text(" ",strip=True),urljoin(SOURCE,link["href"])))
        if not rows:
            raise ValueError("Empty EIA archive")
        pd.DataFrame(rows,columns=["published","headline","url"]).sort_values(
            ["published","url"]).drop_duplicates().to_csv(cache,index=False)
    return pd.read_csv(cache,parse_dates=["published"])


def main():
    articles_df = articles()
    data = pd.read_csv(OUT.parent/"model_v3/origin_snapshot.csv",index_col="date",parse_dates=["date"])
    tok = AutoTokenizer.from_pretrained(LOCAL,local_files_only=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(LOCAL,local_files_only=True).eval()
    torch.set_num_threads(4)
    labels = [tok.encode(c,add_special_tokens=False) for c in "ABC"]
    assert all(len(t)==1 for t in labels)
    dates = [day for split in ("val","test","live") for day in
             data.index[(data.index>"2024-11-05") & data.usable & data.split.eq(split)][::5]]
    logs,forecasts = [],[]
    for day in dates:
        row = data.loc[day]
        available = articles_df.loc[(articles_df.published<day) &
                    (articles_df.published>=day-pd.Timedelta(days=30))].tail(2)
        info = (f"Previous-session information: four-week crude move {row.trend:+.1f} dollars, "
                f"refining margin change {row.crack_change:+.1f} dollars, Brent minus WTI {row.spread:.1f} dollars, "
                f"oil implied volatility {row.implied_vol:.0f} percent. Refining margins reflect demand for crude.")
        news = " Prior published industry reports: " + " / ".join(available.headline) if len(available) else ""
        out = {"date":day,"split":row.split,"news_count":len(available)}
        for name, context in [("market_llm",info),("news_llm",info+news)]:
            texts,choices = [],["lower","unchanged","higher"]
            for k in range(3):
                order = choices[k:]+choices[:k]
                prompt = context+" Relative to today's WTI futures quote, where will spot be in 20 trading sessions? "+", ".join(
                    f"{letter}: {choice}" for letter,choice in zip("ABC",order))+". Reply with one letter."
                texts.append(tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True))
            batch = tok(texts,return_tensors="pt",padding=True,add_special_tokens=False)
            with torch.inference_mode():
                logits = model(**batch).logits[torch.arange(3),batch.attention_mask.sum(1)-1]
                probs = logits[:,[t[0] for t in labels]].softmax(1).numpy()
            balanced = np.mean([np.roll(p,k) for k,p in enumerate(probs)],axis=0)
            out[name] = row.yahoo_cl + max(1,row.vol*np.sqrt(20))*(balanced[2]-balanced[0])
            logs.append(dict(date=str(day.date()),variant=name,revision=REV,prompts=texts,
                             probs=probs.tolist(),sources=available.url.tolist() if name=="news_llm" else []))
        forecasts.append(out)
        if len(forecasts)%10==0:
            print("Completed",len(forecasts),"of",len(dates),flush=True)
    pd.DataFrame(forecasts).to_csv(OUT/"language.csv",index=False)
    (OUT/"language_log.json").write_text(json.dumps(logs,ensure_ascii=True))


if __name__=="__main__":
    main()
