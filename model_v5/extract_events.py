"""Extract oil-supply impact from dated EIA headlines with the pinned local LLM."""
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from model_v3.sources import LOCAL
from .download_eia import OUT

def classify(model,tok,headline,labels,question):
    prompts=[]
    for k in range(3):
        options=labels[k:]+labels[:k]
        prompt=f"Headline: {headline}\n{question}\n"+", ".join(f"{a}: {b}" for a,b in zip("ABC",options))+". Answer with a single letter."
        prompts.append(tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True))
    tok.pad_token=tok.eos_token
    batch=tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False)
    with torch.inference_mode():
        logits=model(**batch).logits[torch.arange(3),batch.attention_mask.sum(1)-1]
    ids=[tok.encode(a,add_special_tokens=False)[0] for a in "ABC"]
    prob=logits[:,ids].softmax(1).numpy()
    return np.mean([np.roll(p,k) for k,p in enumerate(prob)],axis=0),prompts,prob.tolist()


def main():
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(LOCAL,local_files_only=True)
    net=AutoModelForCausalLM.from_pretrained(LOCAL,local_files_only=True).eval()
    news=pd.read_csv(OUT.parent/"model_v4/news.csv",parse_dates=["published"])
    news=news.loc[news.published.gt("2024-11-05")].copy()
    output=[]
    for i,row in news.iterrows():
        probs,prompts,raw=classify(net,tok,row.headline,["lower supply","no clear effect","higher supply"],
                                    "What is the reported effect on oil supply?")
        demand,dp,dr=classify(net,tok,row.headline,["lower demand","no clear effect","higher demand"],
                                "What is the reported effect on oil demand?")
        output.append(dict(published=str(row.published.date()),url=row.url,headline=row.headline,
                           supply_down=float(probs[0]),supply_neutral=float(probs[1]),supply_up=float(probs[2]),
                           demand_down=float(demand[0]),demand_neutral=float(demand[1]),demand_up=float(demand[2]),
                           supply_prompts=prompts,supply_raw=raw,demand_prompts=dp,demand_raw=dr))
        if len(output)%10==0: print("Extracted",len(output),"of",len(news),flush=True)
    (OUT/"events.json").write_text(json.dumps(output,indent=1))
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,list)} for r in output]).to_csv(OUT/"events.csv",index=False)


if __name__=="__main__":
    main()
