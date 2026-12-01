"""Evaluate the frozen language model offline with blinded, counterbalanced prompts."""
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .sources import LOCAL, REV, ROOT
from .train import OUT

OPTIONS = ["lower","unchanged","higher"]


def decide(model, tokenizer, evidence, question):
    prompts, all_probs = [], []
    for i in range(3):
        choices = OPTIONS[i:] + OPTIONS[:i]
        text = (evidence + "\n" + question + "\n" +
                "\n".join(f"{letter}. {choice}" for letter,choice in zip("ABC",choices)) +
                "\nChoose the most likely answer. Reply with one letter.")
        prompt = tokenizer.apply_chat_template([{"role":"user","content":text}],
                                                tokenize=False,add_generation_prompt=True)
        ids = tokenizer(prompt,return_tensors="pt",add_special_tokens=False).input_ids
        with torch.inference_mode():
            logits = model(ids).logits[0,-1]
        answer_ids = [tokenizer.encode(letter,add_special_tokens=False) for letter in "ABC"]
        if any(len(a)!=1 for a in answer_ids):
            raise ValueError("Expected one token per answer")
        probs = logits[[a[0] for a in answer_ids]].softmax(dim=0).tolist()
        all_probs.append([probs[choices.index(c)] for c in OPTIONS])
        prompts.append({"text":text,"probabilities_ABC":probs})
    p = np.mean(all_probs,axis=0)
    return float(p[2]-p[0]),prompts


def main():
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(LOCAL,local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(LOCAL,local_files_only=True)
    d = pd.read_csv(OUT/"origin_snapshot.csv",index_col="date",parse_dates=["date"])
    old = sorted(pd.Timestamp(f.name[:10]) for f in (ROOT/"results"/"llm_logs").glob("*_gpt-5.4-mini_*.json"))
    dates = old + [date for split in ["test","live"] for date in d.index[d.usable & d.split.eq(split)][::20]]
    output,logs = [],[]
    for date in dates:
        r = d.loc[date]
        scale = max(1.,r.vol*np.sqrt(20))
        trend = f"The past four-week crude price change was {r.trend/scale:+.2f} typical four-week moves."
        market = (trend + f" The futures-minus-spot spread at the previous close was {r.basis/scale:+.2f} moves. "
                  f"The refining margin changed by {r.crack_change/scale:+.2f} moves over four weeks. "
                  f"The dollar index changed by {r.dollar_move:+.1f} points. Oil implied volatility was {r.implied_vol:.0f}%. "
                  "Rising refining margins may support demand. Futures already reflect public expectations. "
                  "Weigh opposing evidence and allow unchanged when signals are weak.")
        # Both prompts use the current futures anchor and the same numerical decoder.
        q = "In 20 trading sessions will the crude spot price be lower, unchanged, or higher relative to today's futures quote?"
        row = {"date":str(date.date()),"post_release":date>pd.Timestamp("2024-11-05")}
        for name,prompt in [("trend_llm",trend),("structured_llm",market)]:
            signal, prompts = decide(model,tokenizer,prompt,q)
            row[name] = r.yahoo_cl + scale*signal
            logs.append({"date":row["date"],"variant":name,"revision":REV,
                         "scale":scale,"signal":signal,"prompts":prompts})
        output.append(row)
    pd.DataFrame(output).to_csv(OUT/"llm_forecasts.csv",index=False)
    (OUT/"llm_log.json").write_text(json.dumps(logs,indent=1))
    print("Completed",len(output),"origins and",6*len(output),"model evaluations")


if __name__ == "__main__":
    main()
