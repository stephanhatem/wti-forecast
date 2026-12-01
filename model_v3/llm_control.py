"""Measure the LLM's unconditional answer preference after seeing prompt failures."""
import json
import pandas as pd
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from .llm import decide
from .sources import LOCAL
from .train import OUT


def main():
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(LOCAL,local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(LOCAL,local_files_only=True)
    logs = json.loads((OUT/"llm_log.json").read_text())
    prompt = "No additional market information is supplied. Futures reflect public expectations."
    question = "In 20 trading sessions will the crude spot price be lower, unchanged, or higher relative to today's futures quote?"
    signal,prompts = decide(model,tokenizer,prompt,question)
    (OUT/"neutral_prompt.json").write_text(json.dumps(dict(signal=signal,prompts=prompts),indent=1))
    frame = pd.read_csv(OUT/"llm_forecasts.csv",index_col="date")
    data = pd.read_csv(OUT/"origin_snapshot.csv",index_col="date")
    scale = pd.Series({r["date"]:r["scale"] for r in logs})
    frame["neutral_llm"] = data.yahoo_cl.reindex(frame.index)+signal*scale
    frame["debiased_llm"] = frame.structured_llm - signal*scale
    frame[["neutral_llm","debiased_llm"]].to_csv(OUT/"llm_control.csv")
    print("Unconditional direction score",signal)


if __name__ == "__main__":
    main()
