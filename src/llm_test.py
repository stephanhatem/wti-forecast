"""
LLM test-set experiment: forecasts, 90% prediction intervals, and futures sensitivity.

Runs the frozen gpt-5.4-mini forecaster (see src/llm_forecast.py) on every test
(Sep 2025 - Aug 2026) and live (Sep 1 - Oct 20, 2026) forecast origin, under two
input conditions that are otherwise identical:

    no_futures   - the original prompt: 60 days of WTI/Brent spot + 12 weekly EIA reports
    with_futures - the same prompt plus today's front-month NYMEX WTI futures price
                   (Yahoo CL=F close, the project's "market" benchmark)

Each reply is JSON with a point forecast, a 90% prediction interval, and a one-sentence
reason. Replies whose interval does not contain the point forecast (or has low > high)
are recorded as invalid rather than silently corrected, as stated in the proposal.

The test period starts after gpt-5.4-mini's knowledge cutoff (Aug 31, 2025), and the
prompt uses relative days instead of calendar dates.

Every request/response is saved in results/llm_logs_v2/<condition>/, so each forecast
is paid for once. Re-running reuses the saved replies and only redoes the analysis.

Usage (from the repo root, with OPENAI_API_KEY in .env):
    python -m src.llm_test --dry-run        # print one prompt and the call count, no API calls
    python -m src.llm_test --limit 3        # smoke test: 3 origins per condition
    python -m src.llm_test                  # full run (~528 calls), then the analysis
    python -m src.llm_test --analyze-only   # rescore from saved logs, no API calls

Outputs (results/):
    llm_test_forecasts.csv    one row per origin with both LLM conditions and comparators
    llm_test_scores.csv       MAE / RMSE / bias / direction by split, matched origins
    llm_test_intervals.csv    90% interval coverage and width, overall and by volatility
    llm_test_sensitivity.csv  how the LLM responds to being shown the futures price
    llm_test_paired.csv       paired |error| differences vs futures with bootstrap CIs
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .data import HORIZON, ROOT, build_dataset
from .llm_forecast import EFFORT, MODEL, _client, build_prompt

LOG_DIR = ROOT / "results" / "llm_logs_v2"
OUT = ROOT / "results"
V2 = ROOT / "model_v2"
CONDITIONS = ("no_futures", "with_futures")
SPLITS = ("test", "live")

INSTRUCTIONS = (
    "You are a commodity market analyst. You forecast the WTI crude oil spot "
    "price at Cushing, Oklahoma, in US dollars per barrel. Use only the data "
    "you are given. Along with your point forecast, give a 90% prediction "
    "interval: a range you believe has a 90% chance of containing the actual price."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "forecast": {"type": "number", "description": "WTI spot price in $/barrel"},
        "low90": {"type": "number", "description": "Lower end of the 90% prediction interval"},
        "high90": {"type": "number", "description": "Upper end of the 90% prediction interval"},
        "reason": {"type": "string", "description": "One short sentence"},
    },
    "required": ["forecast", "low90", "high90", "reason"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- prompts and calls

def make_prompt(daily, weekly, date, futures: float | None) -> str:
    base = build_prompt(daily, weekly, date, hide_dates=True)
    head, ask = base.rsplit("\n\n", 1)
    if futures is not None:
        head += ("\n\nToday's front-month NYMEX WTI crude oil futures price "
                 f"(rolling contract close): {futures:.2f} $/barrel")
    return (f"{head}\n\n{ask} Give your point forecast and a 90% prediction interval.")


def ask(prompt: str, client) -> dict:
    response = client.responses.create(
        model=MODEL, instructions=INSTRUCTIONS, input=prompt,
        reasoning={"effort": EFFORT},
        text={"format": {"type": "json_schema", "name": "wti_forecast_interval",
                         "schema": SCHEMA, "strict": True}},
        store=False,
    )
    reply = json.loads(response.output_text)
    reply["input_tokens"] = response.usage.input_tokens
    reply["output_tokens"] = response.usage.output_tokens
    return reply


def log_path(condition, date, prompt):
    key = hashlib.sha256(f"{MODEL}|{EFFORT}|{INSTRUCTIONS}|{prompt}".encode()).hexdigest()[:8]
    return LOG_DIR / condition / f"{date:%Y-%m-%d}_{MODEL}_{key}.json"


def origins() -> pd.DataFrame:
    """Test and live origins with the actual outcome, spot, futures, and model comparators."""
    s = pd.read_csv(V2 / "selected_forecasts.csv", index_col="date", parse_dates=["date"])
    s = s.rename(columns={"forecast": "risk"})
    s["network"] = pd.read_csv(V2 / "network_forecasts.csv", index_col="date",
                               parse_dates=["date"]).forecast_20d
    prior = pd.read_csv(V2 / "prior_extended.csv", index_col="date", parse_dates=["date"])
    s = s.join(prior[["original_lstm", "change_lstm"]])
    return s[s.split.isin(SPLITS)]


def collect(limit: int | None = None, workers: int = 8, call_api: bool = True) -> pd.DataFrame:
    daily, weekly = build_dataset()
    o = origins()
    dates = o.index if limit is None else o.groupby("split").head(limit).index
    jobs = []
    for condition in CONDITIONS:
        (LOG_DIR / condition).mkdir(parents=True, exist_ok=True)
        for date in dates:
            futures = o.at[date, "market"] if condition == "with_futures" else None
            prompt = make_prompt(daily, weekly, date, futures)
            jobs.append((condition, date, prompt, log_path(condition, date, prompt)))

    todo = [j for j in jobs if not j[3].exists()]
    print(f"{len(jobs)} forecasts needed, {len(jobs) - len(todo)} already saved, {len(todo)} to request")
    if todo and call_api:
        client = _client()
        tokens, failures = [0, 0], []

        def run(job):
            condition, date, prompt, path = job
            reply = ask(prompt, client)
            path.write_text(json.dumps({
                "date": f"{date:%Y-%m-%d}", "condition": condition, "model": MODEL,
                "effort": EFFORT, "asked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **reply, "instructions": INSTRUCTIONS, "prompt": prompt}, indent=1))
            return reply

        with ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(run, j): j for j in todo}
            for i, done in enumerate(as_completed(futures), 1):
                try:
                    r = done.result()
                    tokens[0] += r["input_tokens"]
                    tokens[1] += r["output_tokens"]
                except Exception as err:
                    condition, date = futures[done][:2]
                    failures.append((condition, f"{date:%Y-%m-%d}", str(err)[:120]))
                print(f"\r  {i}/{len(todo)} done, {len(failures)} failed", end="", flush=True)
        print(f"\n  used {tokens[0]:,} input / {tokens[1]:,} output tokens")
        for f in failures[:10]:
            print("  failed:", *f)
        if failures:
            print(f"  {len(failures)} requests failed; re-run the same command to retry only those.")

    rows = []
    for condition, date, _, path in jobs:
        if path.exists():
            r = json.loads(path.read_text())
            rows.append({"date": date, "condition": condition, "forecast": r["forecast"],
                         "low90": r["low90"], "high90": r["high90"], "reason": r["reason"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- analysis

def bootstrap(values, block=20, n=5000):
    """Paired circular block bootstrap CI for a mean (same method as model_v2/report.py)."""
    a = np.asarray(values)
    rng = np.random.default_rng(345)
    starts = rng.integers(0, len(a), size=(n, int(np.ceil(len(a) / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % len(a)).reshape(n, -1)[:, :len(a)]
    return np.quantile(a[idx].mean(axis=1), [.025, .975])


def volatility_regime(index) -> pd.Series:
    """High/low volatility by trailing 20-day std of daily WTI $ changes; threshold =
    training-period median (as specified in the proposal)."""
    daily, _ = build_dataset()
    vol = daily.wti.diff().rolling(HORIZON).std()
    threshold = vol[daily.split == "train"].median()
    return pd.Series(np.where(vol.reindex(index) > threshold, "high", "low"), index=index), threshold


def analyze(llm: pd.DataFrame) -> dict:
    o = origins()
    wide = llm.pivot(index="date", columns="condition", values=["forecast", "low90", "high90"])
    wide.columns = [f"llm_{c}" if v == "forecast" else f"{v}_{c}" for v, c in wide.columns]
    p = o.join(wide, how="inner")
    for c in CONDITIONS:
        p[f"valid_{c}"] = (p[f"low90_{c}"] <= p[f"llm_{c}"]) & (p[f"llm_{c}"] <= p[f"high90_{c}"])
    p["volatility"], threshold = volatility_regime(p.index)
    p.to_csv(OUT / "llm_test_forecasts.csv")

    names = ["llm_with_futures", "llm_no_futures", "market", "spot", "risk", "network",
             "original_lstm", "change_lstm"]
    scores, paired = [], []
    for split, g in p.groupby("split", sort=False):
        g = g.dropna(subset=names + ["actual"])
        for name in names:
            err = g[name] - g.actual
            move = g[name] - g.spot
            calls = move.ne(0)
            hit = (np.sign(move[calls]) == np.sign((g.actual - g.spot)[calls])).mean() if calls.any() else np.nan
            scores.append([split, name, len(g), err.abs().mean(), np.sqrt((err ** 2).mean()),
                           err.mean(), hit])
        for name in ("llm_with_futures", "llm_no_futures"):
            for ref in ("market", "network", "risk"):
                d = (g[name] - g.actual).abs() - (g[ref] - g.actual).abs()
                lo, hi = bootstrap(d) if len(g) >= 80 else (np.nan, np.nan)
                paired.append([split, name, ref, len(g), d.mean(), lo, hi])
    scores = pd.DataFrame(scores, columns=["split", "model", "n", "MAE", "RMSE", "bias", "direction"])
    paired = pd.DataFrame(paired, columns=["split", "model", "reference", "n", "difference", "lo95", "hi95"])

    intervals = []
    for c in CONDITIONS:
        for split in SPLITS:
            for regime in ("all", "high", "low"):
                g = p[p.split.eq(split) & (p.volatility.eq(regime) if regime != "all" else True)]
                g = g.dropna(subset=[f"llm_{c}", "actual"])
                if not len(g):
                    continue
                inside = (g.actual >= g[f"low90_{c}"]) & (g.actual <= g[f"high90_{c}"])
                intervals.append([c, split, regime, len(g), inside.mean(),
                                  (g[f"high90_{c}"] - g[f"low90_{c}"]).mean(), (~g[f"valid_{c}"]).sum()])
    intervals = pd.DataFrame(intervals, columns=["condition", "split", "volatility", "n", "coverage90",
                                                 "mean_width", "invalid_replies"])

    sens = []
    for split, g in p.groupby("split", sort=False):
        g = g.dropna(subset=["llm_with_futures", "llm_no_futures", "market"])
        gap_no = (g.llm_no_futures - g.market).abs()
        gap_with = (g.llm_with_futures - g.market).abs()
        sens.append([split, len(g), gap_no.mean(), gap_with.mean(),
                     (g.llm_with_futures - g.llm_no_futures).abs().mean(),
                     (gap_with < gap_no).mean(),
                     np.corrcoef(g.llm_with_futures - g.spot, g.market - g.spot)[0, 1],
                     np.corrcoef(g.llm_no_futures - g.spot, g.market - g.spot)[0, 1]])
    sens = pd.DataFrame(sens, columns=["split", "n", "mean_gap_to_futures_without", "mean_gap_to_futures_with",
                                       "mean_shift_when_shown_futures", "share_moved_toward_futures",
                                       "corr_predicted_move_with_futures_move_WITH",
                                       "corr_predicted_move_with_futures_move_WITHOUT"])

    scores.to_csv(OUT / "llm_test_scores.csv", index=False)
    intervals.to_csv(OUT / "llm_test_intervals.csv", index=False)
    sens.to_csv(OUT / "llm_test_sensitivity.csv", index=False)
    paired.to_csv(OUT / "llm_test_paired.csv", index=False)
    print(f"volatility threshold (training median of 20-day std of daily $ changes): {threshold:.3f}")
    return {"scores": scores, "intervals": intervals, "sensitivity": sens, "paired": paired}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print a sample prompt; no API calls")
    ap.add_argument("--limit", type=int, help="only the first N origins per split (smoke test)")
    ap.add_argument("--analyze-only", action="store_true", help="use saved logs only")
    ap.add_argument("--workers", type=int, default=8, help="parallel API requests")
    args = ap.parse_args()

    if args.dry_run:
        daily, weekly = build_dataset()
        o = origins()
        d = o.index[0]
        print(make_prompt(daily, weekly, d, o.at[d, "market"]))
        print(f"\n{len(o)} origins x {len(CONDITIONS)} conditions = {2 * len(o)} API calls")
        return

    llm = collect(args.limit, args.workers, call_api=not args.analyze_only)
    if llm.empty:
        print("No saved LLM forecasts yet.")
        return
    results = analyze(llm)
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    for name, table in results.items():
        print(f"\n== {name} ==\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
