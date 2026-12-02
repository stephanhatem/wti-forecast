"""Rebuild COMP 345 slide graphics offline from archived evaluations."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/presentation/trading"
OUT.mkdir(parents=True, exist_ok=True)
NAVY, TEAL, GOLD, GRAY = "#142e46", "#007c78", "#ac6915", "#526677"
plt.rcParams.update({"font.size": 14, "text.color": NAVY, "axes.labelcolor": GRAY,
                     "xtick.color": GRAY, "ytick.color": NAVY, "svg.fonttype": "none"})


def canvas(kicker, title, subtitle):
    fig = plt.figure(figsize=(12.8, 7.2), facecolor="white")
    fig.text(.08, .91, kicker.upper(), color=TEAL, size=12, weight="bold")
    fig.text(.08, .80, title, size=29, weight="bold")
    fig.text(.08, .73, subtitle, size=15, color=GRAY)
    return fig


def finish(fig, name, caption):
    fig.text(.08, .06, caption, size=12, color=GRAY)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=150)
    plt.close(fig)


def axes(fig, bounds):
    ax = fig.add_axes(bounds)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    return ax


fig = canvas("01   /   Benchmark", "Small test gains over futures remain uncertain",
             "Reduction in mean absolute error versus the futures quote ($/barrel)")
ax = axes(fig, [.28, .25, .62, .39])
v2 = pd.read_csv(ROOT / "model_v2/paired_errors.csv").query(
    "split == 'test' and reference == 'market' and block == 20").set_index("model")
v3 = pd.read_csv(ROOT / "model_v3/paired_intervals.csv").query(
    "period == 'test' and model == 'full' and block == 20").iloc[0]
rows = [v2.loc["risk", ["difference", "lo95", "hi95"]], 
        v3[["MAE_minus_market", "low95", "high95"]],
        v2.loc["network", ["difference", "lo95", "hi95"]]]
ax.axvline(0, color=GOLD, lw=1.8, ls="--")
for y, row in enumerate(rows):
    gain, upper, lower = -row.to_numpy(dtype=float)
    ax.plot([lower, upper], [y, y], color=TEAL, lw=3, marker="|", ms=13)
    ax.scatter(gain, y, s=100, color=NAVY, zorder=3)
    ax.annotate(f"+{gain:.2f}", (gain, y), xytext=(0, 10), textcoords="offset points",
                ha="center", weight="bold")
ax.set(yticks=range(3), yticklabels=["v2 risk regression", "v3 ridge", "Multi-horizon LSTM"],
       ylim=(2.55, -.6), xlim=(-.8, .8), xlabel="←  Futures more accurate                         Model more accurate  →")
finish(fig, "01_futures_edge", "229 matched test origins  •  Lines show descriptive 95% paired bootstrap intervals using 20-origin blocks.")

fig = canvas("02   /   Shock anatomy", "WTI rose $35.40 over one forecast window",
             "February 12 forecast for March 13, 2026   |   Cushing WTI spot ($/barrel)")
ax = axes(fig, [.09, .21, .72, .44])
prices = pd.read_csv(ROOT / "model_v3/origin_snapshot.csv", parse_dates=["date"]).set_index("date")
path = prices.loc["2026-02-12":"2026-03-13", "wti_raw"].dropna()
band = pd.read_csv(ROOT / "model_v4/fixed_scale_forecasts.csv").set_index("date").loc["2026-02-12"]
episode = pd.read_csv(ROOT / "model_v4/episodes.csv").set_index("origin").loc["2026-02-12"]
ax.axhspan(band.lo, band.hi, color="#d9ecea")
ax.axhline(episode.futures, ls="--", color=GOLD)
ax.plot(path.index, path, color=NAVY, lw=3, marker="o", ms=3)
ax.scatter(path.index[-1], path.iloc[-1], color=NAVY, s=60)
ax.text(1.01, path.iloc[-1], f"Spot  ${path.iloc[-1]:.2f}", transform=ax.get_yaxis_transform(), va="center", weight="bold")
ax.text(1.01, episode.futures, f"Futures  ${episode.futures:.2f}", transform=ax.get_yaxis_transform(), va="center", color=GOLD)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.set_xticks(pd.to_datetime(["2026-02-12","2026-02-20","2026-02-27","2026-03-06","2026-03-13"]))
ax.set_xlim(path.index[0], path.index[-1])
finish(fig, "02_february_path", f"Shaded band shows the frozen 80% interval for March 13 (${band.lo:.2f}–${band.hi:.2f}), issued February 12.")

fig = canvas("03   /   Forecast risk", "Wider intervals reached the 80% target on test",
             "Same 229 origins and calibration history   |   Only the scaling of historical errors changes")
scores = pd.read_csv(ROOT / "model_v4/interval_ablation.csv").query(
    "period == 'test' and window == 'fixed'").set_index("units").loc[["dollars","scaled"]]
for left, metric, title in [(.09,"covered","Outcomes inside interval"),(.55,"width","Mean interval width")]:
    ax = axes(fig, [left,.24,.36,.36])
    values = scores[metric] * (100 if metric == "covered" else 1)
    bars = ax.bar(range(2), values, color=["#a0b0bb",TEAL], width=.55)
    ax.set_title(title, loc="left", color=NAVY, fontsize=16)
    ax.set_xticks(range(2), ["Fixed dollars","Volatility-scaled"])
    ax.set_yticks([])
    ax.set_ylim(0, 100 if metric == "covered" else 36)
    ax.bar_label(bars, labels=[f"{v:.1f}%" if metric == "covered" else f"${v:.2f}" for v in values],
                 padding=5, weight="bold")
finish(fig, "03_interval_cost", "Interval score improved from 54.27 to 47.48. Lower scores reward narrow ranges and penalize missed outcomes.")
