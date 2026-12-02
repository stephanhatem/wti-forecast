"""Build presentation figures from archived forecasts; no fitting or downloads."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'presentation'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight'})

def read(path):
    return pd.read_csv(ROOT / path, parse_dates=['date'])

base = read('model_v2/forecasts.csv')
v3 = read('model_v3/forecasts.csv')[['date', 'wti_target', 'full']]
v4 = read('model_v4/forecasts.csv')[['date', 'actual', 'two_part']]
v5 = read('model_v5/revised_forecasts.csv')[['date', 'wti_target', 'physical']]
network = read('model_v2/network_forecasts.csv')[['date', 'forecast_20d']]
risk = read('model_v2/selected_forecasts.csv')[['date', 'forecast']].rename(columns={'forecast': 'risk_forecast'})
d = base.merge(v3, on='date', validate='one_to_one').merge(v4, on='date', validate='one_to_one', suffixes=('', '_v4')).merge(v5, on='date', validate='one_to_one', suffixes=('', '_v5')).merge(network, on='date', validate='one_to_one').merge(risk, on='date', validate='one_to_one')
for col in ['wti_target', 'actual_v4', 'wti_target_v5']:
    assert np.allclose(d.actual, d[col]), f'target mismatch: {col}'
models = {'Spot': 'spot', 'Futures': 'market', 'Original LSTM': 'original_lstm',
          'Change LSTM': 'change_lstm', 'v2 risk regression': 'risk_forecast',
          'v2 multi-horizon LSTM': 'forecast_20d', 'v3 ridge': 'full',
          'v4 direction + size': 'two_part', 'v5 physical*': 'physical'}
d = d.dropna(subset=['actual', *models.values()])
periods = [('val', 'Validation'), ('test', 'Test')]
print('Matched counts:', d.groupby('split').size().to_dict())
scores = []
for split, label in periods:
    part = d[d.split.eq(split)]
    assert len(part) == {'val': 395, 'test': 229, 'subsequent': 35}[split], (split, len(part))
    for name, col in models.items():
        scores.append({'period': label, 'n': len(part), 'model': name, 'mae': (part[col]-part.actual).abs().mean()})
scores = pd.DataFrame(scores)
scores.to_csv(OUT / 'matched_mae.csv', index=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
for ax, (_, label) in zip(axes, periods):
    p = scores[scores.period.eq(label)].set_index('model').loc[list(models)]
    colors = ['#aab4bd' if n != 'Futures' else '#e18632' for n in p.index]
    bars = ax.barh(p.index, p.mae, color=colors)
    ax.set_xlim(0, 10); ax.set_title(f'{label}  |  n={p.n.iloc[0]}')
    ax.bar_label(bars, fmt='%.2f', padding=3, fontsize=9)
    ax.set_xlabel('MAE ($/barrel)'); ax.grid(axis='x', alpha=.18); ax.set_axisbelow(True)
fig.suptitle('Point forecasts: same origins and outcomes within each period', fontsize=15, weight='bold')
axes[0].invert_yaxis()
fig.text(.01, -.02, '*Physical model uses revised data and estimated release dates; exploratory.', fontsize=9)
fig.savefig(OUT / 'matched_point_mae.png'); plt.close(fig)

ab = pd.read_csv(ROOT / 'model_v4/interval_ablation.csv')
ab = ab[(ab.period == 'test') & (ab.iloc[:, 1] == 'fixed')]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.8))
labels = ['Fixed dollars', 'Volatility-scaled']; colors = ['#aab4bd', '#167d8d']
ax[0].bar(labels, ab.covered * 100, color=colors); ax[0].axhline(80, color='#bf5b36', linestyle='--', label='80% target')
ax[0].set_ylim(0, 100); ax[0].set_ylabel('Observed coverage (%)'); ax[0].legend(frameon=False)
for i, x in enumerate(ab.covered * 100): ax[0].text(i, x+2, f'{x:.1f}%', ha='center')
ax[1].bar(labels, ab.width, color=colors); ax[1].set_ylabel('Mean interval width ($/barrel)')
for i, x in enumerate(ab.width): ax[1].text(i, x+.5, f'${x:.2f}', ha='center')
fig.suptitle('80% prediction intervals: coverage comes with wider ranges', fontsize=14, weight='bold')
fig.text(.01, -.02, 'Test: 229 matched origins; overlapping outcomes and repeated inspection limit inference.', fontsize=9)
fig.savefig(OUT / 'interval_tradeoff.png'); plt.close(fig)

row = pd.read_csv(ROOT / 'model_v4/episodes.csv').query("origin == '2026-02-12'").iloc[0]
fig, ax = plt.subplots(figsize=(9, 5))
labels = ['Origin spot', 'Futures forecast', 'v4 expected price', 'Realized spot']
vals = [row.spot, row.futures, row.futures + row.expected_correction, row.actual]
bars = ax.bar(labels, vals, color=['#aab4bd', '#e18632', '#167d8d', '#bf5b36'])
ax.bar_label(bars, labels=[f'${x:.2f}' for x in vals], padding=3); ax.set_ylim(0, 115)
ax.set_ylabel('WTI spot price ($/barrel)'); ax.set_title('February 12 to March 13, 2026: the missing magnitude', weight='bold')
ax.text(.5, -.18, 'Above-futures probability: 61.5%  |  Conditional upside estimate: $5.23  |  Actual futures miss: $35.64', transform=ax.transAxes, ha='center', fontsize=9)
fig.savefig(OUT / 'february_2026_failure.png'); plt.close(fig)
print('Wrote', OUT)
