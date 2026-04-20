"""
Главен скрипт за експерименти.
Произвежда всички графики и резултати в plots/ и results.json + extra_results.json.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from signals import SIGNALS, SR, BIT_DEPTH
from lossless_audio import (
    compress, decompress_verify,
    predict_residual, optimal_rice_k,
    shannon_entropy, residual_entropy,
)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 140
plt.rcParams['savefig.bbox'] = 'tight'

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(OUT_DIR, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

BLOCK = 4096
SIG_ORDER = ['sine_440', 'chord', 'chirp', 'speech', 'pink_noise', 'white_noise', 'near_silence']
colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(SIG_ORDER)))


# ==========================================================================
# ОСНОВНИ ЕКСПЕРИМЕНТИ: компресия за всички сигнали
# ==========================================================================

print("=" * 72)
print("  БЕЗЗАГУБНА КОМПРЕСИЯ НА АУДИО СИГНАЛИ - ЕКСПЕРИМЕНТИ")
print("=" * 72)

results = {}
signal_data = {}

for key in SIG_ORDER:
    name, gen_fn = SIGNALS[key]
    print(f"\n▶ {name}")
    x = gen_fn()
    signal_data[key] = x

    H_raw = shannon_entropy(x)
    result = compress(x, block_size=BLOCK, sample_bits=BIT_DEPTH)
    H_res = residual_entropy(result['residuals'])
    lossless = decompress_verify(x, block_size=BLOCK)

    orig_bytes = result['original_bits'] // 8
    comp_bytes = (result['compressed_bits'] + 7) // 8

    results[key] = {
        'name': name,
        'num_samples': int(len(x)),
        'duration_s': len(x) / SR,
        'original_bytes': int(orig_bytes),
        'compressed_bytes': int(comp_bytes),
        'compression_ratio': float(result['compression_ratio']),
        'space_saving_pct': float(100 * (1 - 1 / result['compression_ratio'])),
        'entropy_raw_bpsample': float(H_raw),
        'entropy_residual_bpsample': float(H_res),
        'time_s': float(result['time_s']),
        'orders': result['orders'],
        'ks': result['ks'],
        'lossless': bool(lossless),
    }

    print(f"   H(x)={H_raw:.3f}  H(res)={H_res:.3f}  ratio={result['compression_ratio']:.3f}× "
          f"time={result['time_s']*1000:.1f}ms  lossless={lossless}")


# ==========================================================================
# ЕКСПЕРИМЕНТ: компресия за всеки фиксиран ред 0..4
# ==========================================================================

print("\n" + "=" * 72)
print("  Компресия при фиксиран ред на предиктора")
print("=" * 72)

per_order = {}

for key in SIG_ORDER:
    x = signal_data[key]
    ratios = []
    res_entropies = []
    for order in range(5):
        total_bits = 0
        all_res = []
        for i in range(0, len(x), BLOCK):
            blk = x[i:i + BLOCK]
            res = predict_residual(blk, order)
            _, bits = optimal_rice_k(res)
            total_bits += bits + 8
            all_res.append(res)
        orig_bits = len(x) * BIT_DEPTH
        ratios.append(orig_bits / total_bits)
        res_entropies.append(residual_entropy(np.concatenate(all_res)))
    per_order[key] = {'ratios': ratios, 'entropies': res_entropies}
    print(f"  {SIGNALS[key][0]:30} ratios = " + ", ".join(f"{r:.3f}" for r in ratios))

results['__per_order__'] = per_order


# ==========================================================================
# ЕКСПЕРИМЕНТ: Влияние на размера на блока
# ==========================================================================

print("\n" + "=" * 72)
print("  Експеримент: Влияние на размера на блока")
print("=" * 72)

block_sizes = [256, 512, 1024, 2048, 4096, 8192, 16384]
block_results = {k: [] for k in SIG_ORDER}

for key in SIG_ORDER:
    x = signal_data[key]
    for bs in block_sizes:
        res = compress(x, block_size=bs, sample_bits=BIT_DEPTH)
        block_results[key].append(res['compression_ratio'])
    print(f"  {SIGNALS[key][0]:30} " + ", ".join(f"{r:.3f}" for r in block_results[key]))


# ==========================================================================
# ЕКСПЕРИМЕНТ: Влияние на разрядността
# ==========================================================================

print("\n" + "=" * 72)
print("  Експеримент: Влияние на разрядността")
print("=" * 72)

bit_depths = [8, 12, 16, 20, 24]
depth_results = {k: [] for k in SIG_ORDER}


def requantize(x, orig_bits, new_bits):
    if new_bits == orig_bits:
        return x.astype(np.int32)
    shift = orig_bits - new_bits
    if shift > 0:
        return (x >> shift).astype(np.int32)
    else:
        return (x << -shift).astype(np.int32)


for key in SIG_ORDER:
    x16 = signal_data[key]
    for bd in bit_depths:
        x_req = requantize(x16, 16, bd)
        res = compress(x_req, block_size=4096, sample_bits=bd)
        depth_results[key].append(res['compression_ratio'])
    print(f"  {SIGNALS[key][0]:30} " + ", ".join(f"{r:.3f}" for r in depth_results[key]))


# ==========================================================================
# ЕКСПЕРИМЕНТ: Ефективност спрямо теоретичната граница на Шанън
# ==========================================================================

print("\n" + "=" * 72)
print("  Експеримент: Ефективност спрямо теоретичната граница")
print("=" * 72)

efficiency_data = []
for key in SIG_ORDER:
    x = signal_data[key]
    res = compress(x, block_size=4096, sample_bits=BIT_DEPTH)
    H_res = residual_entropy(res['residuals'])
    H_raw = shannon_entropy(x)
    theoretical_ratio = BIT_DEPTH / max(H_res, 0.001)
    actual_ratio = res['compression_ratio']
    efficiency_pct = 100 * actual_ratio / theoretical_ratio
    efficiency_data.append({
        'key': key, 'name': SIGNALS[key][0],
        'H_raw': float(H_raw), 'H_res': float(H_res),
        'theoretical_ratio': float(theoretical_ratio),
        'actual_ratio': float(actual_ratio),
        'efficiency_pct': float(efficiency_pct),
    })
    print(f"  {SIGNALS[key][0]:30} theo={theoretical_ratio:.3f}× "
          f"actual={actual_ratio:.3f}× eff={efficiency_pct:.1f}%")


# ==========================================================================
# ГРАФИКИ
# ==========================================================================

plot_names = [SIGNALS[k][0] for k in SIG_ORDER]

# ---- Фигура 1: Waveforms ----
fig, axes = plt.subplots(len(SIG_ORDER), 1, figsize=(10, 11), sharex=False)
for ax, key, c in zip(axes, SIG_ORDER, colors):
    x = signal_data[key]
    n_show = int(0.5 * SR)
    t = np.arange(n_show) / SR * 1000
    ax.plot(t, x[:n_show], color=c, linewidth=0.7)
    ax.set_title(SIGNALS[key][0], fontsize=10, loc='left')
    ax.set_ylabel("Амплитуда")
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("Време [ms]")
plt.suptitle("Времеви диаграми на тестовите сигнали (първите 500 ms)", fontsize=12)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/01_waveforms.png")
plt.close()

# ---- Фигура 2: Спектри (логаритмична честотна ос) ----
fig, axes = plt.subplots(len(SIG_ORDER), 1, figsize=(10, 11), sharex=True)
for ax, key, c in zip(axes, SIG_ORDER, colors):
    x = signal_data[key].astype(np.float64)
    X = np.fft.rfft(x * np.hanning(len(x)))
    f = np.fft.rfftfreq(len(x), 1 / SR)
    mag_db = 20 * np.log10(np.abs(X) + 1e-9)
    mag_db -= np.max(mag_db)
    ax.semilogx(f[1:], mag_db[1:], color=c, linewidth=0.6)
    ax.set_title(SIGNALS[key][0], fontsize=10, loc='left')
    ax.set_ylim(-100, 5)
    ax.set_ylabel("dB")
    ax.grid(alpha=0.3, which='both')
axes[-1].set_xlabel("Честота [Hz] (лог. скала)")
axes[-1].set_xlim(20, SR / 2)
plt.suptitle("Спектри на тестовите сигнали (логаритмична честотна ос)", fontsize=12)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/02_spectra.png")
plt.close()

# ---- Фигура 3: Compression ratio ----
fig, ax = plt.subplots(figsize=(10, 5.5))
ratios = [results[k]['compression_ratio'] for k in SIG_ORDER]
bars = ax.bar(range(len(SIG_ORDER)), ratios, color=colors,
              edgecolor='black', linewidth=0.7)
for bar, r in zip(bars, ratios):
    ax.text(bar.get_x() + bar.get_width() / 2, r + 0.05,
            f'{r:.2f}×', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_xticks(range(len(SIG_ORDER)))
ax.set_xticklabels(plot_names, rotation=30, ha='right')
ax.set_ylabel("Компресионно съотношение (оригинал / компресиран)")
ax.axhline(1.0, color='red', linestyle='--', linewidth=1, label='без компресия (1×)')
ax.set_title("Компресионно съотношение по тип сигнал")
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/03_compression_ratio.png")
plt.close()

# ---- Фигура 4: Ентропия ----
fig, ax = plt.subplots(figsize=(10, 5.5))
x_pos = np.arange(len(SIG_ORDER))
width = 0.36
H_raw = [results[k]['entropy_raw_bpsample'] for k in SIG_ORDER]
H_res = [results[k]['entropy_residual_bpsample'] for k in SIG_ORDER]
ax.bar(x_pos - width / 2, H_raw, width, label='H(x)  - суров сигнал',
       color='#b0b0b0', edgecolor='black', linewidth=0.7)
ax.bar(x_pos + width / 2, H_res, width, label='H(res) - след предиктор',
       color='#3b8bba', edgecolor='black', linewidth=0.7)
ax.axhline(BIT_DEPTH, color='red', linestyle='--', linewidth=1,
           label=f'PCM разрядност ({BIT_DEPTH} bit)')
ax.set_xticks(x_pos)
ax.set_xticklabels(plot_names, rotation=30, ha='right')
ax.set_ylabel("Ентропия [bit/отчет]")
ax.set_title("Намаление на ентропията чрез предсказващо кодиране")
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/04_entropy.png")
plt.close()

# ---- Фигура 5: Ratio vs fixed order ----
fig, ax = plt.subplots(figsize=(10, 6))
for key, c in zip(SIG_ORDER, colors):
    ax.plot(range(5), per_order[key]['ratios'],
            marker='o', color=c, label=SIGNALS[key][0], linewidth=1.8)
ax.set_xlabel("Ред на предиктора")
ax.set_ylabel("Компресионно съотношение")
ax.set_xticks(range(5))
ax.set_title("Влияние на реда на предиктора върху компресията")
ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
ax.grid(alpha=0.3)
ax.axhline(1.0, color='red', linestyle='--', linewidth=1)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/05_ratio_vs_order.png")
plt.close()

# ---- Фигура 6: Разпределение на избраните редове ----
fig, ax = plt.subplots(figsize=(10, 5.5))
order_counts = np.zeros((len(SIG_ORDER), 5))
for i, key in enumerate(SIG_ORDER):
    for o in results[key]['orders']:
        order_counts[i, o] += 1
    order_counts[i] /= order_counts[i].sum()
order_colors = plt.cm.plasma(np.linspace(0.1, 0.85, 5))
bottom = np.zeros(len(SIG_ORDER))
for o in range(5):
    ax.bar(range(len(SIG_ORDER)), order_counts[:, o], bottom=bottom,
           color=order_colors[o], edgecolor='white', linewidth=0.5,
           label=f'ред {o}')
    bottom += order_counts[:, o]
ax.set_xticks(range(len(SIG_ORDER)))
ax.set_xticklabels(plot_names, rotation=30, ha='right')
ax.set_ylabel("Дял на блоковете")
ax.set_title("Избор на оптимален ред на предиктора по блокове")
ax.legend(title="Ред", loc='center left', bbox_to_anchor=(1.02, 0.5))
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/06_order_distribution.png")
plt.close()

# ---- Фигура 7: Хистограми на остатъците ----
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
axes = axes.flatten()
for idx, (ax, key, c) in enumerate(zip(axes, SIG_ORDER, colors)):
    x = signal_data[key]
    res_order2 = predict_residual(x, 2)
    lim = max(100, int(np.percentile(np.abs(res_order2), 99.5)))
    ax.hist(np.clip(res_order2, -lim, lim), bins=100,
            color=c, edgecolor='none', alpha=0.85)
    ax.set_yscale('log')
    ax.set_title(SIGNALS[key][0], fontsize=10)
    ax.set_xlabel("Остатък")
    ax.grid(alpha=0.3)
for ax in axes[len(SIG_ORDER):]:
    ax.axis('off')
plt.suptitle("Разпределение на остатъците (предиктор ред 2, лог скала)", fontsize=12)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/07_residual_hist.png")
plt.close()

# ---- Фигура 8: Влияние на размера на блока ----
fig, ax = plt.subplots(figsize=(10, 6))
for key, c in zip(SIG_ORDER, colors):
    ax.plot(block_sizes, block_results[key],
            marker='o', color=c, linewidth=1.8, label=SIGNALS[key][0])
ax.set_xscale('log', base=2)
ax.set_xlabel("Размер на блока [отчети]")
ax.set_ylabel("Компресионно съотношение")
ax.set_title("Влияние на размера на блока върху компресията")
ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
ax.grid(alpha=0.3, which='both')
ax.set_xticks(block_sizes)
ax.set_xticklabels([str(b) for b in block_sizes])
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/08_block_size.png")
plt.close()

# ---- Фигура 9: Влияние на разрядността ----
fig, ax = plt.subplots(figsize=(10, 6))
for key, c in zip(SIG_ORDER, colors):
    ax.plot(bit_depths, depth_results[key],
            marker='s', color=c, linewidth=1.8, label=SIGNALS[key][0])
ax.set_xlabel("Разрядност на отчетите [бита]")
ax.set_ylabel("Компресионно съотношение")
ax.set_title("Влияние на разрядността върху компресията")
ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
ax.grid(alpha=0.3)
ax.set_xticks(bit_depths)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/09_bit_depth.png")
plt.close()

# ---- Фигура 10: Ефективност спрямо Шанън ----
fig, ax = plt.subplots(figsize=(11, 5.5))
x_pos = np.arange(len(SIG_ORDER))
width = 0.36
theos = [d['theoretical_ratio'] for d in efficiency_data]
acts = [d['actual_ratio'] for d in efficiency_data]
ax.bar(x_pos - width / 2, theos, width, label='Теоретичен предел (16/H(res))',
       color='#e8a33d', edgecolor='black', linewidth=0.7)
ax.bar(x_pos + width / 2, acts, width, label='Постигнат ratio',
       color='#3b8bba', edgecolor='black', linewidth=0.7)
for i, d in enumerate(efficiency_data):
    ax.text(i + width / 2, d['actual_ratio'] + 0.15,
            f'{d["efficiency_pct"]:.0f}%',
            ha='center', va='bottom', fontsize=9, fontweight='bold', color='#2F5496')
ax.set_xticks(x_pos)
ax.set_xticklabels(plot_names, rotation=30, ha='right')
ax.set_ylabel("Компресионно съотношение")
ax.set_title("Постигнат ratio vs теоретична граница на Шанън")
ax.legend(loc='upper left')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/10_efficiency.png")
plt.close()

# ---- Фигура 11: Автокорелация ----
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
axes = axes.flatten()
max_lag = 80
for ax, key, c in zip(axes, SIG_ORDER, colors):
    x = signal_data[key].astype(np.float64)
    x = x - np.mean(x)
    ac = np.correlate(x, x, mode='full')
    ac = ac[len(ac) // 2:]
    ac = ac / ac[0]
    lags = np.arange(max_lag + 1)
    ax.plot(lags, ac[:max_lag + 1], color=c, linewidth=1.5)
    ax.fill_between(lags, 0, ac[:max_lag + 1], color=c, alpha=0.3)
    ax.set_title(SIGNALS[key][0], fontsize=10)
    ax.set_xlabel("Отместване k")
    ax.set_ylabel("R(k)")
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.grid(alpha=0.3)
    ax.set_ylim(-1.1, 1.1)
for ax in axes[len(SIG_ORDER):]:
    ax.axis('off')
plt.suptitle("Нормализирани автокорелационни функции R(k) (lag 0..80)", fontsize=12)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/11_autocorr.png")
plt.close()

# ---- Фигура 12: Блок-диаграма на енкодера ----
fig, ax = plt.subplots(figsize=(12, 5.5))
ax.set_xlim(0, 14)
ax.set_ylim(0, 6)
ax.axis('off')


def _box(ax, xy, text, w=2.0, h=0.9, color='#D5E8F0', edge='#2F5496'):
    x, y = xy
    rect = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                          boxstyle="round,pad=0.04",
                          linewidth=1.5, edgecolor=edge, facecolor=color)
    ax.add_patch(rect)
    ax.text(x, y, text, ha='center', va='center', fontsize=9.5, fontweight='bold')


def _arrow(ax, start, end, label=None):
    a = FancyArrowPatch(start, end, arrowstyle='->', mutation_scale=15,
                        color='#2F5496', linewidth=1.5)
    ax.add_patch(a)
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx, my + 0.22, label, ha='center', va='bottom',
                fontsize=8, style='italic', color='#555')


# Кодер
_box(ax, (1.2, 4.5), "PCM\nвход x[n]", color='#FFF2CC')
_box(ax, (3.7, 4.5), "Блоково\nразделяне")
_box(ax, (6.3, 4.5), "Фиксиран\nпредиктор")
_box(ax, (8.9, 4.5), "Zig-zag +\nRice(k)", color='#E2EFDA')
_box(ax, (11.8, 4.5), "Битов\nпоток", color='#F8CBAD', w=1.8)
_arrow(ax, (2.2, 4.5), (2.7, 4.5))
_arrow(ax, (4.7, 4.5), (5.3, 4.5), label="4096 отчета")
_arrow(ax, (7.3, 4.5), (7.9, 4.5), label="r[n]")
_arrow(ax, (9.9, 4.5), (10.9, 4.5))
_box(ax, (6.3, 2.7), "Избор на\nоптимален ред (0..4)", w=2.8, color='#FCE4D6')
_box(ax, (8.9, 2.7), "Избор на\nоптимален k", w=2.4, color='#FCE4D6')
_arrow(ax, (6.3, 3.2), (6.3, 4.0))
_arrow(ax, (8.9, 3.2), (8.9, 4.0))

# Декодер
_box(ax, (1.2, 0.8), "Битов\nпоток", color='#F8CBAD', w=1.8)
_box(ax, (3.7, 0.8), "Rice\nдекодер", color='#E2EFDA')
_box(ax, (6.3, 0.8), "Inv. zig-zag")
_box(ax, (8.9, 0.8), "Обратен\nпредиктор")
_box(ax, (11.8, 0.8), "PCM\nx'[n] = x[n]", color='#FFF2CC', w=1.8)
_arrow(ax, (2.1, 0.8), (2.7, 0.8))
_arrow(ax, (4.7, 0.8), (5.3, 0.8), label="u[n]")
_arrow(ax, (7.3, 0.8), (7.9, 0.8), label="r[n]")
_arrow(ax, (9.9, 0.8), (10.9, 0.8))

ax.text(7, 5.6, "КОДЕР (енкодер)", ha='center', fontsize=12,
        fontweight='bold', color='#1F3864')
ax.text(7, 1.75, "ДЕКОДЕР", ha='center', fontsize=12,
        fontweight='bold', color='#1F3864')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/12_architecture.png", bbox_inches='tight', facecolor='white')
plt.close()

# ---- Фигура 13: Rice кодиране пример ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
n_vals = np.arange(-5, 6)
u_vals = np.where(n_vals >= 0, 2 * n_vals, -2 * n_vals - 1)
bars = ax.bar(n_vals, u_vals, color='#4A90D9', edgecolor='black', linewidth=0.7)
for bar, u in zip(bars, u_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, u + 0.3,
            str(u), ha='center', fontsize=10, fontweight='bold')
ax.set_xlabel("Остатък r (със знак)")
ax.set_ylabel("Zig-zag мапинг u")
ax.set_title("(а) Zig-zag кодиране: r → u")
ax.set_xticks(n_vals)
ax.grid(axis='y', alpha=0.3)
ax.axhline(0, color='black', linewidth=0.5)

ax = axes[1]
u_range = np.arange(0, 32)
for k in [0, 1, 2, 3, 4]:
    q = u_range >> k
    length = q + 1 + k
    ax.plot(u_range, length, marker='o', markersize=4, label=f'k = {k}')
ax.set_xlabel("Стойност u")
ax.set_ylabel("Дължина на кодовата дума [бита]")
ax.set_title("(б) Дължина на Rice кода за различни k")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/13_rice_example.png")
plt.close()

# ---- Фигура 14: Shannon limit scatter ----
fig, ax = plt.subplots(figsize=(10, 6))
h_axis = np.linspace(0.5, 16, 200)
ax.plot(h_axis, 16 / h_axis, 'k--', linewidth=1.5,
        label='Теоретичен предел 16 / H(res)')
for d, c in zip(efficiency_data, colors):
    ax.scatter(d['H_res'], d['actual_ratio'], s=140, color=c,
               edgecolor='black', linewidth=1.2, zorder=3)
    ax.annotate(d['name'], (d['H_res'], d['actual_ratio']),
                xytext=(10, 8), textcoords='offset points', fontsize=9)
ax.set_xlabel("Ентропия на остатъците H(res) [bit/отчет]")
ax.set_ylabel("Компресионно съотношение")
ax.set_title("Постигнати ratios спрямо теоретичната граница на Шанън")
ax.set_xlim(0, 16)
ax.set_ylim(0, 8)
ax.legend(loc='upper right')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/14_shannon_limit.png")
plt.close()


# ==========================================================================
# ЗАПИСВАНЕ НА РЕЗУЛТАТИТЕ
# ==========================================================================

json_safe = {}
for k, v in results.items():
    if k == '__per_order__':
        json_safe[k] = {sk: {kk: list(vv) for kk, vv in sv.items()}
                        for sk, sv in v.items()}
    else:
        json_safe[k] = {
            kk: (list(vv) if isinstance(vv, list) else vv)
            for kk, vv in v.items()
        }

with open(os.path.join(OUT_DIR, 'results.json'), 'w', encoding='utf-8') as f:
    json.dump(json_safe, f, ensure_ascii=False, indent=2)

extra = {
    'block_sizes': block_sizes,
    'block_results': block_results,
    'bit_depths': bit_depths,
    'depth_results': depth_results,
    'efficiency_data': efficiency_data,
}
with open(os.path.join(OUT_DIR, 'extra_results.json'), 'w', encoding='utf-8') as f:
    json.dump(extra, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 72)
print("  Готово. Резултатите са записани в results.json, extra_results.json и plots/")
print("=" * 72)