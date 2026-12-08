#!/usr/bin/env python3
"""Generate Thor sm_110 prefill optimization, 16K->256K long-context, and IQ3_XXS ablation figures."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "thor_basalt_data.json")))
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "docs", "images"))
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# 1. Prefill opt (left) + 16K->256K scaling (right)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=180)
fig.patch.set_facecolor("white")

opt = DATA["sm110_prefill_opt"]
x = np.arange(len(opt))
w = 0.20
b16 = [r["before_16k"] for r in opt]
a16 = [r["after_16k"] for r in opt]
b64 = [r["before_64k"] for r in opt]
a64 = [r["after_64k"] for r in opt]

r1 = ax1.bar(x - 1.5*w, b16, w, label="Before (16K emu)", color="#94a3b8")
r2 = ax1.bar(x - 0.5*w, a16, w, label="After sm_110 MMQ (16K)", color="#2563eb")
r3 = ax1.bar(x + 0.5*w, b64, w, label="Before (64K emu)", color="#cbd5e1")
r4 = ax1.bar(x + 1.5*w, a64, w, label="After sm_110 MMQ (64K)", color="#0d9488")

for bars, mults in [(r2, [a16[i]/b16[i] for i in range(len(opt))]), (r4, [a64[i]/b64[i] for i in range(len(opt))])]:
    for bar, m in zip(bars, mults):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 45, f"{h:.0f}\n({m:.1f}x)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
for bars in (r1, r3):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 30, f"{h:.0f}", ha="center", va="bottom", fontsize=8, color="#475569")

ax1.set_xticks(x)
ax1.set_xticklabels([r["model"] for r in opt], fontsize=10)
ax1.set_ylabel("Prefill throughput (tok/s)", fontsize=10)
ax1.set_title("sm_110 NVFP4 Prefill Optimization (16K & 64K)", fontsize=11.5, fontweight="bold", pad=10)
ax1.set_ylim(0, 3150)
ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

lc = DATA["long_context"]
depths = lc["depths_k"]
ax2.plot(depths, lc["qwen4_nvfp4_int8"], "o-", color="#2563eb", lw=2.3, ms=6.5, label="Qwen4-35B-A3B NVFP4 (int8 KV, opt)")
ax2.plot(depths, lc["iq3_xxs_int8"], "s-", color="#0d9488", lw=2.3, ms=6.5, label="Qwen3.8-FN IQ3_XXS (int8 KV, primary)")
q4_x = [d for d, v in zip(depths, lc["iq3_xxs_q4_0"]) if v is not None]
q4_y = [v for v in lc["iq3_xxs_q4_0"] if v is not None]
ax2.plot(q4_x, q4_y, "^--", color="#d97706", lw=2.0, ms=6.5, label="Qwen3.8-FN IQ3_XXS (q4_0 KV)")

for d, v in zip(depths, lc["qwen4_nvfp4_int8"]):
    ax2.annotate(f"{v}", (d, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1d4ed8", fontweight="bold")
for d, v in zip(depths, lc["iq3_xxs_int8"]):
    ax2.annotate(f"{v}", (d, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#0f766e", fontweight="bold")
for d, v in zip(q4_x, q4_y):
    ax2.annotate(f"{v}", (d, v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#b45309")

ax2.set_xscale("log", base=2)
ax2.set_xticks(depths)
ax2.set_xticklabels([f"{d}K" for d in depths], fontsize=9.5)
ax2.set_xlabel("Prompt length (tokens, up to 266,381 real tokens)", fontsize=10)
ax2.set_ylabel("Engine prefill throughput (tok/s)", fontsize=10)
ax2.set_title("Real Long-Context Scaling on Thor (16K -> 256K)", fontsize=11.5, fontweight="bold", pad=10)
ax2.set_ylim(0, 3150)
ax2.legend(frameon=False, fontsize=8.5, loc="lower left")

fig.tight_layout(pad=1.6)
p1 = os.path.join(OUT, "thor-prefill-opt-and-longctx.png")
fig.savefig(p1)
plt.close(fig)
print("wrote", p1)

# 2. IQ3_XXS acceleration ablation
abl = DATA["iq3xxs_ablation"]
fig, ax = plt.subplots(figsize=(11.0, 5.6), dpi=180)
fig.patch.set_facecolor("white")

y = np.arange(len(abl))[::-1]
labels = [r["label"] for r in abl]
weighted = [r["weighted"] for r in abl]
conv = [r["conv"] for r in abl]
struct = [r["struct"] for r in abl]
prose = [r["prose"] for r in abl]

colors = []
for r in abl:
    if "Baseline" in r["label"]:
        colors.append("#475569")
    elif "--spec 0" in r["label"]:
        colors.append("#dc2626")
    elif r["weighted"] >= 47.0:
        colors.append("#0d9488")
    else:
        colors.append("#3b82f6")

bars = ax.barh(y, weighted, height=0.58, color=colors, alpha=0.88, label="Token-weighted decode (tok/s)")
ax.scatter(conv, y + 0.14, color="#1e293b", marker="o", s=26, zorder=5, label="conv")
ax.scatter(struct, y, color="#f59e0b", marker="D", s=26, zorder=5, label="struct")
ax.scatter(prose, y - 0.14, color="#7c3aed", marker="^", s=26, zorder=5, label="prose")

base_w = next(r["weighted"] for r in abl if "Baseline" in r["label"])
ax.axvline(base_w, color="#475569", ls=":", lw=1.2, alpha=0.7)

for yi, r in zip(y, abl):
    delta = (r["weighted"] / base_w - 1.0) * 100.0
    sign = "+" if delta >= 0 else ""
    ax.text(max(r["weighted"], r["struct"]) + 1.0, yi,
            f"{r['weighted']:.1f} t/s ({sign}{delta:.1f}%)  [c:{r['conv']:.1f} s:{r['struct']:.1f} p:{r['prose']:.1f}]",
            va="center", fontsize=8.3, color="#0f172a")

ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel("Decode throughput (tok/s, fixed --seed 1)", fontsize=10)
ax.set_title("Qwen3.8-Flash-Next IQ3_XXS (Primary) — Acceleration Switch Ablation on Thor", fontsize=11.5, fontweight="bold", pad=10)
ax.set_xlim(0, 82)
ax.legend(frameon=False, fontsize=8.8, loc="lower right", ncol=2)

fig.tight_layout(pad=1.4)
p2 = os.path.join(OUT, "thor-iq3xxs-ablation.png")
fig.savefig(p2)
plt.close(fig)
print("wrote", p2)
