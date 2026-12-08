#!/usr/bin/env python3
"""Draw the Jetson AGX Thor (sm_110) figures for the basalt fork.

Three charts, all from `basalt-bench --community` rows (preset `community-1`, cold engine per phase):
  1. thor-basalt-speeds.png    every model measured on this Thor
  2. thor-vs-spark.png         this Thor (sm_110) against upstream's DGX Spark (GB10) rows, same engine, same quant
  3. thor-basalt-vs-strata.png basalt vs Strata on the SAME Thor machine

Numbers live in thor_basalt_data.json next to this script; nothing here is estimated.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "thor_basalt_data.json")))
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "docs", "images"))
os.makedirs(OUT, exist_ok=True)

C_THOR = "#1f77b4"
C_SPARK = "#9aa0a6"
C_STRATA = "#c0392b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name, rect=None):
    if rect is not None:
        fig.tight_layout(rect=rect)
    else:
        fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=170)
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


def panel_speeds(ax, rows, key, title, ylab):
    labels = [r["label"] for r in rows]
    vals = [r.get(key) for r in rows]
    bars = ax.bar(range(len(rows)), [v if v is not None else 0 for v in vals], color=C_THOR, width=0.62)
    for i, (b, v) in enumerate(zip(bars, vals)):
        if v is None:
            ax.text(b.get_x() + b.get_width() / 2, 2, "n/a", ha="center", va="bottom", fontsize=8, color="#555")
        else:
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylab)
    ax.set_ylim(0, max([v for v in vals if v is not None] + [1]) * 1.22)
    ax.grid(axis="y", alpha=0.25)


def fig_speeds():
    rows = DATA["thor"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    panel_speeds(axes[0], rows, "pp16k", "Prefill 16K tokens (cold, tok/s)", "tok/s")
    panel_speeds(axes[1], rows, "pp64k", "Prefill 64K tokens (cold, tok/s)", "tok/s")
    panel_speeds(axes[2], rows, "decode", "Decode, community mix (tok/s)", "tok/s")
    fig.suptitle("Basalt on NVIDIA Jetson AGX Thor (sm_110) — measured, engine 0.7.1 thor/sm110, MAXN, kv int8, one model at a time", fontsize=10.5)
    save(fig, "thor-basalt-speeds.png")


def fig_vs_spark():
    rows = DATA["vs_spark"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    n = len(rows)
    idx = range(n)
    for ax, key, title in ((axes[0], "pp16k", "Prefill 16K (tok/s)"),
                           (axes[1], "pp64k", "Prefill 64K (tok/s)"),
                           (axes[2], "decode", "Decode, community mix (tok/s)")):
        t = [r["thor"].get(key) for r in rows]
        s = [r["spark"].get(key) for r in rows]
        for j, (vals, col, off) in enumerate(((t, C_THOR, -0.2), (s, C_SPARK, 0.2))):
            bars = ax.bar([i + off for i in idx], [v if v is not None else 0 for v in vals], width=0.38, color=col)
            for b, v in zip(bars, vals):
                if v is None:
                    ax.text(b.get_x() + b.get_width() / 2, 2, "n/a", ha="center", va="bottom", fontsize=7.5, color="#555")
                else:
                    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(list(idx))
        ax.set_xticklabels([f"{r['model']}\n{r['quant']}" for r in rows], rotation=20, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(0, max([v for v in t + s if v is not None] + [1]) * 1.25)
    axes[0].set_ylabel("tok/s")
    import matplotlib.patches as mp
    handles = [mp.Patch(color=C_THOR, label="Jetson AGX Thor sm_110 (this machine, 128.6 GB/s RAM, 130 W)"),
               mp.Patch(color=C_SPARK, label="DGX Spark GB10 (upstream community rows, ~87-107 GB/s RAM)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle("Basalt, same engine and same quant: Jetson AGX Thor vs DGX Spark (community-1 protocol, both cold)", fontsize=10.5)
    save(fig, "thor-vs-spark-basalt.png", rect=[0, 0.08, 1, 0.94])


def fig_vs_strata():
    rows = DATA["vs_strata"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2))
    idx = range(len(rows))
    for ax, key, title in ((axes[0], "prompt", "Prompt / prefill throughput on the same Thor (tok/s)"),
                           (axes[1], "decode", "Single-stream decode on the same Thor (tok/s)")):
        b = [r["basalt"].get(key) for r in rows]
        s = [r["strata"].get(key) for r in rows]
        for vals, col, off in ((b, C_THOR, -0.2), (s, C_STRATA, 0.2)):
            bars = ax.bar([i + off for i in idx], [v if v is not None else 0 for v in vals], width=0.38, color=col)
            for bb, v in zip(bars, vals):
                if v is None:
                    ax.text(bb.get_x() + bb.get_width() / 2, 2, "n/a", ha="center", va="bottom", fontsize=7.5, color="#555")
                else:
                    ax.text(bb.get_x() + bb.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(list(idx))
        ax.set_xticklabels([f"{r['model']}\n{r['note']}" for r in rows], rotation=18, ha="right", fontsize=7.8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(0, max([v for v in b + s if v is not None] + [1]) * 1.25)
    axes[0].set_ylabel("tok/s")
    import matplotlib.patches as mp
    handles = [mp.Patch(color=C_THOR, label="basalt (thor/sm110, 0.7.1, community-1: 16K/64K cold, spec decode on)"),
               mp.Patch(color=C_STRATA, label="Strata 0.1.75.2-sor (standard-v1 16K cell, 4 slots, or serving-smoke serial)")]
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False, fontsize=8.5)
    fig.suptitle("Two engines, one Jetson AGX Thor: basalt vs Strata (different protocols, both measured here)", fontsize=10.5)
    save(fig, "thor-basalt-vs-strata.png", rect=[0, 0.12, 1, 0.94])


if __name__ == "__main__":
    fig_speeds()
    fig_vs_spark()
    fig_vs_strata()
