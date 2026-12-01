#!/usr/bin/env python3
"""Figure 1: four-protocol overview of logical T-count MdAPE.

Uses exactly the estimands of the manuscript's main table (Table 1):
  grouped  : mean over the five seeds
  loso     : median over held-out families for the tree models, fold mean for ridge
  scale    : single deterministic split
  crosssrc : single deterministic split

Outputs vector PDF (used by the manuscript) and a PNG preview.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "results" / "evaluation"
FIG = ROOT / "results" / "figures"

PROTOCOLS = ["grouped", "loso", "scale", "crosssrc"]
LABELS = ["A: grouped", "B: LOSO", "C: scale", "D: cross-source"]
MODELS = ["ridge", "rf", "xgb"]
MODEL_LABELS = {"ridge": "Ridge", "rf": "Random forest", "xgb": "GBDT"}
COLORS = {"ridge": "#9aa0a6", "rf": "#2f6fb2", "xgb": "#e08a2e"}


def headline_mdape() -> dict:
    m = pd.read_csv(EVAL / "metrics_raw_v8.csv")
    t = m[m["target"] == "logical_t_count"]
    out = {}
    for p in PROTOCOLS:
        s = t[t["protocol"] == p]
        for mo in MODELS:
            v = s.loc[s["model"] == mo, "mdape_pct"].dropna()
            if len(v) == 0:
                raise ValueError(f"no rows for {p}/{mo}")
            if p == "loso" and mo in ("rf", "xgb"):
                out[(p, mo)] = float(v.median())
            else:
                out[(p, mo)] = float(v.mean())
    return out


def main() -> None:
    vals = headline_mdape()
    if not FIG.is_dir():
        FIG.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(PROTOCOLS))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=200)
    for i, mo in enumerate(MODELS):
        ys = [vals[(p, mo)] for p in PROTOCOLS]
        bars = ax.bar(x + (i - 1) * w, ys, w, label=MODEL_LABELS[mo],
                      color=COLORS[mo], edgecolor="black", linewidth=0.5)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y * 1.16,
                    f"{y:.2f}" if y >= 1 else f"{y:.3f}",
                    ha="center", va="bottom", fontsize=6.6, rotation=0)
    ax.set_yscale("log")
    ax.set_ylim(0.003, 1200)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=9)
    ax.set_ylabel("MdAPE on logical T-count (%, log scale)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.45, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper left")
    ax.set_title("Structure-only surrogates degrade sharply under cross-source transfer",
                 fontsize=9.5, pad=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    pdf = FIG / "fig0_protocol_overview.pdf"
    png = FIG / "fig0_protocol_overview.png"
    # Pin PDF metadata: matplotlib otherwise embeds a fresh CreationDate on each
    # run, which would make the SHA-256 reproducibility manifest drift.
    pinned = {"Creator": "QuantumAI-Bench", "Producer": "Matplotlib",
              "CreationDate": None, "Title": "Four-protocol T-count MdAPE overview"}
    fig.savefig(pdf, bbox_inches="tight", metadata=pinned)
    fig.savefig(png, dpi=300, bbox_inches="tight", metadata={"Software": "QuantumAI-Bench"})
    plt.close(fig)
    print("wrote", pdf)
    print("wrote", png)
    for p in PROTOCOLS:
        print(f"  {p:9s} " + "  ".join(f"{MODEL_LABELS[mo]}={vals[(p, mo)]:.4f}" for mo in MODELS))


if __name__ == "__main__":
    main()
