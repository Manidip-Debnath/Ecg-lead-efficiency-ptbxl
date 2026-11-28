#!/usr/bin/env python3
"""Rebuild the README figures from the CSV files in results/ (no GPU or dataset needed).

    python scripts/make_figures.py          # writes assets/*.png
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "assets"
GOLD, DARK, GREY = "#887149", "#111111", "#A39B86"
LEADS = [12, 6, 3, 2, 1]
COLS = [f"leads_{n}" for n in LEADS]
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})


def auroc():
    df = pd.read_csv(RES / "macro_auroc_by_model_and_leads.csv").set_index("model").drop("Prior only")
    style = {"1D CNN": (GOLD, 2.4), "ResNet1D": (DARK, 2.4)}
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for name, row in df.iterrows():
        c, lw = style.get(name, (GREY, 1.4))
        ax.plot(range(5), row[COLS].values, marker="o", ms=4, color=c, lw=lw, label=name,
                ls="-" if name in style else "--")
    ax.set_xticks(range(5), [str(n) for n in LEADS]); ax.set_xlabel("Number of leads")
    ax.set_ylabel("Test macro AUROC"); ax.legend(fontsize=7, ncol=2, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "fig_auroc.png"); plt.close(fig)


def per_class():
    df = pd.read_csv(RES / "per_class_auroc_resnet1d.csv").set_index("class")
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for name, row in df.iterrows():
        ax.plot(range(5), row[COLS].values, marker="o", ms=4, label=f"{name} (-{row['leads_12'] - row['leads_1']:.3f})")
    ax.set_xticks(range(5), [str(n) for n in LEADS]); ax.set_xlabel("Number of leads")
    ax.set_ylabel("Test AUROC (ResNet1D)"); ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "fig_class.png"); plt.close(fig)


def calibration():
    df = pd.read_csv(RES / "calibration_ece.csv")
    fig, ax = plt.subplots(figsize=(5, 3.2)); w = .38
    ax.bar([i - w / 2 for i in range(5)], df.ece_raw, w, color=GREY, label="raw")
    ax.bar([i + w / 2 for i in range(5)], df.ece_recalibrated, w, color=GOLD, label="Platt / isotonic")
    ax.axhline(.05, color="k", ls=":", lw=.8)
    ax.set_xticks(range(5), df.leads.astype(str)); ax.set_xlabel("Number of leads"); ax.set_ylabel("ECE (test)")
    ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(OUT / "fig_ece.png"); plt.close(fig)


def noise():
    df = pd.read_csv(RES / "noise_auroc_loss_5db.csv")
    fig, ax = plt.subplots(figsize=(5, 3.2)); y = range(len(df))
    ax.barh([i + .2 for i in y], df.noise_after_bandpass_worst_case, .38, color="#B5483A", label="noise after band-pass (worst case)")
    ax.barh([i - .2 for i in y], df.noise_before_bandpass_deployed, .38, color=GOLD, label="noise before band-pass (as deployed)")
    ax.set_yticks(list(y), df.model); ax.invert_yaxis(); ax.set_xlabel("AUROC lost at 5 dB SNR")
    ax.legend(fontsize=7, frameon=False, loc="lower right"); fig.tight_layout(); fig.savefig(OUT / "fig_noise.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (auroc, per_class, calibration, noise):
        f(); print("wrote", f.__name__)
