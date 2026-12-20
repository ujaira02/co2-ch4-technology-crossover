#!/usr/bin/env python3
"""Redraw SI Figures S1, S3 and S9 from the archived panel source data (R1.13, R1.15).

The data are read unchanged from ``source_data/Figure_S0{1,3,9}_A.csv``; only the layout changes:
the figures are sized for the printed SI width (16.5 cm), use 9-10 pt text at that size, spell
out variable names with subscripted CO2/CH4, keep long tick labels inside the canvas and drop the
in-figure titles (the LaTeX captions carry them). Output goes to ``revision/figures/SI`` with the
file names used by supporting_information.tex.

Usage (from the repository root)::

    python revision/scripts/redraw_si_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "source_data"
OUT = ROOT / "revision" / "figures" / "SI"
WIDTH_IN = 16.5 / 2.54
ADS, MEM, GREY, DARK = "#0F766E", "#C2410C", "#94A3B8", "#172033"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.labelsize": 10, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": DARK,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none",
})

FILE_LABELS = {
    "overall_process.csv": "ARC-MOF overall process (overall_process.csv)",
    "methane_purification_ch4.csv": "Methane purification, CH$_4$ uptake",
    "methane_purification_co2.csv": "Methane purification, CO$_2$ uptake",
    "landfill_ch4.csv": "Landfill gas, CH$_4$ uptake",
    "landfill_co2.csv": "Landfill gas, CO$_2$ uptake",
    "geometric_properties.csv": "ARC-MOF geometric properties",
    "clean_data.csv": "ARC-MOF clean_data.csv",
    "co2_ch4_selectivity_data.csv": "Polymer CO$_2$/CH$_4$ selectivity",
    "CO2_permeability_data.csv": "Polymer CO$_2$ permeability",
    "CH4_permeability_data.csv": "Polymer CH$_4$ permeability",
}
FEATURE_LABELS = {
    "feed_co2_fraction": "Feed CO$_2$ mole fraction",
    "product_co2_max": "Product CO$_2$ limit",
    "methane_recovery_target": "CH$_4$ recovery target",
    "log_feed_pressure": "log$_{10}$ process pressure",
    "log_source_pressure": "log$_{10}$ source pressure",
    "log_feed_flow": "log$_{10}$ feed flow",
    "log_compression_ratio": "log$_{10}$ compression ratio",
}


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def fig_s1() -> None:
    d = pd.read_csv(SRC / "Figure_S01_A.csv").sort_values("missing_pct")
    lab = [FILE_LABELS.get(f, f) for f in d.file]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.6), layout="constrained")
    ax.barh(lab, d.missing_pct, color=GREY, height=0.65)
    for y, v in enumerate(d.missing_pct):
        ax.text(v + 0.05, y, f"{v:.2f}", va="center", fontsize=8.5, color=DARK)
    ax.set_xlabel("Mean missing values per column (%)")
    ax.set_xlim(0, max(1.0, d.missing_pct.max() * 1.15))
    ax.grid(axis="y", visible=False)
    save(fig, "Figure_S01_input_completeness")


def fig_s3() -> None:
    d = pd.read_csv(SRC / "Figure_S03_A.csv")
    alias = d["alias"].astype(str).tolist()
    cum = 100 * d["cumulative_fraction"].astype(float)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.4), layout="constrained")
    ax.bar(alias, 100 * d["scenario_count"] / d["scenario_count"].sum(), color=MEM, alpha=0.35, width=0.6,
           label="Share of membrane selections")
    ax.plot(alias, cum, "-o", color=MEM, linewidth=2.0, markersize=5, label="Cumulative share")
    ax.axhline(cum.iloc[1], color=GREY, linestyle="--", linewidth=1)
    ax.text(len(alias) - 1, cum.iloc[1] - 7, f"P1 + P2 = {cum.iloc[1]:.1f}%", ha="right", fontsize=9, color=DARK)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Process-selected polymer (rank order)")
    ax.set_ylabel("Optimized membrane selections (%)")
    ax.legend(frameon=False, loc="center right", fontsize=9)
    ax.grid(axis="x", visible=False)
    save(fig, "Figure_S03_membrane_winner_concentration")


def fig_s9() -> None:
    d = pd.read_csv(SRC / "Figure_S09_A.csv").sort_values("coefficient_scaled")
    lab = [FEATURE_LABELS.get(f, f.replace("_", " ")) for f in d.feature]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.4), layout="constrained")
    ax.barh(lab, d.coefficient_scaled, color=[MEM if v > 0 else ADS for v in d.coefficient_scaled], height=0.65)
    ax.axvline(0, color=DARK, linewidth=0.9)
    ax.set_xlabel("Standardized logistic-regression coefficient\n(positive favours membrane, negative adsorption)")
    ax.grid(axis="y", visible=False)
    save(fig, "Figure_S09_boundary_drivers")


def main() -> int:
    fig_s1()
    fig_s3()
    fig_s9()
    print(f"wrote Figures S1, S3 and S9 to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
