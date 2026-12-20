#!/usr/bin/env python3
"""Write the LaTeX material of the revision from the result files, so text and numbers cannot drift.

Inputs (any missing input is skipped and its macros are set to ``\\textbf{??}``):
  revision/results/sensitivity/summary_metrics.csv and four_slices_all_cases.csv
  revision/results/checks/checks_summary.json
  revision/results/eos/eos_summary.json

Outputs in revision/tex/:
  revision_numbers.tex     \\providecommand macros for every number quoted in the text
  table_rev_sensitivity.tex   longtable, one row per case
  table_rev_four_slices.tex   crossing pressures of the four clean natural-gas slices per case
  table_rev_eos.tex           real-gas and phase-stability summary
  si_revision_section.tex     new SI section that inputs the tables and the figure
and revision/figures/SI/Figure_S18_revision_sensitivity.{pdf,svg,png}.

Usage (from the repository root)::

    python revision/scripts/write_tex.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "revision" / "results"
TEX = ROOT / "revision" / "tex"
FIG = ROOT / "revision" / "figures" / "SI"
MISSING = r"\textbf{??}"
GROUP_ORDER = ["base", "economics", "plasticization", "adsorption", "membrane", "vacuum", "two_stage", "joint"]
GROUP_TITLE = {"base": "Baseline (v1.6.0 settings)", "economics": "Economics (R1.2)", "plasticization": "Plasticization (R1.3)",
               "adsorption": "Adsorption conservatism (R1.1, R3.4)", "membrane": "Membrane derating and thickness (R3.4)",
               "vacuum": "Sub-atmospheric permeate (R3.4)", "two_stage": "Two-stage portfolio (R3.3)", "joint": "Joint bounding cases"}
GROUP_MACRO = {"economics": "Econ", "plasticization": "Plast", "adsorption": "Ads", "membrane": "Mem",
               "vacuum": "Vac", "two_stage": "TwoStage", "joint": "Joint"}
FIELD_LABEL = {
    "electricity_price_usd_kwh": ("electricity", "USD/kWh"), "methane_value_usd_Nm3": ("CH$_4$ value", "USD/Nm$^3$"),
    "operating_hours_per_year": ("hours", "h/y"), "compressor_capital_recovery_factor": ("CRF (all)", "1/y"),
    "plasticization_onset_co2_bar": ("$p_0$", "bar"), "plasticization_selectivity_decay_per_bar": ("$k$", "1/bar"),
    "ads_working_capacity_utilization": ("usable capacity", ""), "ads_recovery_penalty_abs": ("recovery debit", ""),
    "selective_layer_thickness_um": ("thickness", "$\\mu$m"), "membrane_mixed_gas_permeance_factor": ("permeance factor", ""),
    "membrane_mixed_gas_selectivity_factor": ("selectivity factor", ""), "membrane_permeate_pressure_bar": ("permeate", "bar"),
    "membrane_two_stage_cap": ("two-stage cap", ""), "membrane_two_stage_pool": ("pool", ""),
}
SKIP_FIELDS = {"ads_capital_recovery_factor", "membrane_capital_recovery_factor"}


def esc(s: str) -> str:
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def fmt(v, nd=1, pct=False):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return MISSING
    if pct:
        return f"{100 * float(v):.{nd}f}"
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer() and nd == 0):
        return f"{int(v):,}".replace(",", "{,}")
    return f"{float(v):.{nd}f}"


def change_text(ov: dict) -> str:
    if not ov:
        return "none"
    parts = []
    for k, v in ov.items():
        if k in SKIP_FIELDS:
            continue
        lab, unit = FIELD_LABEL.get(k, (esc(k), ""))
        if k == "membrane_two_stage_cap" and int(v) >= 1000:
            val = "all"
        elif k == "membrane_two_stage_pool":
            val = "incl. one-stage failures" if v == "all" else "one-stage feasible"
        else:
            val = f"{v:g}" if isinstance(v, (int, float)) else esc(v)
        parts.append(f"{lab} {val}{(' ' + unit) if unit else ''}")
    return "; ".join(parts)


def macros(sm: pd.DataFrame | None, four: pd.DataFrame | None, chk: dict | None, eos: dict | None) -> str:
    m: dict[str, str] = {}
    if sm is not None and (sm.case == "base").any():
        b = sm.set_index("case").loc["base"]
        m.update({"RevBaseMutual": fmt(b.mutually_feasible, 0), "RevBaseAdsWins": fmt(b.ads_lower_cost, 0),
                  "RevBaseMemWins": fmt(b.mem_lower_cost, 0), "RevBaseMemPct": fmt(b.mem_win_fraction_mutual, 1, True),
                  "RevBaseAdsOnly": fmt(b.ads_only, 0), "RevBaseNearTies": fmt(b.near_ties, 0),
                  "RevBaseNearTiesAds": fmt(b.near_ties_ads_lower, 0), "RevBaseNearTiesMem": fmt(b.near_ties_mem_lower, 0),
                  "RevBaseMedianRegretPct": fmt(b.median_regret_mutual, 1, True),
                  "RevBaseCleanFour": fmt(b.get("clean_reentrant_of_four", np.nan), 0),
                  "RevBaseReproduced": "yes" if str(b.get("checks.passed", "")).lower() == "true" else "no"})
        rest = sm[sm.case != "base"]
        if len(rest):
            m["RevAllCases"] = fmt(len(rest), 0)
            m["RevAllMemPctMin"] = fmt(rest.mem_win_fraction_mutual.min(), 1, True)
            m["RevAllMemPctMax"] = fmt(rest.mem_win_fraction_mutual.max(), 1, True)
            if "clean_reentrant_of_four" in rest and rest.clean_reentrant_of_four.notna().any():
                m["RevAllCleanMin"] = fmt(rest.clean_reentrant_of_four.min(), 0)
                m["RevAllCleanMax"] = fmt(rest.clean_reentrant_of_four.max(), 0)
        for g, pre in GROUP_MACRO.items():
            z = sm[sm.group == g]
            if z.empty:
                continue
            m[f"Rev{pre}Cases"] = fmt(len(z), 0)
            m[f"Rev{pre}MemPctMin"] = fmt(z.mem_win_fraction_mutual.min(), 1, True)
            m[f"Rev{pre}MemPctMax"] = fmt(z.mem_win_fraction_mutual.max(), 1, True)
            m[f"Rev{pre}MutualMin"] = fmt(z.mutually_feasible.min(), 0)
            m[f"Rev{pre}MutualMax"] = fmt(z.mutually_feasible.max(), 0)
            if "clean_reentrant_of_four" in z:
                m[f"Rev{pre}CleanMin"] = fmt(z.clean_reentrant_of_four.min(), 0)
                m[f"Rev{pre}CleanMax"] = fmt(z.clean_reentrant_of_four.max(), 0)
        named = {"cap_all_pool_all": "CapAllPoolAll", "joint_ads_conservative": "JointAdsConservative",
                 "joint_mem_favourable": "JointMemFavourable", "joint_both": "JointBoth", "plast_k0": "PlastKZero",
                 "mem_noderate": "MemNoDerate", "vac_0.5": "VacHalfBar"}
        for c, key in named.items():
            if (sm.case == c).any():
                r = sm.set_index("case").loc[c]
                m[f"Rev{key}MemPct"] = fmt(r.mem_win_fraction_mutual, 1, True)
                m[f"Rev{key}Mutual"] = fmt(r.mutually_feasible, 0)
                m[f"Rev{key}Clean"] = fmt(r.get("clean_reentrant_of_four", np.nan), 0)
    if chk:
        d = chk.get("denominators_archived_atlas", {})
        m.update({"RevChkNearTies": fmt(d.get("near_ties"), 0), "RevChkNearTiesAds": fmt(d.get("near_ties_counted_as_ads"), 0),
                  "RevChkNearTiesMem": fmt(d.get("near_ties_counted_as_mem"), 0), "RevChkAdsOnly": fmt(d.get("ads_only"), 0)})
        c = chk.get("compression_symmetry", {})
        if c:
            m["RevChkCompMaxRelDiff"] = f"{max(c.get('ads_max_rel_diff', 0), c.get('mem_max_rel_diff', 0), c.get('capex_max_rel_diff', 0)):.1e}"
            m["RevChkCompBelowSource"] = fmt(c.get("pressure_below_source"), 0)
        al = chk.get("alias_invariance", {})
        if al:
            m["RevChkAliasInvariant"] = "yes" if al.get("costs_identical") and al.get("winners_identical") else "no"
        pr = chk.get("provenance", {})
        if pr and "pool" in pr:
            m.update({"RevProvPool": fmt(pr["pool"], 0), "RevProvSelIsRatio": fmt(pr["selectivity_equals_ratio"], 0),
                      "RevProvAboveRobNew": fmt(pr["above_robeson2008"], 0), "RevProvAboveRobOld": fmt(pr["above_robeson1991"], 0)})
    if eos:
        m.update({"RevEosKij": f"{eos['kij']:g}", "RevEosStates": fmt(eos["feed_product_states"], 0),
                  "RevEosUnstable": fmt(eos["feed_product_unstable"], 0), "RevEosZmin": f"{eos['feed_Z_min']:.2f}",
                  "RevEosZmax": f"{eos['feed_Z_max']:.2f}", "RevEosPhiCOtwoMin": f"{eos['phi_co2_min']:.2f}",
                  "RevEosPhiCHfourMin": f"{eos['phi_ch4_min']:.2f}",
                  "RevEosStageTwoMaxP": f"{eos.get('max_stage2_feed_pressure_bar', float('nan')):.0f}"})
        if eos.get("Z_rel_diff_vs_coolprop_max_abs") is not None:
            m["RevEosZdevPct"] = f"{100 * eos['Z_rel_diff_vs_coolprop_max_abs']:.1f}"
        if eos.get("compression_work_rel_diff_range"):
            lo, hi = eos["compression_work_rel_diff_range"]
            m["RevEosWorkDevMinPct"] = f"{100 * lo:.1f}"
            m["RevEosWorkDevMaxPct"] = f"{100 * hi:.1f}"
        if eos.get("map_unstable_min_y_co2") is not None:
            m["RevEosUnstableMinY"] = f"{eos['map_unstable_min_y_co2']:.2f}"
            m["RevEosUnstableMinP"] = f"{eos['map_unstable_min_P_bar']:.0f}"
    lines = ["% Generated by revision/scripts/write_tex.py from revision/results. Do not edit by hand."]
    lines += [f"\\providecommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    return "\n".join(lines) + "\n"


def table_sensitivity(sm: pd.DataFrame) -> str:
    sm = sm.copy()
    sm["g"] = sm.group.map({g: i for i, g in enumerate(GROUP_ORDER)}).fillna(99)
    out = [r"{\small", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{longtable}{@{}p{3.2cm}p{4.6cm}rrrrrr@{}}",
           r"\caption{Revision sensitivity cases on the 864-scenario grid. Every case re-optimizes material, size and "
           r"architecture of both technologies; the material shortlists and grid are those of the baseline. Mutual: "
           r"scenarios where both technologies are feasible. \mem\ share: membrane lower-cost fraction of the mutual "
           r"scenarios. Ties: regret below 5\%, counted inside the \ads/\mem\ split. Clean: clean "
           r"\ads$\rightarrow$\mem$\rightarrow$\ads\ re-entry among the four natural-gas slices of Table~S11.}"
           r"\label{tab:rev-sensitivity}\\", r"\toprule",
           r"Case & Change & Mutual & \ads & \mem & \mem\ share (\%) & Ties & Clean \\", r"\midrule", r"\endfirsthead",
           r"\toprule", r"Case & Change & Mutual & \ads & \mem & \mem\ share (\%) & Ties & Clean \\", r"\midrule", r"\endhead"]
    for g, z in sm.sort_values(["g", "case"]).groupby("g", sort=True):
        out.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{GROUP_TITLE.get(z.group.iloc[0], esc(z.group.iloc[0]))}}}}}\\")
        for _, r in z.iterrows():
            ov = json.loads(r.overrides) if isinstance(r.overrides, str) else {}
            clean = fmt(r.get("clean_reentrant_of_four", np.nan), 0) if pd.notna(r.get("clean_reentrant_of_four", np.nan)) else "--"
            out.append(f"{esc(r.case)} & {change_text(ov)} & {fmt(r.mutually_feasible, 0)} & {fmt(r.ads_lower_cost, 0)} & "
                       f"{fmt(r.mem_lower_cost, 0)} & {fmt(r.mem_win_fraction_mutual, 1, True)} & {fmt(r.near_ties, 0)} & {clean} \\\\")
    out += [r"\bottomrule", r"\end{longtable}", "}"]
    return "\n".join(out) + "\n"


def table_four(four: pd.DataFrame, sm: pd.DataFrame | None) -> str:
    cols = [(0.02, 0.13), (0.04, 0.16), (0.04, 0.17), (0.04, 0.18)]
    head = " & ".join(f"({int(100 * s)}\\%, {int(round(100 * y))}\\%)" for s, y in cols)
    out = [r"{\small", r"\begin{longtable}{@{}lllll@{}}",
           r"\caption{Crossing pressures (bar) of the four clean natural-gas slices (product \coTwo\ limit, feed \coTwo\ "
           r"fraction). Two values: \ads$\rightarrow$\mem\ and \mem$\rightarrow$\ads\ crossings of a clean re-entry; "
           r"one value: a single crossing; sequence otherwise. Pressure resolution and refinement as in the baseline.}"
           r"\label{tab:rev-four-slices}\\", r"\toprule", f"Case & {head} \\\\", r"\midrule", r"\endfirsthead",
           r"\toprule", f"Case & {head} \\\\", r"\midrule", r"\endhead"]
    order = list(sm.sort_values(["group", "case"]).case) if sm is not None else sorted(four.case.unique())
    if "base" in order:
        order.remove("base")
        order = ["base"] + order
    for c in order:
        z = four[four.case == c]
        if z.empty:
            continue
        cells = []
        for s, y in cols:
            r = z[np.isclose(z.product_co2_max, s) & np.isclose(z.feed_co2_fraction, y)]
            if r.empty:
                cells.append("--")
                continue
            r = r.iloc[0]
            if r.n_crossings >= 2:
                cells.append(f"{r.crossing_1_bar:.1f}/{r.crossing_2_bar:.1f}" + ("" if r.clean_reentry else "*"))
            elif r.n_crossings == 1:
                cells.append(f"{r.crossing_1_bar:.1f}")
            else:
                cells.append(esc(str(r.selection_sequence)).replace("→", r"$\rightarrow$") or "--")
        out.append(f"{esc(c)} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\multicolumn{5}{@{}p{0.95\textwidth}@{}}{\footnotesize * two crossings without a clean "
            r"\ads$\rightarrow$\mem$\rightarrow$\ads\ sequence.}\\", r"\end{longtable}", "}"]
    return "\n".join(out) + "\n"


def table_eos(eos: dict) -> str:
    rows = [("States tested (feed and product)", fmt(eos["feed_product_states"], 0)),
            ("Unstable (two-phase) feed or product states", fmt(eos["feed_product_unstable"], 0)),
            ("Compressibility factor $Z$, range", f"{eos['feed_Z_min']:.2f}--{eos['feed_Z_max']:.2f}"),
            (r"Lowest $\varphi_{\mathrm{CO_2}}$, $\varphi_{\mathrm{CH_4}}$", f"{eos['phi_co2_min']:.2f}, {eos['phi_ch4_min']:.2f}")]
    if eos.get("Z_rel_diff_vs_coolprop_max_abs") is not None:
        rows.append(("Largest $|\\Delta Z|/Z$, PR vs. multiparameter reference", f"{100 * eos['Z_rel_diff_vs_coolprop_max_abs']:.1f}\\%"))
    if eos.get("compression_work_rel_diff_range"):
        lo, hi = eos["compression_work_rel_diff_range"]
        rows.append(("Feed compression work, real gas vs. ideal gas", f"{100 * lo:.1f} to {100 * hi:.1f}\\%"))
    if eos.get("map_unstable_min_y_co2") is not None:
        rows.append(("Two-phase region at 298.15 K (PR map)", f"$y_{{\\mathrm{{CO_2}}}}\\geq{eos['map_unstable_min_y_co2']:.2f}$, $P\\geq{eos['map_unstable_min_P_bar']:.0f}$ bar"))
    rows.append(("Highest second-stage feed pressure", f"{eos.get('max_stage2_feed_pressure_bar', float('nan')):.0f} bar"))
    out = [r"\begin{table}[htbp]", r"\centering\small",
           rf"\caption{{Real-gas diagnostics at 298.15 K, Peng--Robinson with $k_{{ij}}={eos['kij']:g}$; phase stability by "
           r"tangent-plane distance.}\label{tab:rev-eos}", r"\begin{tabular}{@{}lr@{}}", r"\toprule", r"Quantity & Value \\", r"\midrule"]
    out += [f"{a} & {b} \\\\" for a, b in rows]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def figure(sm: pd.DataFrame) -> None:
    sm = sm.copy()
    sm["g"] = sm.group.map({g: i for i, g in enumerate(GROUP_ORDER)}).fillna(99)
    sm = sm.sort_values(["g", "case"], ascending=[False, False])
    base = sm[sm.case == "base"]
    fig, axs = plt.subplots(1, 2, figsize=(16.5 / 2.54, max(3.0, 0.16 * len(sm) + 0.8)), sharey=True,
                            gridspec_kw={"width_ratios": [3, 1.3]}, layout="constrained")
    y = np.arange(len(sm))
    axs[0].barh(y, 100 * sm.mem_win_fraction_mutual, color="#C2410C", height=0.7)
    if len(base):
        axs[0].axvline(100 * float(base.mem_win_fraction_mutual.iloc[0]), color="#172033", linestyle="--", linewidth=0.9)
    axs[0].set_yticks(y, sm.case.tolist(), fontsize=7)
    axs[0].set_xlabel("Membrane lower-cost share of mutual cases (%)", fontsize=9)
    if "clean_reentrant_of_four" in sm:
        axs[1].barh(y, sm.clean_reentrant_of_four.fillna(0), color="#0F766E", height=0.7)
    axs[1].set_xlim(0, 4.2)
    axs[1].set_xticks(range(5))
    axs[1].set_xlabel("Clean re-entry slices (of 4)", fontsize=9)
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"Figure_S18_revision_sensitivity.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


MAIN_TEXT_MACROS = ["RevChkNearTiesAds", "RevChkNearTiesMem", "RevAllCases", "RevAllMemPctMin", "RevAllMemPctMax",
                    "RevAllCleanMin", "RevAllCleanMax", "RevBaseMemPct"]

SECTION = r"""% Generated by revision/scripts/write_tex.py. Prose is a draft for Shayan's edit; numbers are macros.
\section{Revision analyses: model assumptions, portfolio and real-gas checks}
\label{sec:rev}

All cases below reuse the baseline material shortlists (300 adsorbents, 220 polymers) and the 864-scenario grid, change
the named assumptions, re-solve the membrane modules where membrane physics changes, and re-optimize material, equipment
size and membrane architecture of both technologies in every scenario. The baseline case recomputed with the maintained
code reproduces the archived atlas (reproduced: \RevBaseReproduced). Crossing pressures are refined as in the baseline on
the natural-gas slices with feed \coTwo\ fraction 0.13--0.18. The cases were fixed before they were run
(Table~\ref{tab:rev-sensitivity}; Fig.~\ref{fig:rev-sensitivity}; Table~\ref{tab:rev-four-slices}).

\subsection{Denominators and near ties}
Of the 864 scenarios, \RevChkAdsOnly\ are adsorption-only and are not counted as adsorption cost wins. The
\RevChkNearTies\ near ties (regret below 5\%) are inside the paired split: \RevChkNearTiesAds\ are counted as adsorption
and \RevChkNearTiesMem\ as membrane lower-cost cases.

\subsection{Economic parameters}
Across electricity prices of 0.052--0.108 USD kWh$^{-1}$, methane values of 0.18--0.42 USD Nm$^{-3}$, 6000--8760 h
y$^{-1}$ and capital recovery factors of 0.08--0.16 y$^{-1}$ (\RevEconCases\ cases), the membrane lower-cost share of the
mutually feasible cases ranges from \RevEconMemPctMin\ to \RevEconMemPctMax\% (baseline \RevBaseMemPct\%), and
\RevEconCleanMin--\RevEconCleanMax\ of the four clean re-entry slices persist.
% VERIFY: cite the source, region and date of each price range (Shayan/Mehrdad).

\subsection{Plasticization}
With onset pressures of 5--20 bar and decay coefficients of 0--0.024 bar$^{-1}$ (\RevPlastCases\ cases), the membrane share
ranges from \RevPlastMemPctMin\ to \RevPlastMemPctMax\% and \RevPlastCleanMin--\RevPlastCleanMax\ clean slices persist.
Without the correction ($k=0$) the share is \RevPlastKZeroMemPct\% with \RevPlastKZeroClean\ clean slices.

\subsection{Conservatism of the two branches}
An absolute methane-recovery debit of 0.005--0.05 on the adsorption proxy and usable-capacity fractions of 0.574--0.826
(\RevAdsCases\ cases) give a membrane share of \RevAdsMemPctMin--\RevAdsMemPctMax\% and \RevAdsMutualMin--\RevAdsMutualMax\
mutually feasible scenarios; a debit lowers methane product, raises methane-loss cost and can make an adsorbent infeasible
for the recovery target. On the membrane side, thickness of 0.14--0.26 $\mu$m and permeance and selectivity factors from
the S15 ranges up to 1 (no derating) give \RevMemMemPctMin--\RevMemMemPctMax\%. A sub-atmospheric permeate of 0.75--0.25
bar, charged with vacuum-pump work and capital, gives \RevVacMemPctMin--\RevVacMemPctMax\%. With conservative adsorption and
favourable membrane assumptions together, the membrane share is \RevJointBothMemPct\% with \RevJointBothClean\ clean slices.
The debit range is diagnostic: it brackets, but does not replace, a cyclic model of void-gas blowdown.

\subsection{Two-stage portfolio}
Raising the two-stage portfolio from six polymers per duty to 12, 24, 60 and all 220, and finally passing every polymer to
the recycle calculation including those that fail in one stage, gives a membrane share of
\RevTwoStageMemPctMin--\RevTwoStageMemPctMax\%; with every polymer it is \RevCapAllPoolAllMemPct\% with \RevCapAllPoolAllClean\
clean slices.

\subsection{Real-gas behaviour}
\input{revision/table_rev_eos.tex}
Peng--Robinson with $k_{ij}=\RevEosKij$ gives $Z=\RevEosZmin$--\RevEosZmax\ for the feed and product states of the grid;
none of the \RevEosStates\ states is unstable. At 298.15 K the two-phase region requires $y_{\mathrm{CO_2}}\geq
\RevEosUnstableMinY$ and $P\geq\RevEosUnstableMinP$ bar, outside the grid and above the highest second-stage feed pressure of
\RevEosStageTwoMaxP\ bar. Real-gas feed compression work differs from the ideal-gas value by \RevEosWorkDevMinPct\ to
\RevEosWorkDevMaxPct\%, and is charged identically to both technologies.
% VERIFY: k_ij source; fugacity-based transport not yet propagated into the module model.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.94\textwidth]{figures/SI/Figure_S18_revision_sensitivity.pdf}
\caption{Membrane lower-cost share of the mutually feasible scenarios (left) and number of the four clean natural-gas
re-entry slices that persist (right) in each revision case. Dashed line: baseline.}
\label{fig:rev-sensitivity}
\end{figure}

\input{revision/table_rev_sensitivity.tex}
\input{revision/table_rev_four_slices.tex}
\FloatBarrier
"""


def main() -> int:
    TEX.mkdir(parents=True, exist_ok=True)
    smp = RES / "sensitivity" / "summary_metrics.csv"
    sm = pd.read_csv(smp) if smp.exists() else None
    fp = RES / "sensitivity" / "four_slices_all_cases.csv"
    four = pd.read_csv(fp) if fp.exists() else None
    cp = RES / "checks" / "checks_summary.json"
    chk = json.loads(cp.read_text()) if cp.exists() else None
    ep = RES / "eos" / "eos_summary.json"
    eos = json.loads(ep.read_text()) if ep.exists() else None
    (TEX / "revision_numbers.tex").write_text(macros(sm, four, chk, eos), encoding="utf-8")
    if sm is not None:
        (TEX / "table_rev_sensitivity.tex").write_text(table_sensitivity(sm), encoding="utf-8")
        figure(sm)
    if four is not None:
        (TEX / "table_rev_four_slices.tex").write_text(table_four(four, sm), encoding="utf-8")
    if eos is not None:
        (TEX / "table_rev_eos.tex").write_text(table_eos(eos), encoding="utf-8")
    (TEX / "si_revision_section.tex").write_text(SECTION, encoding="utf-8")
    # Every macro used in the section must be defined, or the PDF shows ?? in bold.
    import re
    used = set(re.findall(r"\\(Rev[A-Za-z]+)", SECTION)) | set(MAIN_TEXT_MACROS)
    defined = set(re.findall(r"providecommand\{\\(Rev[A-Za-z]+)\}", (TEX / "revision_numbers.tex").read_text()))
    missing = sorted(used - defined)
    with (TEX / "revision_numbers.tex").open("a", encoding="utf-8") as f:
        for k in missing:
            f.write(f"\\providecommand{{\\{k}}}{{{MISSING}}}\n")
    print(f"wrote {TEX}; macros not yet available (shown as ?? in the PDF): {', '.join(missing) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
