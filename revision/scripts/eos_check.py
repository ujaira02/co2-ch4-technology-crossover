#!/usr/bin/env python3
"""Real-gas diagnostics for the CO2/CH4 states of the screening grid (R3.5).

Peng-Robinson (1976) with the van der Waals one-fluid mixing rule and a binary interaction
parameter k_ij gives the compressibility factor Z and the fugacity coefficients of CO2 and CH4.
Phase stability is tested with the tangent-plane distance (Michelsen 1982) from vapour-like and
liquid-like trial phases. Where CoolProp is installed, Z of the same states is compared with
CoolProp's multiparameter mixture model (GERG-2008 type departure functions) as an independent
reference, and real-gas isentropic compression work is compared with the ideal-gas expression
used in the pipeline.

States written:
- every unique feed state of the 864-scenario grid (T, P, y_CO2);
- the product (retentate) states at the product CO2 limits;
- a T = 298.15 K map over y_CO2 = 0.01-0.99 and P = 1-80 bar, which covers the CO2-rich
  second-stage feed of the recycle architecture (60 % of feed pressure), whose composition is not
  stored by the pipeline.

Usage (from the repository root)::

    python revision/scripts/eos_check.py --grid <RUN>/results_P08/tables/scenario_grid.csv \
        --out revision/results/eos --kij 0.09
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

R = 8.314462618
# Critical constants and acentric factors (Poling, Prausnitz and O'Connell, 5th ed.).
TC = np.array([304.13, 190.56])     # K: CO2, CH4
PC = np.array([73.77e5, 45.99e5])   # Pa
OMEGA = np.array([0.225, 0.011])
COOLPROP_NAMES = ("CO2", "Methane")


def pr_params(T: float, kij: float):
    kappa = 0.37464 + 1.54226 * OMEGA - 0.26992 * OMEGA ** 2
    alpha = (1 + kappa * (1 - np.sqrt(T / TC))) ** 2
    a = 0.45724 * R ** 2 * TC ** 2 / PC * alpha
    b = 0.07780 * R * TC / PC
    k = np.array([[0.0, kij], [kij, 0.0]])
    aij = np.sqrt(np.outer(a, a)) * (1 - k)
    return aij, b


def z_roots(T: float, P: float, x: np.ndarray, kij: float):
    aij, b = pr_params(T, kij)
    am = float(x @ aij @ x)
    bm = float(x @ b)
    A = am * P / (R * T) ** 2
    B = bm * P / (R * T)
    c = [1.0, -(1 - B), A - 3 * B ** 2 - 2 * B, -(A * B - B ** 2 - B ** 3)]
    r = np.roots(c)
    r = np.sort(r[np.abs(r.imag) < 1e-10].real)
    r = r[r > B]
    return r, aij, b, am, bm, A, B


def ln_phi(T: float, P: float, x: np.ndarray, kij: float, root: str = "min_g"):
    """ln fugacity coefficients; root 'vap', 'liq' or 'min_g' (lowest Gibbs energy)."""
    r, aij, b, am, bm, A, B = z_roots(T, P, x, kij)

    def lp(Z):
        s2 = math.sqrt(2.0)
        term = (2 * (aij @ x) / am - b / bm)
        return (b / bm * (Z - 1) - math.log(Z - B)
                - A / (2 * s2 * B) * term * math.log((Z + (1 + s2) * B) / (Z + (1 - s2) * B)))

    if len(r) == 1 or root == "vap":
        Z = r[-1]
    elif root == "liq":
        Z = r[0]
    else:
        cands = [(float(x @ lp(Z)), Z) for Z in (r[0], r[-1])]
        Z = min(cands)[1]
    return lp(Z), float(Z), int(len(r))


def stability(T: float, P: float, z: np.ndarray, kij: float, n: int = 199) -> float:
    """Minimum tangent-plane distance (Michelsen 1982) of the feed z.

    For a binary the trial composition is one-dimensional, so the TPD is scanned on a dense grid
    of trial CO2 fractions, with every real root of the cubic at each trial composition. A
    negative minimum means the single phase is not stable and a second phase would form.
    """
    lpz, _, _ = ln_phi(T, P, z, kij)
    d = np.log(z) + lpz
    best = np.inf
    for w1 in np.linspace(1e-4, 1 - 1e-4, n):
        w = np.array([w1, 1 - w1])
        r, *_ = z_roots(T, P, w, kij)
        for root in (("vap", "liq") if len(r) > 1 else ("vap",)):
            lpw, _, _ = ln_phi(T, P, w, kij, root=root)
            best = min(best, float(w @ (np.log(w) + lpw - d)))
    return best


def ideal_work_kwh_per_mol(P1, P2, T, k=1.30, eta=0.75):
    if P2 <= P1:
        return 0.0
    return (k / (k - 1)) * R * T / eta * ((P2 / P1) ** ((k - 1) / k) - 1) / 3.6e6


def coolprop_state(y: float, T: float, P_bar: float):
    try:
        import CoolProp.CoolProp as CP
    except Exception:
        return None
    try:
        st = CP.AbstractState("HEOS", "&".join(COOLPROP_NAMES))
        st.set_mole_fractions([y, 1 - y])
        st.update(CP.PT_INPUTS, P_bar * 1e5, T)
        return {"Z": st.compressibility_factor(), "h": st.hmolar(), "s": st.smolar(), "state": st}
    except Exception:
        return None


def coolprop_isentropic_work(y: float, T: float, P1: float, P2: float, eta: float = 0.75):
    try:
        import CoolProp.CoolProp as CP
        st = CP.AbstractState("HEOS", "&".join(COOLPROP_NAMES))
        st.set_mole_fractions([y, 1 - y])
        st.update(CP.PT_INPUTS, P1 * 1e5, T)
        h1, s1 = st.hmolar(), st.smolar()
        st.update(CP.PSmolar_INPUTS, P2 * 1e5, s1)
        return (st.hmolar() - h1) / eta / 3.6e6
    except Exception:
        return math.nan


def state_row(kind: str, T: float, P: float, y: float, kij: float, cp: bool) -> dict:
    z = np.array([y, 1 - y])
    lp, Z, nroot = ln_phi(T, P * 1e5, z, kij)
    tpd = stability(T, P * 1e5, z, kij)
    row = {"state": kind, "T_K": T, "P_bar": P, "y_co2": y, "kij": kij, "Z_PR": Z, "n_real_roots": nroot,
           "phi_co2": math.exp(lp[0]), "phi_ch4": math.exp(lp[1]),
           "f_co2_bar": y * P * math.exp(lp[0]), "f_ch4_bar": (1 - y) * P * math.exp(lp[1]),
           "tpd_min": tpd, "stable_single_phase": bool(tpd > -1e-8), "dense_liquid_like": bool(Z < 0.3)}
    if cp:
        s = coolprop_state(y, T, P)
        row["Z_CoolProp"] = s["Z"] if s else math.nan
        row["Z_rel_diff"] = (Z - row["Z_CoolProp"]) / row["Z_CoolProp"] if s else math.nan
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True, help="scenario_grid.csv of the baseline run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kij", type=float, default=0.09, help="PR binary interaction parameter CO2-CH4 (to be approved)")
    ap.add_argument("--kij-alt", type=float, nargs="*", default=[0.0, 0.12])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import CoolProp  # noqa: F401
        cp = True
    except Exception:
        cp = False
    g = pd.read_csv(a.grid)
    T = 298.15
    rows = []
    for (P, y) in g[["feed_pressure_bar", "feed_co2_fraction"]].drop_duplicates().itertuples(index=False):
        rows.append(state_row("feed", T, float(P), float(y), a.kij, cp))
    for (P, s) in g[["feed_pressure_bar", "product_co2_max"]].drop_duplicates().itertuples(index=False):
        rows.append(state_row("product", T, float(P), float(s), a.kij, cp))
    src = g[["source_pressure_bar", "feed_pressure_bar", "feed_co2_fraction"]].drop_duplicates()
    for r in src.itertuples(index=False):
        if r.feed_pressure_bar > r.source_pressure_bar:
            w_id = ideal_work_kwh_per_mol(r.source_pressure_bar, r.feed_pressure_bar, T)
            w_rg = coolprop_isentropic_work(float(r.feed_co2_fraction), T, r.source_pressure_bar, r.feed_pressure_bar) if cp else math.nan
            rows.append({"state": "feed_compression", "T_K": T, "P_bar": r.feed_pressure_bar, "y_co2": r.feed_co2_fraction,
                         "P_in_bar": r.source_pressure_bar, "work_ideal_kwh_per_kmol": 1e3 * w_id,
                         "work_real_gas_kwh_per_kmol": 1e3 * w_rg,
                         "work_rel_diff": (w_rg - w_id) / w_id if np.isfinite(w_rg) else math.nan})
    states = pd.DataFrame(rows)
    states.to_csv(out / "eos_states.csv", index=False)
    mp = []
    for P in [1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 48, 50, 55, 60, 65, 70, 75, 80]:
        for y in np.round(np.linspace(0.01, 0.99, 50), 4):
            for k in [a.kij] + list(a.kij_alt):
                mp.append(state_row("map", T, float(P), float(y), k, cp and k == a.kij))
    m = pd.DataFrame(mp)
    m.to_csv(out / "eos_map_298K.csv", index=False)
    f = states[states.state.isin(["feed", "product"])]
    un = m[~m.stable_single_phase.astype(bool)]
    summ = {
        "kij": a.kij, "coolprop_reference": cp,
        "feed_product_states": int(len(f)),
        "feed_product_unstable": int((~f.stable_single_phase.astype(bool)).sum()),
        "feed_Z_min": float(f.Z_PR.min()), "feed_Z_max": float(f.Z_PR.max()),
        "phi_co2_min": float(f.phi_co2.min()), "phi_ch4_min": float(f.phi_ch4.min()),
        "Z_rel_diff_vs_coolprop_max_abs": float(f.Z_rel_diff.abs().max()) if cp else None,
        "map_unstable_points": {str(k): int(((m.kij == k) & ~m.stable_single_phase.astype(bool)).sum()) for k in m.kij.unique()},
        "map_unstable_min_y_co2": float(un.y_co2.min()) if len(un) else None,
        "map_unstable_min_P_bar": float(un.P_bar.min()) if len(un) else None,
        "compression_work_rel_diff_range": [float(states.work_rel_diff.min()), float(states.work_rel_diff.max())] if cp else None,
    }
    env = []
    if cp:
        import CoolProp.CoolProp as CP
        for y in (0.90, 0.92, 0.93, 0.95, 0.97, 0.99, 0.999):
            st = CP.AbstractState("HEOS", "&".join(COOLPROP_NAMES))
            st.set_mole_fractions([y, 1 - y])
            rec = {"y_co2": y}
            for q, lab in ((0, "bubble_bar"), (1, "dew_bar")):
                try:
                    st.update(CP.QT_INPUTS, q, T)
                    rec[lab] = round(st.p() / 1e5, 2)
                except Exception:
                    rec[lab] = None
            env.append(rec)
    summ["coolprop_two_phase_envelope_298K"] = env
    summ["max_stage2_feed_pressure_bar"] = float(0.60 * g.feed_pressure_bar.max())
    (out / "eos_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
