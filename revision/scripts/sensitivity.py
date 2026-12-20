#!/usr/bin/env python3
"""Revision sensitivity runs on the frozen v1.6.0 material shortlists and scenario grid.

Each case changes named TechAssumptions fields, re-solves the membrane module cache when a
membrane-physics field changes, re-optimises both technology envelopes over the full 864-scenario
grid (every candidate is re-costed, not only the old winners) and, optionally, re-runs the
adaptive pressure refinement on the clean natural-gas slices. The material shortlists (300 MOFs,
220 polymers) and the scenario grid are read from a completed baseline run and are not changed.

The case list is fixed in CASES below so that it is declared before any result is seen.

Usage (from the repository root)::

    python revision/scripts/sensitivity.py --baseline <RUN>/results_P08 --out revision/results/sensitivity \
        --cases base --boundary four
    python revision/scripts/sensitivity.py --baseline <RUN>/results_P08 --out revision/results/sensitivity \
        --cases all --boundary four --workers 4

``base`` must run first: it recomputes the archived atlas with the maintained script and stops the
run if the two disagree.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "project08_co2_ch4_adsorption_membrane_crossover.py"
SEED = 20260908

# --------------------------------------------------------------------------------------------
# Predeclared cases. Values are trial grids for discussion (execution manual WP4-WP7); they are
# not literature-validated material properties.
# --------------------------------------------------------------------------------------------
CASES: dict[str, dict] = {"base": {}}
GROUPS: dict[str, str] = {"base": "base"}


def _add(group: str, name: str, **ov) -> None:
    CASES[name] = ov
    GROUPS[name] = group


# R1.2 economics: electricity x methane value (S15 half-ranges), hours, capital recovery.
for e in (0.052, 0.08, 0.108):
    for m in (0.18, 0.30, 0.42):
        if (e, m) != (0.08, 0.30):
            _add("economics", f"econ_e{e:g}_m{m:g}", electricity_price_usd_kwh=e, methane_value_usd_Nm3=m)
for h in (6000.0, 8760.0):
    _add("economics", f"hours_{h:g}", operating_hours_per_year=h)
for c in (0.08, 0.16):
    _add("economics", f"crf_{c:g}", compressor_capital_recovery_factor=c, ads_capital_recovery_factor=c,
         membrane_capital_recovery_factor=c)
# R1.3 plasticization: onset x decay (k = 0 once, it does not depend on the onset).
_add("plasticization", "plast_k0", plasticization_selectivity_decay_per_bar=0.0)
for p0 in (5.0, 10.0, 20.0):
    for k in (0.006, 0.012, 0.024):
        if (p0, k) != (10.0, 0.012):
            _add("plasticization", f"plast_p{p0:g}_k{k:g}", plasticization_onset_co2_bar=p0,
                 plasticization_selectivity_decay_per_bar=k)
# R1.1 / R3.4 adsorption conservatism.
for u in (0.574, 0.826):
    _add("adsorption", f"ads_util_{u:g}", ads_working_capacity_utilization=u)
for r in (0.005, 0.01, 0.02, 0.05):
    _add("adsorption", f"ads_recpen_{r:g}", ads_recovery_penalty_abs=r)
# R3.4 membrane conservatism, one at a time (S15 ranges; factor 1 = no derating, diagnostic).
for t in (0.14, 0.26):
    _add("membrane", f"mem_thick_{t:g}", selective_layer_thickness_um=t)
for f in (0.624, 0.976, 1.0):
    _add("membrane", f"mem_perm_{f:g}", membrane_mixed_gas_permeance_factor=f)
for f in (0.64, 0.96, 1.0):
    _add("membrane", f"mem_sel_{f:g}", membrane_mixed_gas_selectivity_factor=f)
_add("membrane", "mem_noderate", membrane_mixed_gas_permeance_factor=1.0, membrane_mixed_gas_selectivity_factor=1.0)
# R3.4 / R1.11 sub-atmospheric permeate with vacuum-pump work and capital.
for pp in (0.75, 0.50, 0.25):
    _add("vacuum", f"vac_{pp:g}", membrane_permeate_pressure_bar=pp)
# R3.3 / R1.9 two-stage portfolio: larger caps, then every polymer including single-stage failures.
for cap in (12, 24, 60):
    _add("two_stage", f"cap_{cap}", membrane_two_stage_cap=cap)
_add("two_stage", "cap_all_feasible", membrane_two_stage_cap=10000)
_add("two_stage", "cap_all_pool_all", membrane_two_stage_cap=10000, membrane_two_stage_pool="all")
# Joint bounding cases (predeclared).
_add("joint", "joint_ads_conservative", ads_recovery_penalty_abs=0.02, ads_working_capacity_utilization=0.574)
_add("joint", "joint_mem_favourable", membrane_mixed_gas_permeance_factor=1.0, membrane_mixed_gas_selectivity_factor=1.0,
     membrane_two_stage_cap=10000, membrane_two_stage_pool="all", membrane_permeate_pressure_bar=0.50)
_add("joint", "joint_both", ads_recovery_penalty_abs=0.02, ads_working_capacity_utilization=0.574,
     membrane_mixed_gas_permeance_factor=1.0, membrane_mixed_gas_selectivity_factor=1.0,
     membrane_two_stage_cap=10000, membrane_two_stage_pool="all", membrane_permeate_pressure_bar=0.50)

# Fields that change only membrane economics; everything else starting with these prefixes
# changes the module physics and forces the module cache to be re-solved.
MEM_ECON_FIELDS = {
    "membrane_module_cost_usd_m2", "membrane_reference_area_m2", "membrane_installed_scale_exponent",
    "membrane_fixed_skid_usd_at_1000kmolh", "membrane_skid_scale_exponent", "membrane_replacement_year",
    "membrane_fixed_opex_fraction", "membrane_capital_recovery_factor", "membrane_area_per_plot_m2",
    "membrane_aux_plot_m2_per_1000kmolh", "membrane_vacuum_discharge_bar", "membrane_vacuum_pump_efficiency",
}
PHYSICS_PREFIXES = ("membrane_", "plasticization_", "selective_layer_")
PHYSICS_FIELDS = {"temperature_K", "heat_capacity_ratio", "compressor_efficiency"}

# The four clean natural-gas slices of Table S11 (product CO2 limit, feed CO2 fraction).
CLEAN_SLICES = [(0.02, 0.13), (0.04, 0.16), (0.04, 0.17), (0.04, 0.18)]


def load_pipeline():
    spec = importlib.util.spec_from_file_location("p08", PIPELINE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p08"] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def find_one(base: Path, name: str) -> Path:
    hits = sorted(base.rglob(name))
    if len(hits) != 1:
        raise SystemExit(f"expected one {name} under {base}, found {len(hits)}")
    return hits[0]


def needs_physics(ov: dict) -> bool:
    return any((k.startswith(PHYSICS_PREFIXES) and k not in MEM_ECON_FIELDS) or k in PHYSICS_FIELDS for k in ov)


def baseline_inputs(baseline: Path) -> dict:
    out = {
        "ads": find_one(baseline, "ads_candidates.pkl"),
        "mem": find_one(baseline, "mem_candidates.pkl"),
        "grid": find_one(baseline, "scenario_grid.csv"),
        "module_cache": find_one(baseline, "membrane_module_cache.pkl"),
        "atlas": find_one(baseline, "crossover_atlas.pkl"),
    }
    cfg = sorted(baseline.rglob("run_configuration.json"))
    out["run_configuration"] = cfg[0] if cfg else None
    return out


def status_label(row) -> str:
    a = np.isfinite(row["ADS_cost"]) if pd.notna(row["ADS_cost"]) else False
    m = np.isfinite(row["MEM_cost"]) if pd.notna(row["MEM_cost"]) else False
    if a and m:
        return "ADS" if row["ADS_cost"] < row["MEM_cost"] else "MEM"
    if a:
        return "ADS_only"
    if m:
        return "MEM_only"
    return "NONE"


def metrics(atlas: pd.DataFrame, tie: float, alias: dict) -> dict:
    ac = pd.to_numeric(atlas["ADS_cost"], errors="coerce")
    mc = pd.to_numeric(atlas["MEM_cost"], errors="coerce")
    both = np.isfinite(ac) & np.isfinite(mc)
    reg = pd.to_numeric(atlas["cost_regret_fraction"], errors="coerce")
    w = atlas["winner_cost"].astype(str)
    near = both & (reg < tie)
    memsel = atlas.loc[np.isfinite(mc), "best_mem_polymer_id"].astype(str)
    memsel = memsel[memsel.str.len() > 0]
    top = memsel.map(lambda x: alias.get(x, x)).value_counts()
    arch = atlas.loc[np.isfinite(mc), "best_mem_architecture"].astype(str).value_counts()
    adsel = atlas.loc[np.isfinite(ac), "best_ads_mof_id"].astype(str).value_counts()
    n_mut = int(both.sum())
    out = {
        "n_scenarios": int(len(atlas)),
        "mutually_feasible": n_mut,
        "ads_only": int((np.isfinite(ac) & ~np.isfinite(mc)).sum()),
        "mem_only": int((~np.isfinite(ac) & np.isfinite(mc)).sum()),
        "neither": int((~np.isfinite(ac) & ~np.isfinite(mc)).sum()),
        "ads_lower_cost": int((both & w.eq("ADS")).sum()),
        "mem_lower_cost": int((both & w.eq("MEM")).sum()),
        "ads_win_fraction_mutual": float((both & w.eq("ADS")).sum() / n_mut) if n_mut else math.nan,
        "mem_win_fraction_mutual": float((both & w.eq("MEM")).sum() / n_mut) if n_mut else math.nan,
        "near_ties": int(near.sum()),
        "near_ties_ads_lower": int((near & w.eq("ADS")).sum()),
        "near_ties_mem_lower": int((near & w.eq("MEM")).sum()),
        "median_regret_mutual": float(reg[both].median()) if n_mut else math.nan,
        "mem_two_stage_selected": int(arch.get("two_stage_recycle", 0)),
        "mem_single_stage_selected": int(arch.get("single_stage", 0)),
        "mem_selection_top1": f"{top.index[0]}:{int(top.iloc[0])}" if len(top) else "",
        "mem_selection_top2": f"{top.index[1]}:{int(top.iloc[1])}" if len(top) > 1 else "",
        "mem_selection_P1_P2_fraction": float(top.reindex(["P1", "P2"]).fillna(0).sum() / len(memsel)) if len(memsel) else math.nan,
        "mem_distinct_winners": int(memsel.nunique()),
        "ads_distinct_winners": int(adsel.size),
    }
    return out


def summarize_boundary(bnd: pd.DataFrame, clean_fn) -> tuple[pd.DataFrame, dict]:
    if bnd is None or bnd.empty:
        return pd.DataFrame(), {"boundary_slices": 0, "reentrant_slices": 0, "clean_reentrant_of_four": 0}
    base = bnd[bnd.analysis_mode.astype(str).eq("base")].copy()
    rows = []
    for spec, y in CLEAN_SLICES:
        g = base[(base.feed_archetype.astype(str) == "pressurized_natural_gas")
                 & np.isclose(base.product_co2_max, spec, atol=5e-4) & np.isclose(base.feed_co2_fraction, y, atol=5e-4)]
        roots = g[g.status.astype(str).eq("crossing_found")].sort_values("crossing_order")
        seq = str(g.selection_sequence.dropna().iloc[0]) if len(g) and g.selection_sequence.notna().any() else ""
        cr = pd.to_numeric(roots.crossover_pressure_bar, errors="coerce").dropna().tolist()
        rows.append({"product_co2_max": spec, "feed_co2_fraction": y, "selection_sequence": seq,
                     "n_crossings": len(cr), "crossing_1_bar": cr[0] if len(cr) > 0 else math.nan,
                     "crossing_2_bar": cr[1] if len(cr) > 1 else math.nan,
                     "clean_reentry": bool(len(cr) == 2 and seq == "ADS→MEM→ADS"),
                     "evaluated": bool(len(g) > 0)})
    four = pd.DataFrame(rows)
    keys = ["feed_archetype", "product_co2_max", "feed_co2_fraction"]
    sl = base[keys + ["reentrant"]].groupby(keys, as_index=False)["reentrant"].max()
    return four, {"boundary_slices": int(len(sl)), "reentrant_slices": int(sl.reentrant.astype(bool).sum()),
                  "clean_reentrant_of_four": int(four.clean_reentry.sum())}


def run_case(name: str, ov: dict, baseline: str, out: str, boundary: str) -> dict:
    t0 = time.time()
    p = load_pipeline()
    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger(f"case.{name}")
    inp = baseline_inputs(Path(baseline))
    cdir = Path(out) / "cases" / name
    cdir.mkdir(parents=True, exist_ok=True)
    profile = p.RunProfile.create("balanced", "very_light", "deep", 1, SEED)
    a = p.TechAssumptions()
    for k, v in ov.items():
        if not hasattr(a, k):
            raise SystemExit(f"case {name}: unknown assumption {k}")
        setattr(a, k, type(getattr(a, k))(v))
    ads = pd.read_pickle(inp["ads"])
    mem = pd.read_pickle(inp["mem"])
    if inp["run_configuration"] is not None:
        try:
            cfg = json.loads(Path(inp["run_configuration"]).read_text(encoding="utf-8"))
            found = {k: (Path(v) if v else None) for k, v in cfg.get("inputs", {}).items()}
            mem = p.enrich_membrane_provenance_from_sources(mem, found, a, logger)
        except Exception as exc:  # provenance columns only steer the boundary challenger list
            logger.warning("membrane provenance enrichment skipped: %s", exc)
    if "selective_layer_thickness_um" in ov:
        t = float(ov["selective_layer_thickness_um"])
        mem = mem.copy()
        mem["selective_layer_thickness_um"] = t
        mem["co2_permeance_gpu"] = mem["co2_permeability_barrer"] / t
        if "ch4_permeability_barrer" in mem:
            mem["ch4_permeance_gpu"] = mem["ch4_permeability_barrer"] / t
    scenarios = pd.read_csv(inp["grid"])
    physics = needs_physics(ov) or name == "base"
    if physics:
        cache = p.membrane_base_cache(mem, scenarios, profile, a, logger)
    else:
        cache = pd.read_pickle(inp["module_cache"])
    t1 = time.time()
    atlas, _, _ = p.evaluate_crossover_atlas(ads, mem, cache, scenarios, a, logger)
    t2 = time.time()
    atlas.to_csv(cdir / "atlas.csv.gz", index=False)
    checks = {}
    if name == "base":
        ref = pd.read_pickle(inp["atlas"]).set_index("scenario_id").reindex(atlas.scenario_id)
        new = atlas.set_index("scenario_id")
        rel = lambda c: float(np.nanmax(np.abs(new[c] - ref[c]) / np.maximum(np.abs(ref[c]), 1e-300))) if np.isfinite(ref[c]).any() else 0.0
        same_fin = lambda c: bool((np.isfinite(new[c]) == np.isfinite(ref[c])).all())
        old = pd.read_pickle(inp["module_cache"])
        keys = ["polymer_id", "feed_pressure_bar", "feed_co2_fraction", "product_co2_max", "architecture"]
        mm = old[keys + ["feasible_module", "area_m2_per_mol_s_feed", "ch4_recovery"]].merge(
            cache[keys + ["feasible_module", "area_m2_per_mol_s_feed", "ch4_recovery"]], on=keys, how="outer",
            suffixes=("_old", "_new"), indicator=True)
        both = mm["_merge"].eq("both")
        fo, fn = mm.loc[both, "feasible_module_old"].astype(bool), mm.loc[both, "feasible_module_new"].astype(bool)
        ok_area = np.isfinite(mm.loc[both, "area_m2_per_mol_s_feed_old"]) & np.isfinite(mm.loc[both, "area_m2_per_mol_s_feed_new"])
        checks = {
            "winner_cost_identical": bool((new.winner_cost.astype(str) == ref.winner_cost.astype(str)).all()),
            "ads_cost_finite_pattern_identical": same_fin("ADS_cost"),
            "mem_cost_finite_pattern_identical": same_fin("MEM_cost"),
            "ads_cost_max_rel_diff": rel("ADS_cost"),
            "mem_cost_max_rel_diff": rel("MEM_cost"),
            "module_rows_old": int(len(old)), "module_rows_new": int(len(cache)),
            "module_rows_unmatched": int((~both).sum()),
            "module_feasible_flag_identical": bool((fo.values == fn.values).all()),
            "module_area_max_rel_diff": float(np.nanmax(np.abs(mm.loc[both, "area_m2_per_mol_s_feed_new"][ok_area] - mm.loc[both, "area_m2_per_mol_s_feed_old"][ok_area]) / np.abs(mm.loc[both, "area_m2_per_mol_s_feed_old"][ok_area]))) if ok_area.any() else 0.0,
        }
        checks["passed"] = bool(checks["winner_cost_identical"] and checks["ads_cost_finite_pattern_identical"]
                                and checks["mem_cost_finite_pattern_identical"] and checks["ads_cost_max_rel_diff"] < 1e-9
                                and checks["mem_cost_max_rel_diff"] < 1e-9 and checks["module_rows_unmatched"] == 0
                                and checks["module_feasible_flag_identical"] and checks["module_area_max_rel_diff"] < 1e-9)
    alias = {}
    tr = ROOT / "reproducibility" / "membrane_record_traceability.csv"
    if tr.exists():
        t = pd.read_csv(tr, usecols=["process_alias", "polymer_id"])
        alias = dict(zip(t.polymer_id.astype(str), t.process_alias.astype(str)))
    m = metrics(atlas, a.cost_tie_fraction, alias)
    bsum = {"boundary_mode": boundary}
    if boundary != "none":
        if boundary == "four":
            orig = p.feed_archetype_specs
            p.feed_archetype_specs = lambda prof, aa: [x for x in orig(prof, aa) if x["feed_archetype"] == "pressurized_natural_gas"]
            a.boundary_refine_yco2_min, a.boundary_refine_yco2_max, a.boundary_refine_yco2_points = 0.13, 0.18, 6
        bnd, _ = p.adaptive_boundary_refinement(atlas, ads, mem, profile, a, logger)
        bnd.to_csv(cdir / "boundary.csv", index=False)
        four, b = summarize_boundary(bnd, p.clean_pressurized_reentrant_cases)
        four.insert(0, "case", name)
        four.to_csv(cdir / "four_slices.csv", index=False)
        bsum.update(b)
    t3 = time.time()
    rec = {"case": name, "group": GROUPS.get(name, "custom"), "overrides": ov, "module_cache_resolved": physics,
           **m, **bsum, "checks": checks,
           "seconds_module": round(t1 - t0, 1), "seconds_atlas": round(t2 - t1, 1), "seconds_boundary": round(t3 - t2, 1)}
    (cdir / "metrics.json").write_text(json.dumps(rec, indent=2, default=float), encoding="utf-8")
    return rec


def transitions(out: Path, names: list[str]) -> pd.DataFrame:
    base = pd.read_csv(out / "cases" / "base" / "atlas.csv.gz")
    base["s0"] = base.apply(status_label, axis=1)
    rows = []
    for n in names:
        f = out / "cases" / n / "atlas.csv.gz"
        if n == "base" or not f.exists():
            continue
        x = pd.read_csv(f)
        x["s1"] = x.apply(status_label, axis=1)
        z = base[["scenario_id", "s0"]].merge(x[["scenario_id", "s1"]], on="scenario_id")
        for (s0, s1), g in z.groupby(["s0", "s1"]):
            rows.append({"case": n, "from": s0, "to": s1, "scenarios": len(g)})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, help="results_P08 folder of a completed v1.6.0 run")
    ap.add_argument("--out", default=str(ROOT / "revision" / "results" / "sensitivity"))
    ap.add_argument("--cases", default="base", help="'all', 'list', a group name, or comma-separated case names")
    ap.add_argument("--boundary", choices=["none", "four", "full"], default="four")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--rerun", action="store_true", help="recompute cases that already have metrics.json")
    a = ap.parse_args(argv)
    if a.cases == "list":
        for n, ov in CASES.items():
            print(f"{GROUPS[n]:15s} {n:24s} {ov}")
        return 0
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    baseline = Path(a.baseline).expanduser().resolve()
    groups = set(GROUPS.values())
    if a.cases == "all":
        names = list(CASES)
    elif a.cases in groups:
        names = [n for n in CASES if GROUPS[n] == a.cases]
    else:
        names = [c.strip() for c in a.cases.split(",") if c.strip()]
    bad = [n for n in names if n not in CASES]
    if bad:
        raise SystemExit(f"unknown cases: {bad}; use --cases list")
    base_m = out / "cases" / "base" / "metrics.json"
    if names != ["base"] and not base_m.exists():
        raise SystemExit("run --cases base first")
    if base_m.exists() and not json.loads(base_m.read_text())["checks"].get("passed", False) and names != ["base"]:
        raise SystemExit("the base case does not reproduce the archived atlas; see cases/base/metrics.json")
    todo = [n for n in names if a.rerun or not (out / "cases" / n / "metrics.json").exists()]
    # Longest cases first so that the pool finishes together: every-polymer recycle, then re-solved modules.
    todo.sort(key=lambda n: (0 if str(CASES[n].get("membrane_two_stage_pool", "")) == "all"
                             else 1 if needs_physics(CASES[n]) else 2))
    inp = baseline_inputs(baseline)
    manifest = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "commit": git_commit(),
                "pipeline_sha256": sha256(PIPELINE), "script_sha256": sha256(Path(__file__)),
                "python": sys.version.split()[0], "platform": platform.platform(),
                "numpy": np.__version__, "pandas": pd.__version__, "seed": SEED,
                "baseline_inputs_sha256": {k: sha256(v) for k, v in inp.items() if v is not None},
                "boundary": a.boundary, "cases": {n: CASES[n] for n in names}}
    (out / f"run_manifest_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(todo)} of {len(names)} cases to run; workers={a.workers}", flush=True)
    t0 = time.time()
    if a.workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as ex:
            futs = {ex.submit(run_case, n, CASES[n], str(baseline), str(out), a.boundary): n for n in todo}
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                print(f"[{i}/{len(todo)}] {r['case']}: MEM {r['mem_lower_cost']} ADS {r['ads_lower_cost']} "
                      f"mutual {r['mutually_feasible']} clean4 {r.get('clean_reentrant_of_four', '-')} "
                      f"({time.time() - t0:.0f} s)", flush=True)
    else:
        for i, n in enumerate(todo, 1):
            r = run_case(n, CASES[n], str(baseline), str(out), a.boundary)
            print(f"[{i}/{len(todo)}] {r['case']}: MEM {r['mem_lower_cost']} ADS {r['ads_lower_cost']} "
                  f"mutual {r['mutually_feasible']} clean4 {r.get('clean_reentrant_of_four', '-')} "
                  f"({time.time() - t0:.0f} s)", flush=True)
            if n == "base":
                print("base checks:", json.dumps(r["checks"]), flush=True)
    done = [n for n in CASES if (out / "cases" / n / "metrics.json").exists()]
    recs = [json.loads((out / "cases" / n / "metrics.json").read_text()) for n in done]
    tab = pd.json_normalize(recs, sep=".")
    tab["overrides"] = [json.dumps(r["overrides"]) for r in recs]
    tab.to_csv(out / "summary_metrics.csv", index=False)
    fours = [pd.read_csv(out / "cases" / n / "four_slices.csv") for n in done if (out / "cases" / n / "four_slices.csv").exists()]
    if fours:
        pd.concat(fours, ignore_index=True).to_csv(out / "four_slices_all_cases.csv", index=False)
    transitions(out, done).to_csv(out / "scenario_transitions.csv", index=False)
    print(f"wrote {out / 'summary_metrics.csv'} ({len(done)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
