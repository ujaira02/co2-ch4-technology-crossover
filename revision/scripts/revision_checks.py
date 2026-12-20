#!/usr/bin/env python3
"""Audits that close or support reviewer comments without changing the model.

- R1.12 compression symmetry: for every scenario the feed compressor duty and capital charged to
  the adsorption and membrane envelopes are recomputed and compared; scenarios whose process
  pressure is below the source pressure (an implicit pressure-reduction credit) are counted.
- R1.6 / R1.7 denominators: all-domain, mutually feasible, adsorption-only and near-tie counts
  from the archived atlas, including whether near ties are inside the 496/180 split.
- R1.8 alias invariance: polymer and MOF identifiers are replaced by random labels and the input
  rows are shuffled; every scenario must keep the same costs and the same (relabelled) winners.
- R3.6 / R2.3 / R1.8 polymer provenance: the three raw membrane files are read; for P1-P6 every
  raw row with the same polymer SMILES is listed from each file, the recorded source rows are
  checked under 0- and 1-based indexing, and the selectivity file is compared with the ratio of
  the two permeabilities. Over the whole shortlisted pool the same join is classified. The Robeson
  upper bounds are reported as a diagnostic only.

Usage (from the repository root)::

    python revision/scripts/revision_checks.py --baseline <RUN>/results_P08 --out revision/results/checks
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sensitivity import baseline_inputs, load_pipeline  # noqa: E402

# Robeson upper bounds for CO2/CH4, alpha = (P / k) ** (1 / n), P in Barrer. VERIFY before quoting:
# 1991: k = 1,073,700, n = -2.6264; 2008: k = 5,369,140, n = -2.636 (J. Membr. Sci. 62 (1991) 165;
# 320 (2008) 390).
ROBESON = {"1991": (1_073_700.0, -2.6264), "2008": (5_369_140.0, -2.636)}


def robeson_alpha(p_barrer: float, year: str) -> float:
    k, n = ROBESON[year]
    return float((p_barrer / k) ** (1.0 / n))


def compression_audit(p, ads, mem, cache, scenarios, a) -> pd.DataFrame:
    rows = []
    for _, s in scenarios.iterrows():
        sr = s.to_dict()
        ap = p.adsorption_performance(ads.head(3), sr, a)
        mp = p.membrane_performance(mem, cache, sr, a)
        feed_mol_s = float(sr["feed_flow_kmol_h"]) * 1000 / 3600
        common = p.common_feed_compression_kwh(feed_mol_s, float(sr["feed_pressure_bar"]), a, float(sr["source_pressure_bar"]))
        ads_common = float((ap["energy_kwh_h"] - a.ads_aux_energy_kwh_Nm3_feed * float(sr["feed_flow_kmol_h"]) * p.NM3_PER_KMOL).iloc[0])
        if len(mp):
            extra = pd.to_numeric(mp.get("additional_compression_kwh_per_s_per_mol_s_fresh", 0.0), errors="coerce").fillna(0.0) * feed_mol_s * 3600
            vac = mp.get("vacuum_pump_kwh_h", 0.0)
            mem_common = float((mp["energy_kwh_h"] - extra - vac).iloc[0])
            mem_capex = float(mp["common_compressor_capex_usd"].iloc[0])
        else:
            mem_common, mem_capex = np.nan, np.nan
        rows.append({"scenario_id": sr["scenario_id"], "source_pressure_bar": sr["source_pressure_bar"],
                     "feed_pressure_bar": sr["feed_pressure_bar"], "common_kwh_h": common,
                     "ads_common_kwh_h": ads_common, "mem_common_kwh_h": mem_common,
                     "ads_common_capex_usd": float(ap["common_compressor_capex_usd"].iloc[0]), "mem_common_capex_usd": mem_capex,
                     "pressure_below_source": bool(sr["feed_pressure_bar"] < sr["source_pressure_bar"])})
    z = pd.DataFrame(rows)
    z["ads_rel_diff"] = (z.ads_common_kwh_h - z.common_kwh_h).abs() / z.common_kwh_h.where(z.common_kwh_h > 0, 1.0)
    z["mem_rel_diff"] = (z.mem_common_kwh_h - z.common_kwh_h).abs() / z.common_kwh_h.where(z.common_kwh_h > 0, 1.0)
    z["capex_rel_diff"] = (z.ads_common_capex_usd - z.mem_common_capex_usd).abs() / z.ads_common_capex_usd.where(z.ads_common_capex_usd > 0, 1.0)
    return z


def denominators(atlas: pd.DataFrame, tie: float) -> dict:
    ac = pd.to_numeric(atlas.ADS_cost, errors="coerce")
    mc = pd.to_numeric(atlas.MEM_cost, errors="coerce")
    both = np.isfinite(ac) & np.isfinite(mc)
    reg = pd.to_numeric(atlas.cost_regret_fraction, errors="coerce")
    w = atlas.winner_cost.astype(str)
    near = both & (reg < tie)
    return {"all_domain": int(len(atlas)), "mutually_feasible": int(both.sum()),
            "ads_only": int((np.isfinite(ac) & ~np.isfinite(mc)).sum()),
            "mem_only": int((~np.isfinite(ac) & np.isfinite(mc)).sum()),
            "ads_lower_cost_mutual": int((both & w.eq("ADS")).sum()), "mem_lower_cost_mutual": int((both & w.eq("MEM")).sum()),
            "near_ties": int(near.sum()), "near_ties_counted_as_ads": int((near & w.eq("ADS")).sum()),
            "near_ties_counted_as_mem": int((near & w.eq("MEM")).sum()),
            "ads_lower_cost_excluding_ties": int((both & ~near & w.eq("ADS")).sum()),
            "mem_lower_cost_excluding_ties": int((both & ~near & w.eq("MEM")).sum()),
            "median_regret_mutual": float(reg[both].median()),
            "winner_cost_all_domain": {k: int(v) for k, v in w.value_counts().items()}}


def alias_invariance(p, ads, mem, cache, scenarios, a, logger, seed=1) -> dict:
    rng = np.random.default_rng(seed)
    pid = mem.polymer_id.astype(str).unique()
    pmap = dict(zip(pid, [f"X{i:04d}" for i in rng.permutation(len(pid))]))
    mid = ads.mof_id.astype(str).unique()
    mmap = dict(zip(mid, [f"M{i:04d}" for i in rng.permutation(len(mid))]))
    mem2 = mem.assign(polymer_id=mem.polymer_id.astype(str).map(pmap)).sample(frac=1, random_state=seed)
    ads2 = ads.assign(mof_id=ads.mof_id.astype(str).map(mmap)).sample(frac=1, random_state=seed)
    cache2 = cache.assign(polymer_id=cache.polymer_id.astype(str).map(pmap)).sample(frac=1, random_state=seed)
    a0, _, _ = p.evaluate_crossover_atlas(ads, mem, cache, scenarios, a, logger)
    a1, _, _ = p.evaluate_crossover_atlas(ads2, mem2, cache2, scenarios, a, logger)
    a0 = a0.set_index("scenario_id")
    a1 = a1.set_index("scenario_id").reindex(a0.index)
    same_cost = all(np.allclose(a0[c], a1[c], rtol=0, atol=0, equal_nan=True) for c in ["ADS_cost", "MEM_cost"])
    same_w = bool((a0.winner_cost.astype(str) == a1.winner_cost.astype(str)).all())
    pm = a0.best_mem_polymer_id.astype(str).map(lambda x: pmap.get(x, x))
    mm = a0.best_ads_mof_id.astype(str).map(lambda x: mmap.get(x, x))
    same_pm = bool((pm == a1.best_mem_polymer_id.astype(str)).all())
    same_mm = bool((mm == a1.best_ads_mof_id.astype(str)).all())
    return {"costs_identical": bool(same_cost), "winners_identical": same_w,
            "selected_polymer_identical_after_relabel": same_pm, "selected_mof_identical_after_relabel": same_mm,
            "polymer_ties_changed": int((pm != a1.best_mem_polymer_id.astype(str)).sum()),
            "mof_ties_changed": int((mm != a1.best_ads_mof_id.astype(str)).sum())}


def _smiles_col(df: pd.DataFrame):
    for c in df.columns:
        if "smiles" in c.lower():
            return c
    return None


def _value_col(df: pd.DataFrame, words):
    for c in df.columns:
        lc = c.lower()
        if any(w in lc for w in words) and "smiles" not in lc:
            if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.8:
                return c
    num = [c for c in df.columns if c != _smiles_col(df) and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.8]
    return num[0] if num else None


def provenance(files: dict, out: Path) -> dict:
    tr = pd.read_csv(ROOT / "reproducibility" / "membrane_record_traceability.csv")
    raw = {k: pd.read_csv(v, low_memory=False) for k, v in files.items()}
    schema = {k: list(map(str, d.columns)) for k, d in raw.items()}
    lineage = []
    for _, r in tr.iterrows():
        smi = str(r.canonical_smiles if pd.notna(r.get("canonical_smiles")) else r.smiles)
        rec = {"process_alias": r.process_alias, "polymer_id": r.polymer_id, "canonical_smiles": smi,
               "co2_permeability_barrer_used": r.co2_permeability_barrer, "ch4_permeability_barrer_used": r.ch4_permeability_barrer,
               "selectivity_used": r.co2_ch4_selectivity}
        for key, rowcol in (("co2", "co2_source_rows"), ("ch4", "ch4_source_rows"), ("sel", "selectivity_source_rows")):
            d = raw[key]
            sc = _smiles_col(d)
            vc = _value_col(d, {"co2": ["perm", "co2"], "ch4": ["perm", "ch4"], "sel": ["selec", "alpha"]}[key])
            hits = d.index[d[sc].astype(str).str.strip() == smi].tolist() if sc else []
            rec[f"{key}_rows_matching_smiles"] = ";".join(map(str, hits))
            rec[f"{key}_n_rows_matching_smiles"] = len(hits)
            rec[f"{key}_values_matching_smiles"] = ";".join(f"{v:g}" for v in pd.to_numeric(d.loc[hits, vc], errors="coerce")) if vc else ""
            recorded = str(r.get(rowcol, ""))
            rec[f"{key}_recorded_row"] = recorded
            try:
                ri = int(float(recorded.split(";")[0]))
                rec[f"{key}_recorded_row_is_0based_match"] = bool(ri in d.index and str(d.loc[ri, sc]).strip() == smi) if sc else None
                rec[f"{key}_recorded_row_is_1based_match"] = bool((ri - 1) in d.index and str(d.loc[ri - 1, sc]).strip() == smi) if sc else None
                rec[f"{key}_recorded_row_is_file_line_match"] = bool((ri - 2) in d.index and str(d.loc[ri - 2, sc]).strip() == smi) if sc else None
            except Exception:
                pass
            other = [c for c in d.columns if c not in {sc, vc}]
            if hits and other:
                rec[f"{key}_other_columns"] = json.dumps({c: str(d.loc[hits[0], c]) for c in other})
        co2, ch4, sel = rec["co2_permeability_barrer_used"], rec["ch4_permeability_barrer_used"], rec["selectivity_used"]
        rec["selectivity_equals_permeability_ratio"] = bool(np.isfinite(co2) and np.isfinite(ch4) and ch4 > 0 and abs(co2 / ch4 - sel) <= 1e-6 * sel)
        for y in ROBESON:
            rec[f"robeson{y}_alpha_at_P"] = robeson_alpha(co2, y) if np.isfinite(co2) and co2 > 0 else np.nan
            rec[f"robeson{y}_ratio"] = sel / rec[f"robeson{y}_alpha_at_P"] if np.isfinite(rec[f"robeson{y}_alpha_at_P"]) else np.nan
        n = [rec.get(f"{k}_n_rows_matching_smiles", 0) for k in ("co2", "ch4", "sel")]
        extra = any(f"{k}_other_columns" in rec for k in ("co2", "ch4", "sel"))
        rec["join_class"] = ("unverified_single_rows_no_study_id" if n == [1, 1, 1] and not extra
                             else "multiple_measurements" if max(n) > 1 else "missing_in_a_file" if min(n) == 0
                             else "single_rows_with_metadata")
        lineage.append(rec)
    lin = pd.DataFrame(lineage)
    lin.to_csv(out / "polymer_lineage.csv", index=False)
    lin[lin.process_alias.astype(str).str.fullmatch(r"P[1-6]")].to_csv(out / "polymer_lineage_P1_P6.csv", index=False)
    return {"raw_schema": schema, "raw_rows": {k: int(len(d)) for k, d in raw.items()},
            "pool": int(len(lin)), "join_class_counts": lin.join_class.value_counts().to_dict(),
            "selectivity_equals_ratio": int(lin.selectivity_equals_permeability_ratio.sum()),
            "above_robeson2008": int((lin.robeson2008_ratio > 1).sum()),
            "above_robeson1991": int((lin.robeson1991_ratio > 1).sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--out", default=str(ROOT / "revision" / "results" / "checks"))
    ap.add_argument("--skip", nargs="*", default=[], choices=["compression", "alias", "provenance"])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = load_pipeline()
    logger = logging.getLogger("checks")
    inp = baseline_inputs(Path(a.baseline).expanduser().resolve())
    ads, mem = pd.read_pickle(inp["ads"]), pd.read_pickle(inp["mem"])
    cache, atlas = pd.read_pickle(inp["module_cache"]), pd.read_pickle(inp["atlas"])
    scenarios = pd.read_csv(inp["grid"])
    A = p.TechAssumptions()
    res = {"denominators_archived_atlas": denominators(atlas, A.cost_tie_fraction)}
    if "compression" not in a.skip:
        z = compression_audit(p, ads, mem, cache, scenarios, A)
        z.to_csv(out / "compression_symmetry.csv", index=False)
        res["compression_symmetry"] = {"scenarios": int(len(z)), "ads_max_rel_diff": float(z.ads_rel_diff.max()),
                                       "mem_max_rel_diff": float(z.mem_rel_diff.max(skipna=True)),
                                       "capex_max_rel_diff": float(z.capex_rel_diff.max(skipna=True)),
                                       "scenarios_without_membrane_row": int(z.mem_common_kwh_h.isna().sum()),
                                       "pressure_below_source": int(z.pressure_below_source.sum())}
    if "alias" not in a.skip:
        res["alias_invariance"] = alias_invariance(p, ads, mem, cache, scenarios, A, logger)
    if "provenance" not in a.skip and inp["run_configuration"] is not None:
        cfg = json.loads(Path(inp["run_configuration"]).read_text(encoding="utf-8"))
        ins = {k: v for k, v in cfg.get("inputs", {}).items() if v}
        def pick(role, *words):
            if ins.get(role):
                return Path(ins[role])
            return next((Path(v) for v in ins.values() if all(x in Path(v).name.lower() for x in words)), None)
        files = {"co2": pick("membrane_co2", "co2", "perm"), "ch4": pick("membrane_ch4", "ch4", "perm"),
                 "sel": pick("membrane_selectivity", "selectiv")}
        if all(f is not None and f.exists() for f in files.values()):
            res["provenance"] = provenance(files, out)
            res["provenance"]["files"] = {k: v.name for k, v in files.items()}
        else:
            res["provenance"] = {"error": f"membrane files not found from run_configuration inputs: {files}"}
    (out / "checks_summary.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
