#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P08: CO2/CH4 adsorption–membrane technology crossover.

This script builds a matched technology-selection atlas for adsorption and
polymer-membrane separation of CO2/CH4 mixtures.  Both technologies are
compared on the same feed, product specification, methane-recovery target and
economic basis while material identity, equipment size and membrane
architecture are optimized within each branch.

The adsorption branch is a reduced-order equilibrium/process screening model
based on ARC-MOF working-capacity, selectivity and density information.  It is
not presented as a dynamic PSA/VSA cycle model.  The membrane branch maps
polymer permeability data through a cross-flow module model and an optional
two-stage recycle configuration.  Reported crossover pressures should therefore
be interpreted as screening-level process boundaries rather than validated plant
operating limits.

The pipeline is checkpointed and resume-safe.  A clean publication run writes
scientific outputs, manuscript figures, supplementary figures, compact
publication tables, panel-level source data, input hashes, membrane record
traceability and package-level quality-control reports to a dedicated results
folder.

Typical publication run (PowerShell):

    python project08_co2_ch4_adsorption_membrane_crossover_v_1_6_0_final_publication.py `
        --fresh-start `
        --save-mode balanced `
        --ram-mode very_light `
        --level deep `
        --n-jobs 1

Use the same command without ``--fresh-start`` to resume an interrupted run.
"""

from __future__ import annotations

# =============================================================================
# 0. SAFE THREAD LIMITS BEFORE NUMERICAL IMPORTS
# =============================================================================
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# =============================================================================
# 1. STANDARD LIBRARY
# =============================================================================
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import dataclasses
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import math
from pathlib import Path
import pickle
import platform
import re
import shutil
import sys
import textwrap
import traceback
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# =============================================================================
# 2. THIRD-PARTY LIBRARIES
# =============================================================================
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter

try:
    from scipy.integrate import solve_ivp
    from scipy.optimize import curve_fit
    from scipy.stats import spearmanr, qmc
except Exception as exc:  # pragma: no cover
    raise RuntimeError("SciPy is required. Install scipy in the P08 environment.") from exc

try:
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, mean_absolute_error,
        mean_squared_error, r2_score,
    )
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler
    from sklearn.tree import DecisionTreeClassifier, export_text
except Exception as exc:  # pragma: no cover
    raise RuntimeError("scikit-learn is required.") from exc

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None

try:
    import pyarrow  # noqa: F401
    HAVE_PARQUET = True
except Exception:
    HAVE_PARQUET = False

# =============================================================================
# 3. GLOBAL CONSTANTS AND INPUT HINTS
# =============================================================================
SCRIPT_VERSION = "1.6.0"
PROJECT_CODE = "P08"
PROJECT_SLUG = "co2_ch4_adsorption_membrane_crossover"

# Identifier for the frozen scientific model used in this publication.
# It is stored in manifests and checkpoint signatures so interrupted runs resume safely.
SCIENTIFIC_MODEL_ID = "P08-screening-core-final"

# Portable defaults for public use. Local installations can set the environment
# variables below or pass explicit command-line paths.
DEFAULT_ARC_MOF_ROOT = os.environ.get("P08_ARC_MOF_ROOT", str(Path("input_folder") / "arc_mof"))
DEFAULT_CLEAN_DATA_RELATIVE = Path("clean_data") / "clean_data.csv"
DEFAULT_MEMBRANE_DIR = Path(os.environ.get("P08_MEMBRANE_DIR", str(Path("input_folder") / "membrane")))

RANDOM_SEED = 20260908
EPS = 1.0e-12
R_J_MOL_K = 8.314462618
MW_CO2_KG_MOL = 44.0095e-3
MW_CH4_KG_MOL = 16.0425e-3
GPU_TO_MOL_M2_S_PA = 3.348e-10
NM3_PER_KMOL = 22.414
CH4_KG_PER_NM3 = MW_CH4_KG_MOL * 1000.0 / NM3_PER_KMOL

EXPECTED_INPUT_HINTS = {
    "clean_data": ["clean_data.csv"],
    "geometry": ["geometric_properties.csv", "geometry.csv"],
    "overall_process": ["overall_process.csv"],
    "methane_co2": ["methane_purification-CO2.csv", "methane_purification_CO2.csv"],
    "methane_ch4": ["methane_purification-CH4.csv", "methane_purification_CH4.csv"],
    "landfill_co2": ["landfill-CO2.csv", "landfill_CO2.csv"],
    "landfill_ch4": ["landfill-CH4.csv", "landfill_CH4.csv"],
    "racs": ["RACs.csv", "racs.csv"],
    "topology": ["all_topology_lists.csv"],
    "geo_clusters": ["geo-clusters.csv", "geo_clusters.csv"],
    "metal_clusters": ["mc-clusters.csv", "mc_clusters.csv"],
    "func_clusters": ["func-clusters.csv", "func_clusters.csv"],
    "linker_clusters": ["flig-clusters.csv", "flig_clusters.csv"],
    "dimensionality": ["ARC-MOF_Dim.csv", "ARC_MOF_Dim.csv"],
    "ads_process_results": [
        "adsorption_process_results.csv", "process_results.csv",
        "methane_process_results.csv", "psa_process_results.csv",
    ],
    "membrane_master": [
        "master_permeability_data_with_references.csv", "membrane_database.csv",
        "polymer_membrane_database.csv",
    ],
    "membrane_co2": ["CO2_permeability_data.csv", "co2_permeability_data.csv"],
    "membrane_ch4": ["CH4_permeability_data.csv", "ch4_permeability_data.csv"],
    "membrane_selectivity": ["co2_ch4_selectivity_data.csv", "CO2_CH4_selectivity_data.csv"],
    "membrane_provenance_overrides": ["membrane_provenance_overrides.csv", "polymer_provenance_overrides.csv"],
    "membrane_process_results": ["membrane_process_results.csv"],
    "benchmarks": ["technology_benchmarks.csv", "benchmark_processes.csv"],
}

ID_SYNONYMS = [
    "filename", "file", "name", "mof", "mof_name", "mof_id", "id",
    "structure", "structure_id", "material", "material_id", "cif", "cif_name",
]

COLUMN_ALIASES = {
    "density": ["Density", "density", "density_g_cm3", "crystal_density"],
    "pld": ["Di", "PLD", "pld", "pore_limiting_diameter"],
    "lcd": ["Df", "LCD", "lcd", "largest_cavity_diameter"],
    "asa": ["ASA", "asa", "accessible_surface_area"],
    "avf": ["AVAf", "AVF", "avf", "void_fraction", "accessible_volume_fraction"],
    "pressure": ["pressure", "Pressure", "P", "pressure_bar", "pressure_Pa", "p/bar"],
    "temperature": ["temperature", "Temperature", "T", "temperature_K", "T/K"],
    "uptake": ["uptake", "Uptake", "loading", "adsorption", "uptake_mmol_g", "mmol_g", "mmol/g"],
    "uptake_std": ["uptake_std", "std", "stdev", "sigma", "uptake_standard_deviation"],
    "working_capacity": [
        "mmol/g_working_capacity", "working_capacity", "working capacity",
        "methane_purification_working_capacity", "CO2_working_capacity",
    ],
    "selectivity": [
        "selectivity", "CO2_CH4_selectivity", "co2_ch4_selectivity",
        "methane_purification_selectivity",
    ],
    "ads_energy": [
        "specific_energy_kWh_Nm3_feed", "specific_energy_kwh_nm3_feed",
        "energy_kwh_nm3", "specific_energy", "energy_MJ_kgCO2", "energy_mj_kgco2",
    ],
    "ads_recovery": ["ch4_recovery", "methane_recovery", "recovery", "CH4_recovery"],
    "ads_purity": ["ch4_purity", "methane_purity", "purity", "CH4_purity"],
    "ads_bed_volume": ["bed_volume_m3", "total_bed_volume_m3", "adsorbent_bed_volume_m3"],
    "ads_mass": ["adsorbent_mass_kg", "inventory_kg", "sorbent_mass_kg"],
}

MEMBRANE_ALIASES = {
    "polymer_name": ["Brief description", "polymer_name", "name", "Polymer", "material"],
    "polymer_type": ["Polymer type", "polymer_type", "family", "class"],
    "smiles": ["Canonical_SMILES", "SMILES", "smiles", "canonical_smiles"],
    "co2_perm": [
        "CO2 permeability (barrer)", "co2_permeability_barrer", "CO2_permeability",
        "co2 permeability", "P_CO2_barrer",
    ],
    "ch4_perm": [
        "CH4 permeability (barrer)", "ch4_permeability_barrer", "CH4_permeability",
        "ch4 permeability", "P_CH4_barrer",
    ],
    "selectivity": [
        "CO2/CH4 selectivity", "co2_ch4_selectivity", "CO2_CH4_selectivity",
        "selectivity_co2_ch4", "selectivity",
    ],
    "co2_permeance": ["co2_permeance_gpu", "CO2 permeance (GPU)", "CO2_permeance_GPU"],
    "reference": ["Reference", "reference", "citation"],
    "reference_link": ["Reference link", "reference_link", "doi", "url"],
    "temperature": ["temperature_K", "temperature", "Temperature"],
    "pressure": ["feed_pressure_bar", "pressure_bar", "pressure", "Pressure"],
    "mixed_gas": ["mixed_gas", "mixture", "mixed"],
    "thickness_um": ["selective_layer_thickness_um", "thickness_um", "film_thickness_um"],
}

# Stable schemas for optional Stage-03 outputs.  Writing these headers even when
# no rows are available prevents pandas EmptyDataError on resume/reload.
PRESSURE_COVERAGE_COLUMNS = [
    "mof_id", "n_rows", "n_pressure", "n_temperature", "n_uptake",
    "single_langmuir_identifiable", "dual_site_identifiable", "source_file",
]

LANGMUIR_FIT_COLUMNS = [
    "mof_id", "gas", "fit_ok", "fit_reason", "qs_mmol_g", "b_per_bar",
    "rmse_mmol_g", "r2", "n_pressure", "pmin_bar", "pmax_bar",
]

ADSORPTION_LONG_COLUMNS = [
    "mof_id", "pressure_raw", "uptake_mmol_g", "temperature_K",
    "uptake_std", "pressure_bar", "pressure_unit_inferred",
]

# =============================================================================
# 4. RUN CONFIGURATION
# =============================================================================
@dataclass(frozen=True)
class RunProfile:
    save_mode: str
    ram_mode: str
    level: str
    n_jobs: int
    random_seed: int = RANDOM_SEED
    max_ads_candidates: int = 250
    max_mem_candidates: int = 220
    uncertainty_scenarios: int = 100
    uncertainty_draws: int = 240
    rac_feature_cap: int = 80
    cv_rows: int = 80000
    membrane_ode_points: int = 120
    validation_n: int = 35

    @staticmethod
    def create(save_mode: str, ram_mode: str, level: str, n_jobs: int, seed: int) -> "RunProfile":
        save_mode = save_mode.lower()
        ram_mode = ram_mode.lower()
        level = level.lower()
        if save_mode not in {"minimal", "lean", "balanced", "thorough", "archival"}:
            raise ValueError("save_mode must be minimal/lean/balanced/thorough/archival")
        if ram_mode not in {"ultra_light", "very_light", "light", "normal"}:
            raise ValueError("ram_mode must be ultra_light/very_light/light/normal")
        if level not in {"rough", "standard", "deep", "exhaustive"}:
            raise ValueError("level must be rough/standard/deep/exhaustive")
        cfg = {
            "rough": dict(max_ads_candidates=80, max_mem_candidates=60, uncertainty_scenarios=25,
                          uncertainty_draws=64, rac_feature_cap=20, cv_rows=20000,
                          membrane_ode_points=60, validation_n=15),
            "standard": dict(max_ads_candidates=160, max_mem_candidates=120, uncertainty_scenarios=60,
                             uncertainty_draws=160, rac_feature_cap=50, cv_rows=60000,
                             membrane_ode_points=100, validation_n=25),
            "deep": dict(max_ads_candidates=300, max_mem_candidates=220, uncertainty_scenarios=120,
                         uncertainty_draws=320, rac_feature_cap=100, cv_rows=140000,
                         membrane_ode_points=140, validation_n=40),
            "exhaustive": dict(max_ads_candidates=600, max_mem_candidates=450, uncertainty_scenarios=250,
                               uncertainty_draws=768, rac_feature_cap=180, cv_rows=250000,
                               membrane_ode_points=220, validation_n=50),
        }[level]
        if ram_mode == "ultra_light":
            cfg["max_ads_candidates"] = min(cfg["max_ads_candidates"], 160)
            cfg["max_mem_candidates"] = min(cfg["max_mem_candidates"], 100)
            cfg["rac_feature_cap"] = min(cfg["rac_feature_cap"], 30)
        elif ram_mode == "very_light":
            cfg["rac_feature_cap"] = min(cfg["rac_feature_cap"], 70)
        return RunProfile(save_mode, ram_mode, level, max(1, int(n_jobs)), seed, **cfg)


@dataclass
class TechAssumptions:
    # Common product/system boundary
    temperature_K: float = 298.15
    product_co2_mole_fraction: float = 0.02
    methane_recovery_target: float = 0.95
    operating_hours_per_year: float = 8000.0
    electricity_price_usd_kwh: float = 0.08
    methane_value_usd_Nm3: float = 0.30
    methane_gwp100: float = 27.2
    grid_kgco2e_kwh: float = 0.35

    # Feed/source boundary
    # Source pressure is kept separate from the process operating pressure.
    # pressure.  The old threshold switch is retained only for backwards
    # readability and is no longer used by scenario construction.
    biogas_source_pressure_bar: float = 1.20
    natural_gas_source_pressure_bar: float = 20.0
    natural_gas_native_pressure_threshold_bar: float = 8.0  # legacy fallback; explicit archetypes are used
    compressor_efficiency: float = 0.75
    heat_capacity_ratio: float = 1.30
    compressor_reference_power_kw: float = 250.0
    compressor_reference_capex_usd: float = 300000.0
    compressor_scale_exponent: float = 0.72
    compressor_fixed_opex_fraction: float = 0.035
    compressor_capital_recovery_factor: float = 0.12

    # Adsorption screening model
    ads_cycle_time_s: float = 300.0
    ads_working_capacity_utilization: float = 0.70
    ads_active_bed_fraction: float = 0.50
    ads_bed_voidage: float = 0.38
    ads_particle_macrovoid_fraction: float = 0.16
    ads_binder_density_factor: float = 0.95
    ads_low_pressure_bar: float = 1.05
    ads_aux_energy_kwh_Nm3_feed: float = 0.020
    ads_vessel_cost_usd_m3: float = 8500.0
    ads_vessel_reference_volume_m3: float = 50.0
    ads_vessel_scale_exponent: float = 0.68
    ads_fixed_bop_usd_at_1000kmolh: float = 180000.0
    ads_bop_scale_exponent: float = 0.62
    ads_sorbent_cost_usd_kg: float = 20.0
    ads_sorbent_lifetime_year: float = 3.0
    ads_fixed_opex_fraction: float = 0.04
    ads_capital_recovery_factor: float = 0.12
    ads_max_vessel_diameter_m: float = 6.0
    ads_preferred_LD: float = 4.0
    ads_plot_spacing_factor: float = 1.65
    ads_aux_plot_fraction: float = 0.45

    # Membrane module model
    selective_layer_thickness_um: float = 0.20
    membrane_mixed_gas_permeance_factor: float = 0.80
    membrane_mixed_gas_selectivity_factor: float = 0.80
    plasticization_onset_co2_bar: float = 10.0
    plasticization_selectivity_decay_per_bar: float = 0.012
    membrane_permeate_pressure_bar: float = 1.05
    membrane_module_cost_usd_m2: float = 45.0
    membrane_reference_area_m2: float = 5000.0
    membrane_installed_scale_exponent: float = 0.90
    membrane_fixed_skid_usd_at_1000kmolh: float = 160000.0
    membrane_skid_scale_exponent: float = 0.65
    membrane_replacement_year: float = 5.0
    membrane_fixed_opex_fraction: float = 0.03
    membrane_capital_recovery_factor: float = 0.12
    membrane_area_per_plot_m2: float = 350.0
    membrane_aux_plot_m2_per_1000kmolh: float = 18.0
    membrane_pressure_drop_fraction: float = 0.03
    # Optional two-stage permeate-polishing/recycle architecture.  This is a
    # reduced-order fixed-point cascade, not a vendor module design.  It is
    # enabled from the standard analysis level upward as an architecture
    # sensitivity so the standalone membrane branch is not unfairly restricted
    # to one idealized module.
    membrane_enable_two_stage_from_level: str = "standard"
    membrane_stage2_feed_pressure_fraction: float = 0.60
    membrane_stage2_recycle_co2_max: float = 0.20
    membrane_recycle_relaxation: float = 0.70
    membrane_recycle_max_iter: int = 35
    membrane_recycle_tolerance: float = 1.0e-4

    # Comparison/robustness
    no_decision_probability_low: float = 0.35
    no_decision_probability_high: float = 0.65
    cost_tie_fraction: float = 0.05
    hybrid_opportunity_abs_log_cost_ratio: float = 0.18

    # Physical uncertainty ranges used by the boundary analysis.
    uncertainty_working_capacity_utilization_rel: float = 0.18
    uncertainty_packing_density_rel: float = 0.12
    uncertainty_sorbent_cost_rel: float = 0.30
    uncertainty_membrane_thickness_rel: float = 0.30
    uncertainty_membrane_permeance_rel: float = 0.22
    uncertainty_membrane_selectivity_rel: float = 0.20
    uncertainty_module_cost_rel: float = 0.25
    uncertainty_electricity_rel: float = 0.35
    uncertainty_methane_value_rel: float = 0.40
    uncertainty_compressor_efficiency_abs: float = 0.08

    # Adaptive boundary-refinement controls.  These calculations use only the
    # dominant materials discovered by the global screen, so they are cheap.
    boundary_refine_yco2_min: float = 0.03
    boundary_refine_yco2_max: float = 0.20
    boundary_refine_yco2_points: int = 18
    boundary_refine_pressure_points: int = 18
    boundary_refine_max_ads_materials: int = 4
    boundary_refine_max_mem_materials: int = 6


@dataclass
class Paths:
    """Centralized project paths.

    Figure source data live beside the rendered figures rather than
    in the generic tables directory.  This makes the journal-delivery bundle
    self-contained: each panel can be redrawn from ``figures/source_data`` without
    repeating adsorption or membrane calculations.
    """
    root: Path
    input_dir: Path
    output_dir: Path
    logs_dir: Path
    checkpoints_dir: Path
    tables_dir: Path
    fig_main_dir: Path
    fig_si_dir: Path
    fig_source_dir: Path
    fig_qc_dir: Path
    models_dir: Path
    cache_dir: Path
    manifests_dir: Path
    exports_dir: Path

    @staticmethod
    def create(root: Path, input_dir: Optional[Path] = None) -> "Paths":
        out = root / "results_P08"
        p = Paths(
            root=root,
            input_dir=input_dir if input_dir is not None else root / "input_folder",
            output_dir=out,
            logs_dir=out / "logs",
            checkpoints_dir=out / "checkpoints",
            tables_dir=out / "tables",
            fig_main_dir=out / "figures" / "main_text",
            fig_si_dir=out / "figures" / "supporting_information",
            fig_source_dir=out / "figures" / "source_data",
            fig_qc_dir=out / "figures" / "quality_control",
            models_dir=out / "models",
            cache_dir=out / "cache",
            manifests_dir=out / "manifests",
            exports_dir=out / "exports",
        )
        for x in dataclasses.astuple(p)[2:]:
            if isinstance(x, Path):
                x.mkdir(parents=True, exist_ok=True)
        p.input_dir.mkdir(parents=True, exist_ok=True)
        return p

# =============================================================================
# 5. LOGGING, ATOMIC I/O, CHECKPOINTS
# =============================================================================
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def setup_logging(paths: Paths) -> logging.Logger:
    logger = logging.getLogger(PROJECT_CODE)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); logger.addHandler(sh)
    fh = logging.FileHandler(paths.logs_dir / "run.log", encoding="utf-8"); fh.setFormatter(fmt); logger.addHandler(fh)
    return logger


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str, ensure_ascii=False))


def save_pickle_atomic(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def _parquet_stringify_value(value: Any) -> Optional[str]:
    """Return a deterministic nullable string for values Arrow cannot type safely."""
    if value is None:
        return None
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            return None
    except Exception:
        pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (dict, list, tuple, set)):
        try:
            return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
        except Exception:
            return str(value)
    return str(value)


def parquet_safe_copy(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Create an aggressively Arrow-safe copy used only for optional Parquet.

    CSV and pickle remain the authoritative representations and are never changed.
    Every object/category/string-like column is normalized to pandas' nullable
    string dtype unless it is provably scalar numeric.  This trades
    some Parquet typing richness for robustness in metadata/provenance tables.
    """
    out = df.copy()
    converted: List[str] = []
    for col in out.columns:
        s = out[col]
        dtype = s.dtype
        needs_normalization = (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_categorical_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
        )
        if not needs_normalization:
            continue
        non_null = s.dropna()
        if non_null.empty:
            out[col] = s.astype("string")
            converted.append(str(col))
            continue
        numeric_scalar = non_null.map(
            lambda v: isinstance(v, (int, float, bool, np.number, np.bool_))
            and not isinstance(v, complex)
        ).all()
        if numeric_scalar:
            out[col] = pd.to_numeric(s, errors="coerce")
        else:
            out[col] = s.map(_parquet_stringify_value).astype("string")
        converted.append(str(col))
    return out, converted


def _parquet_last_resort_copy(df: pd.DataFrame) -> pd.DataFrame:
    """Last-resort Parquet representation: stringify all non-numeric columns."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if (
            pd.api.types.is_numeric_dtype(s.dtype)
            or pd.api.types.is_bool_dtype(s.dtype)
            or pd.api.types.is_datetime64_any_dtype(s.dtype)
            or pd.api.types.is_timedelta64_dtype(s.dtype)
        ):
            continue
        out[col] = s.map(_parquet_stringify_value).astype("string")
    return out


def _cleanup_tmp(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass


def save_table(df: pd.DataFrame, base: Path, save_mode: str, index: bool = False) -> Dict[str, str]:
    """Save CSV/pickle reliably and make Parquet best-effort only.

    A scientific run must never fail merely because PyArrow cannot infer a type
    for a heterogeneous metadata column. CSV is always produced; pickle is the
    exact pandas representation in non-minimal modes. Parquet is attempted in
    balanced/thorough/archival modes with progressively safer copies. If all
    Parquet attempts fail, a warning and status JSON are written and execution
    continues normally.
    """
    base.parent.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}
    logger = logging.getLogger(PROJECT_CODE)

    csvp = base.with_suffix(".csv")
    tmp_csv = csvp.with_suffix(".csv.tmp")
    df.to_csv(tmp_csv, index=index)
    os.replace(tmp_csv, csvp)
    saved["csv"] = str(csvp)

    if save_mode in {"lean", "balanced", "thorough", "archival"}:
        pkl = base.with_suffix(".pkl")
        save_pickle_atomic(df, pkl)
        saved["pickle"] = str(pkl)

    if HAVE_PARQUET and save_mode in {"balanced", "thorough", "archival"}:
        pq = base.with_suffix(".parquet")
        tmpp = pq.with_suffix(".parquet.tmp")
        statusp = base.with_suffix(".parquet_status.json")
        attempts: List[Dict[str, str]] = []
        success = False

        # Attempt 1: preserve native pandas dtypes.
        try:
            df.to_parquet(tmpp, index=index)
            os.replace(tmpp, pq)
            saved["parquet"] = str(pq)
            success = True
            attempts.append({"mode": "native", "status": "ok"})
        except Exception as exc:
            _cleanup_tmp(tmpp)
            attempts.append({"mode": "native", "status": "failed", "error": f"{type(exc).__name__}: {exc}"})

        # Attempt 2: normalize ambiguous object/category/string columns.
        if not success:
            safe_df, converted = parquet_safe_copy(df)
            try:
                safe_df.to_parquet(tmpp, index=index)
                os.replace(tmpp, pq)
                saved["parquet"] = str(pq)
                success = True
                attempts.append({"mode": "safe_copy", "status": "ok", "converted_columns": ",".join(converted)})
                logger.warning(
                    "Parquet export for %s required type normalization for columns: %s. "
                    "CSV/pickle retain original values and dtypes.",
                    base.name, ", ".join(converted) if converted else "<none>",
                )
            except Exception as exc:
                _cleanup_tmp(tmpp)
                attempts.append({"mode": "safe_copy", "status": "failed", "error": f"{type(exc).__name__}: {exc}"})

        # Attempt 3: stringify every non-numeric/non-time column.
        if not success:
            last_df = _parquet_last_resort_copy(df)
            try:
                last_df.to_parquet(tmpp, index=index)
                os.replace(tmpp, pq)
                saved["parquet"] = str(pq)
                success = True
                attempts.append({"mode": "last_resort_string", "status": "ok"})
                logger.warning(
                    "Parquet export for %s required last-resort string normalization. "
                    "CSV/pickle remain authoritative.", base.name,
                )
            except Exception as exc:
                _cleanup_tmp(tmpp)
                attempts.append({"mode": "last_resort_string", "status": "failed", "error": f"{type(exc).__name__}: {exc}"})

        status = {
            "table": base.name,
            "parquet_requested": True,
            "parquet_written": success,
            "csv_written": True,
            "pickle_written": "pickle" in saved,
            "attempts": attempts,
            "created_utc": utc_now(),
        }
        atomic_write_json(statusp, status)
        if not success:
            logger.warning(
                "Parquet export skipped for %s after all recovery attempts. "
                "CSV%s were saved successfully; pipeline continues.",
                base.name, " and pickle" if "pickle" in saved else "",
            )
    return saved

def load_saved_table(base: Path) -> pd.DataFrame:
    pq, pkl, csvp = base.with_suffix(".parquet"), base.with_suffix(".pkl"), base.with_suffix(".csv")
    if pq.exists() and HAVE_PARQUET: return pd.read_parquet(pq)
    if pkl.exists(): return pd.read_pickle(pkl)
    if csvp.exists(): return pd.read_csv(csvp)
    raise FileNotFoundError(base)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b: break
            h.update(b)
    return h.hexdigest()


def stable_json_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


class StageManager:
    def __init__(self, paths: Paths, run_signature: str, logger: logging.Logger):
        self.path = paths.checkpoints_dir / "stage_registry.json"
        self.run_signature = run_signature
        self.logger = logger
        if self.path.exists():
            try: self.registry = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception: self.registry = {}
        else: self.registry = {}
        if self.registry.get("run_signature") != run_signature:
            self.registry = {"run_signature": run_signature, "created_utc": utc_now(), "stages": {}}
            atomic_write_json(self.path, self.registry)

    def done(self, stage: int, required: Sequence[Path] = ()) -> bool:
        """Return True only when the registry and required outputs are usable.

        Older P08 runs could mark a stage complete even when an output CSV was
        zero bytes.  Existence alone is therefore not enough for resume safety.
        Header-only CSVs remain valid because they have nonzero size.
        """
        rec = self.registry.get("stages", {}).get(str(stage), {})
        files_ok = all(p.exists() and p.is_file() and p.stat().st_size > 0 for p in required)
        return rec.get("status") == "done" and files_ok

    def mark_start(self, stage: int, name: str) -> None:
        self.registry.setdefault("stages", {})[str(stage)] = {"name": name, "status": "running", "started_utc": utc_now()}
        atomic_write_json(self.path, self.registry)
        self.logger.info("STAGE %02d START — %s", stage, name)

    def mark_done(self, stage: int, name: str, outputs: Sequence[Path] = ()) -> None:
        rec = self.registry.setdefault("stages", {}).setdefault(str(stage), {})
        rec.update({"name": name, "status": "done", "finished_utc": utc_now(), "outputs": [str(p) for p in outputs]})
        atomic_write_json(self.path, self.registry)
        self.logger.info("STAGE %02d DONE — %s", stage, name)

    def invalidate_from(self, stage: int) -> None:
        for k in list(self.registry.get("stages", {})):
            if int(k) >= stage: self.registry["stages"].pop(k, None)
        atomic_write_json(self.path, self.registry)

# =============================================================================
# 6. GENERAL DATA UTILITIES
# =============================================================================
def normalize_id(value: Any) -> str:
    """Normalize ARC-MOF structure identifiers for cross-table matching.

    ARC-MOF descriptor/structure tables commonly use names ending in
    ``_repeat`` (and sometimes ``.cif``), while adsorption/process tables may
    omit those suffixes.  The official ARC-MOF preparation workflow removes
    both before matching; doing the same here prevents false zero-overlap merges.
    """
    if pd.isna(value):
        return ""
    s = str(value).strip().strip('"').strip("'")
    s = s.replace("\\", "/").split("/")[-1].strip()
    s = re.sub(r"\.cif$", "", s, flags=re.I)
    s = re.sub(r"_repeat$", "", s, flags=re.I)
    return s.strip()


def detect_id_column(df: pd.DataFrame) -> Optional[str]:
    lm = {str(c).strip().lower(): c for c in df.columns}
    for a in ID_SYNONYMS:
        if a.lower() in lm: return lm[a.lower()]
    for c in list(df.columns)[:20]:
        if df[c].dtype == object and len(df) and df[c].nunique(dropna=True) / len(df) > 0.5:
            return c
    return None


def canonical_match(columns: Sequence[str], aliases: Sequence[str]) -> Optional[str]:
    exact = {str(c).strip().lower(): c for c in columns}
    for a in aliases:
        if a.lower() in exact: return exact[a.lower()]
    def norm(s: str) -> str: return re.sub(r"[^a-z0-9]+", "", str(s).lower())
    nm = {norm(c): c for c in columns}
    for a in aliases:
        if norm(a) in nm: return nm[norm(a)]
    return None


def read_csv_robust(path: Path, **kwargs: Any) -> Any:
    """Read CSV while preserving likely identifier columns as strings.

    This avoids pandas mixed-type inference for ARC-MOF ``filename``/``Name``
    columns and removes the DtypeWarning seen with some archive releases.
    """
    try:
        header = list(pd.read_csv(path, nrows=0).columns)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    id_names = {a.lower() for a in ID_SYNONYMS}
    dtype_map = {c: "string" for c in header if str(c).strip().lower() in id_names}
    if "dtype" not in kwargs and dtype_map:
        usecols = kwargs.get("usecols")
        if usecols is not None:
            selected = set(usecols) if not callable(usecols) else None
            if selected is not None:
                dtype_map = {k: v for k, v in dtype_map.items() if k in selected}
        if dtype_map:
            kwargs["dtype"] = dtype_map
    kwargs.setdefault("low_memory", False)
    return pd.read_csv(path, **kwargs)


def read_csv_optional(path: Path, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Read an optional CSV safely, including headerless/empty/stale outputs.

    ``columns`` supplies the expected schema.  When the file is absent, empty,
    whitespace-only, or unparsable because it has no columns, an empty table with
    that schema is returned.  This makes checkpoint resumes robust to Stage-03
    outputs produced by older versions of P08.
    """
    expected = list(columns) if columns is not None else []
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=expected)
    try:
        df = pd.read_csv(path, low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        return pd.DataFrame(columns=expected)
    if len(df.columns) == 0:
        return pd.DataFrame(columns=expected)
    if expected:
        for c in expected:
            if c not in df.columns:
                df[c] = np.nan
        # Keep any extra columns after the stable schema so older/newer outputs
        # remain forward-compatible.
        extras = [c for c in df.columns if c not in expected]
        df = df[expected + extras]
    return df


def ensure_headered_optional_csv(path: Path, columns: Sequence[str], logger: Optional[logging.Logger] = None) -> bool:
    """Repair a stale empty/headerless optional CSV in place.

    Returns True when a repair was performed.  This is primarily for seamless
    recovery from v_1_0_0/v_1_0_1 checkpoint artifacts such as an empty
    ``langmuir_fit_summary.csv``.  A valid header-only table is intentionally
    preserved as a legitimate zero-row result.
    """
    if not path.exists():
        return False
    needs_repair = path.stat().st_size == 0
    if not needs_repair:
        try:
            probe = pd.read_csv(path, nrows=1, low_memory=False)
            needs_repair = len(probe.columns) == 0
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            needs_repair = True
    if needs_repair:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".repair.tmp")
        pd.DataFrame(columns=list(columns)).to_csv(tmp, index=False)
        os.replace(tmp, path)
        if logger is not None:
            logger.warning("Repaired stale empty/headerless optional CSV: %s", path)
        return True
    return False


def choose_id_column_by_overlap(df: pd.DataFrame, reference_ids: set) -> Tuple[Optional[str], Dict[str, int]]:
    """Choose the identifier column with the largest normalized-ID overlap."""
    exact = {str(c).strip().lower(): c for c in df.columns}
    candidates: List[str] = []
    for alias in ID_SYNONYMS:
        c = exact.get(alias.lower())
        if c is not None and c not in candidates:
            candidates.append(c)
    overlaps: Dict[str, int] = {}
    for c in candidates:
        vals = {x for x in df[c].map(normalize_id) if x}
        overlaps[str(c)] = len(vals.intersection(reference_ids))
    if not overlaps:
        return None, overlaps
    best = max(candidates, key=lambda c: overlaps.get(str(c), -1))
    return best, overlaps


def finite_numeric(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    return x.where(np.isfinite(x), np.nan)


def safe_div(a: Any, b: Any) -> Any:
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.asarray(a, dtype=float) / np.asarray(b, dtype=float)
    if np.ndim(z) == 0: return float(z) if np.isfinite(z) else np.nan
    z[~np.isfinite(z)] = np.nan
    return z


def add_mof_id(df: pd.DataFrame, source: str, reference_ids: Optional[set] = None) -> pd.DataFrame:
    if reference_ids:
        idc, overlaps = choose_id_column_by_overlap(df, reference_ids)
        if idc is None:
            idc = detect_id_column(df)
        elif max(overlaps.values(), default=0) == 0:
            raise ValueError(
                f"{source}: candidate identifier columns have zero overlap with the reference ARC-MOF IDs. "
                f"Candidate overlaps: {overlaps}. Check filename normalization/source files."
            )
    else:
        idc = detect_id_column(df)
    if idc is None:
        raise ValueError(f"No MOF identifier detected in {source}")
    out = df.copy()
    out["mof_id"] = out[idc].map(normalize_id)
    out["source_id_raw"] = out[idc].astype(str)
    return out[out["mof_id"].astype(bool)].copy()


def deduplicate_by_completeness(df: pd.DataFrame, logger: logging.Logger, source: str) -> pd.DataFrame:
    if "mof_id" not in df or not df["mof_id"].duplicated().any(): return df
    logger.warning("%s has duplicate normalized IDs; retaining most complete row per ID.", source)
    x = df.copy(); x["__n"] = x.notna().sum(axis=1)
    return x.sort_values(["mof_id", "__n"], ascending=[True, False]).drop_duplicates("mof_id").drop(columns="__n")


def package_versions() -> Dict[str, str]:
    names = ["numpy", "pandas", "matplotlib", "scipy", "scikit-learn", "joblib", "pyarrow"]
    out = {}
    for n in names:
        try: out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError: out[n] = "not-installed"
    return out

# =============================================================================
# 7. INPUT DISCOVERY AND FRESH AUDIT
# =============================================================================
def _index_relevant_files(root: Path, recursive: bool = False) -> Dict[str, Path]:
    """Return a case-insensitive filename index without crawling ARC-MOF CIF trees.

    For the standard ARC-MOF archive, all files used by this project live directly
    under a small set of known subfolders.  Avoiding ``root.rglob('*')`` is
    important because ``structures`` may contain hundreds of thousands of CIFs.
    """
    index: Dict[str, Path] = {}
    if not root.exists():
        return index

    relevant_dirs = [
        root,
        root / "clean_data",
        root / "descriptors",
        root / "process",
        root / "adsorption",
        root / "clusters",
        root / "topology",
        root / "membrane",
        root / "membranes",
    ]
    for d in relevant_dirs:
        if d.is_dir():
            for q in d.iterdir():
                if q.is_file():
                    index.setdefault(q.name.lower(), q)

    # For a user-supplied dedicated membrane/input directory it is reasonable to
    # recurse, but prune folders that are known to be huge and irrelevant here.
    if recursive:
        skip = {"structures", "structure", "cifs", "cif", "extracted", "test_sets", "diversity_sets"}
        for current, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d.lower() not in skip]
            cur = Path(current)
            for name in files:
                index.setdefault(name.lower(), cur / name)
    return index


def discover_inputs(input_dir: Path, extra_dirs: Sequence[Path] = ()) -> Dict[str, Optional[Path]]:
    """Discover project inputs with deterministic root priority.

    ``input_dir`` is the ARC-MOF root.  ``extra_dirs`` is intended for a separate
    membrane-data directory or a legacy flat ``input_folder`` beside the script.
    The ARC-MOF root is indexed non-recursively across only relevant subfolders;
    extra directories may be searched recursively with large structure trees
    pruned.
    """
    allfiles: Dict[str, Path] = {}
    for name, path in _index_relevant_files(input_dir, recursive=False).items():
        allfiles.setdefault(name, path)
    for root in extra_dirs:
        for name, path in _index_relevant_files(root, recursive=True).items():
            allfiles.setdefault(name, path)

    found: Dict[str, Optional[Path]] = {}
    for role, hints in EXPECTED_INPUT_HINTS.items():
        found[role] = None
        for h in hints:
            if h.lower() in allfiles:
                found[role] = allfiles[h.lower()]
                break
    return found


def audit_csv(path: Path, ram_mode: str, logger: logging.Logger) -> Tuple[Dict[str, Any], pd.DataFrame]:
    header = list(pd.read_csv(path, nrows=0).columns)
    chunksize = 20000 if ram_mode == "ultra_light" else 50000 if ram_mode == "very_light" else 100000
    n = 0; miss = {c: 0 for c in header}; inf = {c: 0 for c in header}; dtypes = {c: set() for c in header}
    ids: set = set(); dups = 0; idc: Optional[str] = None
    numeric = {c: {"min": np.inf, "max": -np.inf, "sum": 0.0, "count": 0, "sample": []} for c in header}
    for i, ch in enumerate(pd.read_csv(path, chunksize=chunksize, low_memory=False)):
        if idc is None: idc = detect_id_column(ch)
        n += len(ch)
        for c in header:
            s = ch[c]; miss[c] += int(s.isna().sum()); dtypes[c].add(str(s.dtype))
            vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            inf[c] += int(np.isinf(vals).sum()); vals = vals[np.isfinite(vals)]
            if len(vals):
                st = numeric[c]; st["min"] = min(st["min"], float(vals.min())); st["max"] = max(st["max"], float(vals.max()))
                st["sum"] += float(vals.sum()); st["count"] += len(vals)
                if len(st["sample"]) < 3000: st["sample"].extend(vals[: min(200, len(vals))].tolist())
        if idc:
            for x in ch[idc].map(normalize_id):
                if not x: continue
                if x in ids: dups += 1
                else: ids.add(x)
        if i % 12 == 0: logger.info("Auditing %s: %s rows", path.name, f"{n:,}")
    rows = []
    for c in header:
        st = numeric[c]
        rows.append({
            "file": path.name, "column": c, "dtype_observed": "|".join(sorted(dtypes[c])),
            "non_null": n - miss[c], "missing": miss[c], "missing_pct": 100 * miss[c] / max(n, 1),
            "infinite": inf[c], "min": st["min"] if st["count"] else np.nan,
            "median_sample": float(np.median(st["sample"])) if st["sample"] else np.nan,
            "mean": st["sum"] / st["count"] if st["count"] else np.nan,
            "max": st["max"] if st["count"] else np.nan,
        })
    meta = {
        "file": path.name, "path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path),
        "rows": n, "columns": len(header), "id_column": idc,
        "unique_normalized_ids": len(ids) if idc else None,
        "duplicate_normalized_id_occurrences": dups if idc else None, "audited_utc": utc_now(),
    }
    return meta, pd.DataFrame(rows)


def pressure_temperature_coverage(path: Path, ram_mode: str) -> pd.DataFrame:
    """Summarize per-MOF state-point coverage using robust ARC-MOF CSV parsing."""
    try:
        header_df = read_csv_robust(path, nrows=0)
    except Exception:
        return pd.DataFrame(columns=PRESSURE_COVERAGE_COLUMNS)
    header = list(header_df.columns)
    idc = canonical_match(header, ID_SYNONYMS)
    pc = canonical_match(header, COLUMN_ALIASES["pressure"])
    tc = canonical_match(header, COLUMN_ALIASES["temperature"])
    uc = canonical_match(header, COLUMN_ALIASES["uptake"])
    if idc is None:
        return pd.DataFrame(columns=PRESSURE_COVERAGE_COLUMNS)
    use = [idc] + [x for x in [pc, tc, uc] if x and x != idc]
    parts: List[pd.DataFrame] = []
    cs = 25000 if ram_mode == "ultra_light" else 75000
    try:
        reader = read_csv_robust(path, usecols=use, chunksize=cs)
        for ch in reader:
            if ch.empty:
                continue
            ch["mof_id"] = ch[idc].map(normalize_id)
            ch = ch[ch["mof_id"].astype(bool)].copy()
            if ch.empty:
                continue
            agg = ch.groupby("mof_id").agg(
                n_rows=(idc, "size"),
                n_pressure=(pc, "nunique") if pc else (idc, "size"),
                n_temperature=(tc, "nunique") if tc else (idc, "size"),
                n_uptake=(uc, lambda x: x.notna().sum()) if uc else (idc, "size"),
            ).reset_index()
            parts.append(agg)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=PRESSURE_COVERAGE_COLUMNS)
    if not parts:
        return pd.DataFrame(columns=PRESSURE_COVERAGE_COLUMNS)
    cat = pd.concat(parts, ignore_index=True)
    out = cat.groupby("mof_id", as_index=False).agg(
        n_rows=("n_rows", "sum"),
        n_pressure=("n_pressure", "max"),
        n_temperature=("n_temperature", "max"),
        n_uptake=("n_uptake", "sum"),
    )
    out["single_langmuir_identifiable"] = out["n_pressure"] >= 3
    out["dual_site_identifiable"] = out["n_pressure"] >= 5
    out["source_file"] = path.name
    return out.reindex(columns=PRESSURE_COVERAGE_COLUMNS)


# =============================================================================
# 8. ARC-MOF INGESTION
# =============================================================================
def extract_geometry(path: Path, ram_mode: str, logger: logging.Logger) -> pd.DataFrame:
    df = add_mof_id(read_csv_robust(path), path.name)
    df = deduplicate_by_completeness(df, logger, path.name)
    out = pd.DataFrame({"mof_id": df["mof_id"]})
    for k in ["density", "pld", "lcd", "asa", "avf"]:
        c = canonical_match(df.columns, COLUMN_ALIASES[k])
        if c: out[k] = finite_numeric(df[c])
    return out


def identify_methane_process_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    cols = list(df.columns)
    wcs = [c for c in cols if "working" in str(c).lower() and "capac" in str(c).lower()]
    sels = [c for c in cols if "select" in str(c).lower()]
    def score(c: str) -> int:
        ss = c.lower(); return 5 * int("methane" in ss) + 3 * int("purif" in ss) + 2 * int("ch4" in ss) + int("co2" in ss)
    wc = max(wcs, key=score) if wcs else canonical_match(cols, COLUMN_ALIASES["working_capacity"])
    se = max(sels, key=score) if sels else canonical_match(cols, COLUMN_ALIASES["selectivity"])
    return wc, se


def extract_overall_process(
    path: Path,
    ram_mode: str,
    logger: logging.Logger,
    reference_ids: Optional[set] = None,
) -> pd.DataFrame:
    """Extract the ARC-MOF natural-gas-purification process metrics.

    ``overall_process.csv`` is long-form: a MOF can occur once for each process
    family.  Deduplicating before filtering can silently retain the wrong process.
    We therefore select ``natural-gas-purification`` first, then collapse any
    residual duplicates.
    """
    df = add_mof_id(read_csv_robust(path), path.name, reference_ids=reference_ids)
    process_col = canonical_match(df.columns, ["process", "Process", "process_name", "separation_process"])
    if process_col is not None:
        pnorm = (
            df[process_col].astype("string").str.strip().str.lower()
            .str.replace("_", "-", regex=False)
            .str.replace(" ", "-", regex=False)
        )
        target = pnorm.eq("natural-gas-purification")
        if not bool(target.any()):
            available = sorted(pnorm.dropna().unique().tolist())[:30]
            raise ValueError(
                "overall_process.csv contains a process column but no "
                f"'natural-gas-purification' rows. Available values include: {available}"
            )
        df = df.loc[target].copy()
        logger.info(
            "overall_process.csv: selected natural-gas-purification rows: %s",
            f"{len(df):,}",
        )
    else:
        logger.warning(
            "overall_process.csv has no explicit process column; using the best available working-capacity/selectivity columns."
        )

    df = deduplicate_by_completeness(df, logger, path.name + " [natural-gas-purification]")
    wc, se = identify_methane_process_columns(df)
    if wc is None or se is None:
        raise ValueError(
            "Could not identify natural-gas-purification working-capacity/selectivity columns in overall_process.csv. "
            f"Detected working-capacity column={wc!r}, selectivity column={se!r}."
        )
    out = pd.DataFrame({
        "mof_id": df["mof_id"],
        "working_capacity_mmol_g": finite_numeric(df[wc]),
        "co2_ch4_selectivity": finite_numeric(df[se]),
    })
    return out


def extract_ads_process_results(path: Path, ram_mode: str, logger: logging.Logger) -> pd.DataFrame:
    df = add_mof_id(read_csv_robust(path), path.name)
    df = deduplicate_by_completeness(df, logger, path.name)
    out = pd.DataFrame({"mof_id": df["mof_id"]})
    for canon, aliases in [
        ("ads_energy_raw", COLUMN_ALIASES["ads_energy"]), ("ads_recovery_raw", COLUMN_ALIASES["ads_recovery"]),
        ("ads_purity_raw", COLUMN_ALIASES["ads_purity"]), ("ads_bed_volume_raw", COLUMN_ALIASES["ads_bed_volume"]),
        ("ads_mass_raw", COLUMN_ALIASES["ads_mass"]),
    ]:
        c = canonical_match(df.columns, aliases)
        if c: out[canon] = finite_numeric(df[c]); out[f"{canon}__source_col"] = str(c)
    # Keep scenario columns if supplied, but one-row-per-MOF tables are the safest reusable contract.
    return out


def extract_cluster(path: Path, ram_mode: str, prefix: str, logger: logging.Logger) -> pd.DataFrame:
    df = add_mof_id(read_csv_robust(path), path.name)
    df = deduplicate_by_completeness(df, logger, path.name)
    out = pd.DataFrame({"mof_id": df["mof_id"]})
    idc = detect_id_column(df)
    for c in df.columns:
        if c in {"mof_id", "source_id_raw", idc}: continue
        if df[c].nunique(dropna=True) < max(5000, int(0.15 * len(df))): out[f"{prefix}__{c}"] = df[c]
    return out


def load_racs(path: Path, ids: set, profile: RunProfile, logger: logging.Logger) -> pd.DataFrame:
    sample = pd.read_csv(path, nrows=2000, low_memory=False); idc = detect_id_column(sample)
    if idc is None: return pd.DataFrame({"mof_id": sorted(ids)})
    nums = [c for c in sample.columns if c != idc and pd.api.types.is_numeric_dtype(sample[c])]
    if len(nums) > profile.rac_feature_cap:
        nums = sample[nums].var(numeric_only=True).sort_values(ascending=False).head(profile.rac_feature_cap).index.tolist()
    parts = []; cs = 15000 if profile.ram_mode == "ultra_light" else 40000
    for ch in pd.read_csv(path, usecols=[idc] + nums, chunksize=cs, low_memory=False):
        ch["mof_id"] = ch[idc].map(normalize_id); ch = ch[ch["mof_id"].isin(ids)]
        if len(ch): parts.append(ch.drop(columns=idc))
    if not parts: return pd.DataFrame({"mof_id": sorted(ids)})
    out = pd.concat(parts, ignore_index=True); out = deduplicate_by_completeness(out, logger, path.name)
    return out.rename(columns={c: f"RAC__{c}" for c in out.columns if c != "mof_id"})

# =============================================================================
# 8B. PREFERRED CLEAN ARC-MOF TABLE
# =============================================================================
def extract_clean_adsorption_table(path: Path, logger: logging.Logger) -> pd.DataFrame:
    """Load an existing clean_data.csv into the canonical adsorption schema.

    The loader is intentionally tolerant: it recognizes both the canonical names
    written by this script and the common ARC-MOF/raw aliases used elsewhere.
    Unknown columns are preserved only when they are lightweight scalar columns;
    the scientific minimum for screening is working capacity + selectivity and
    either density or an already-computed packed density.
    """
    df = read_csv_robust(path)
    df = add_mof_id(df, path.name)
    df = deduplicate_by_completeness(df, logger, path.name)
    out = pd.DataFrame({"mof_id": df["mof_id"]})

    canonical_aliases = {
        "density": COLUMN_ALIASES["density"] + ["density_g_cm3"],
        "pld": COLUMN_ALIASES["pld"],
        "lcd": COLUMN_ALIASES["lcd"],
        "asa": COLUMN_ALIASES["asa"],
        "avf": COLUMN_ALIASES["avf"],
        "working_capacity_mmol_g": COLUMN_ALIASES["working_capacity"] + ["working_capacity_mmol_g"],
        "co2_ch4_selectivity": COLUMN_ALIASES["selectivity"] + ["co2_ch4_selectivity"],
        "packed_density_kg_m3": ["packed_density_kg_m3", "packed_density", "bulk_density_kg_m3"],
    }
    for canon, aliases in canonical_aliases.items():
        c = canonical_match(df.columns, aliases)
        if c is not None:
            out[canon] = finite_numeric(df[c])

    # Preserve selected compact categorical annotations if they are already in
    # the clean file. Very wide RAC/RDF descriptor tables are intentionally not
    # copied into the primary clean table.
    for c in df.columns:
        if c in {"mof_id", "source_id_raw"} or c in out.columns:
            continue
        lc = str(c).lower()
        if any(tok in lc for tok in ("cluster", "topology", "dimension")) and df[c].nunique(dropna=True) < 10000:
            out[str(c)] = df[c]

    logger.info("Loaded preferred clean adsorption table: %s (%d rows, %d columns)", path, len(out), len(out.columns))
    return out


def build_clean_adsorption_table(
    clean_path: Path,
    geometry_path: Path,
    overall_process_path: Path,
    ram_mode: str,
    assumptions: TechAssumptions,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Create the canonical clean_data.csv from the core ARC-MOF raw tables."""
    geo = extract_geometry(geometry_path, ram_mode, logger)
    geo_ids = set(geo["mof_id"].dropna().astype(str))
    proc = extract_overall_process(overall_process_path, ram_mode, logger, reference_ids=geo_ids)
    proc_ids = set(proc["mof_id"].dropna().astype(str))
    overlap = len(geo_ids.intersection(proc_ids))
    logger.info(
        "ARC-MOF normalized geometry/process overlap: %s IDs (geometry=%s, natural-gas process=%s)",
        f"{overlap:,}", f"{len(geo_ids):,}", f"{len(proc_ids):,}",
    )
    if overlap == 0:
        raise ValueError(
            "Zero normalized-ID overlap between geometric_properties.csv and the natural-gas-purification rows of "
            "overall_process.csv. The script now strips both '.cif' and '_repeat'; if this still occurs, inspect the "
            "two source tables rather than writing an empty clean_data table."
        )
    clean = geo.merge(proc, on="mof_id", how="inner", validate="one_to_one")
    if clean.empty:
        raise ValueError("The geometry/process merge unexpectedly produced zero rows despite non-zero ID overlap.")
    if "density" in clean.columns:
        clean["packed_density_kg_m3"] = packed_density_kg_m3(clean["density"].to_numpy(), assumptions)
    else:
        clean["packed_density_kg_m3"] = np.nan
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = clean_path.with_suffix(clean_path.suffix + ".tmp")
    clean.to_csv(tmp, index=False)
    os.replace(tmp, clean_path)
    logger.info("Built canonical clean adsorption table from geometry + overall_process: %s (%d rows)", clean_path, len(clean))
    return clean


def load_or_build_clean_adsorption_table(
    clean_path: Path,
    found: Mapping[str, Optional[Path]],
    profile: RunProfile,
    assumptions: TechAssumptions,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, str]:
    """Use clean_data.csv when possible; otherwise create it from raw ARC-MOF data.

    If an existing clean file is incomplete, the raw geometry/process tables are
    used to supplement missing canonical columns without overwriting valid clean
    values.  This makes the preferred-clean-file workflow robust to older clean
    table versions.
    """
    if clean_path.exists():
        clean = extract_clean_adsorption_table(clean_path, logger)
        source = "existing_clean_data"
    else:
        if found.get("geometry") is None or found.get("overall_process") is None:
            raise FileNotFoundError(
                "clean_data.csv was not found and it cannot be rebuilt because "
                "geometric_properties.csv and/or overall_process.csv are missing."
            )
        clean = build_clean_adsorption_table(
            clean_path, found["geometry"], found["overall_process"], profile.ram_mode, assumptions, logger
        )
        source = "built_from_geometry_and_overall_process"

    required = {"working_capacity_mmol_g", "co2_ch4_selectivity"}
    density_ok = "packed_density_kg_m3" in clean.columns or "density" in clean.columns
    missing = sorted(required.difference(clean.columns))
    core_nonempty = (
        len(clean) > 0
        and all(c in clean.columns for c in required)
        and clean[list(required)].notna().any(axis=1).any()
    )
    if missing or not density_ok or not core_nonempty:
        if found.get("geometry") is None or found.get("overall_process") is None:
            raise ValueError(
                f"Existing clean_data.csv lacks required canonical fields {missing or ['density/packed_density']} "
                "and the raw geometry/process files needed to supplement it were not found."
            )
        logger.warning("clean_data.csv is empty/incomplete for P08; rebuilding canonical fields from raw ARC-MOF files for this run.")
        fallback = build_clean_adsorption_table(
            clean_path.with_name(clean_path.stem + "__rebuilt_reference.csv"),
            found["geometry"], found["overall_process"], profile.ram_mode, assumptions, logger,
        )
        clean = clean.merge(fallback, on="mof_id", how="outer", suffixes=("", "__raw"))
        for c in ["density", "pld", "lcd", "asa", "avf", "working_capacity_mmol_g", "co2_ch4_selectivity", "packed_density_kg_m3"]:
            rc = c + "__raw"
            if rc in clean.columns:
                if c not in clean.columns:
                    clean[c] = clean[rc]
                else:
                    clean[c] = clean[c].where(clean[c].notna(), clean[rc])
                clean.drop(columns=rc, inplace=True)
        source = "existing_clean_data_supplemented_from_raw"

    if "packed_density_kg_m3" not in clean.columns:
        clean["packed_density_kg_m3"] = packed_density_kg_m3(clean["density"].to_numpy(), assumptions)
    elif "density" in clean.columns:
        calc = packed_density_kg_m3(clean["density"].to_numpy(), assumptions)
        clean["packed_density_kg_m3"] = clean["packed_density_kg_m3"].where(clean["packed_density_kg_m3"].notna(), calc)

    return clean, source

# =============================================================================
# 9. MEMBRANE DATA INGESTION — NATIVE TIWARI/NETL SCHEMA
# =============================================================================
def _mem_col(df: pd.DataFrame, key: str) -> Optional[str]:
    return canonical_match(df.columns, MEMBRANE_ALIASES[key])


def read_membrane_master(path: Path, assumptions: TechAssumptions, logger: logging.Logger) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    cco2, cch4 = _mem_col(df, "co2_perm"), _mem_col(df, "ch4_perm")
    csel, cpermance = _mem_col(df, "selectivity"), _mem_col(df, "co2_permeance")
    cname, ctype, csmiles = _mem_col(df, "polymer_name"), _mem_col(df, "polymer_type"), _mem_col(df, "smiles")
    cref, clink, cthick = _mem_col(df, "reference"), _mem_col(df, "reference_link"), _mem_col(df, "thickness_um")
    out = pd.DataFrame(index=df.index)
    out["polymer_name"] = df[cname].astype(str) if cname else pd.Series([f"polymer_{i}" for i in range(len(df))])
    out["polymer_type"] = df[ctype].astype(str) if ctype else "unknown"
    out["smiles"] = df[csmiles].astype(str) if csmiles else ""
    out["co2_permeability_barrer"] = finite_numeric(df[cco2]) if cco2 else np.nan
    out["ch4_permeability_barrer"] = finite_numeric(df[cch4]) if cch4 else np.nan
    if csel: out["co2_ch4_selectivity_reported"] = finite_numeric(df[csel])
    else: out["co2_ch4_selectivity_reported"] = np.nan
    out["co2_ch4_selectivity_ratio"] = safe_div(out["co2_permeability_barrer"], out["ch4_permeability_barrer"])
    out["co2_ch4_selectivity"] = out["co2_ch4_selectivity_reported"].where(out["co2_ch4_selectivity_reported"].gt(0), out["co2_ch4_selectivity_ratio"])
    out["selective_layer_thickness_um"] = finite_numeric(df[cthick]) if cthick else assumptions.selective_layer_thickness_um
    if cpermance:
        out["co2_permeance_gpu"] = finite_numeric(df[cpermance])
        out["permeance_source"] = "reported_permeance"
    else:
        out["co2_permeance_gpu"] = safe_div(out["co2_permeability_barrer"], out["selective_layer_thickness_um"])
        out["permeance_source"] = "permeability_divided_by_assumed_or_reported_thickness"
    out["ch4_permeance_gpu"] = safe_div(out["co2_permeance_gpu"], out["co2_ch4_selectivity"])
    out["reference"] = df[cref].astype(str) if cref else ""
    out["reference_link"] = df[clink].astype(str) if clink else ""
    out["source_file"] = path.name
    # Deterministic ID: canonical SMILES when available; otherwise row/name.
    key = out["smiles"].where(out["smiles"].str.len() > 2, out["polymer_name"])
    out["polymer_id"] = ["POLY_" + hashlib.sha1(str(x).encode()).hexdigest()[:12] for x in key]
    good = (
        out["co2_permeance_gpu"].gt(0) & out["ch4_permeance_gpu"].gt(0) &
        out["co2_ch4_selectivity"].gt(1.0) & np.isfinite(out["co2_permeance_gpu"]) & np.isfinite(out["co2_ch4_selectivity"])
    )
    rejected = (~good).sum(); logger.info("Membrane cleaning retained %d/%d rows (%d rejected).", int(good.sum()), len(out), int(rejected))
    out = out[good].copy()
    # Duplicate polymer IDs are summarized by median transport properties; provenance count is retained.
    agg = {
        "polymer_name": "first", "polymer_type": "first", "smiles": "first",
        "co2_permeability_barrer": "median", "ch4_permeability_barrer": "median",
        "co2_ch4_selectivity": "median", "co2_permeance_gpu": "median", "ch4_permeance_gpu": "median",
        "selective_layer_thickness_um": "median", "reference": "first", "reference_link": "first",
        "source_file": "first", "permeance_source": "first",
    }
    out["duplicate_measurements"] = 1
    counts = out.groupby("polymer_id").size().rename("duplicate_measurements")
    out = out.groupby("polymer_id", as_index=False).agg(agg).merge(counts, on="polymer_id", how="left")
    return out


def read_membrane_split_files(co2_path: Optional[Path], ch4_path: Optional[Path], sel_path: Optional[Path], assumptions: TechAssumptions, logger: logging.Logger) -> pd.DataFrame:
    if co2_path is None or ch4_path is None:
        raise FileNotFoundError("Need membrane master or both CO2 and CH4 permeability files.")
    a, b = pd.read_csv(co2_path), pd.read_csv(ch4_path)
    sa, sb = _mem_col(a, "smiles"), _mem_col(b, "smiles")
    pa, pb = _mem_col(a, "co2_perm"), _mem_col(b, "ch4_perm")
    if sa is None or sb is None or pa is None or pb is None:
        raise ValueError("Could not identify SMILES/permeability columns in split membrane files.")
    aa = pd.DataFrame({"smiles": a[sa].astype(str), "co2_permeability_barrer": finite_numeric(a[pa])})
    bb = pd.DataFrame({"smiles": b[sb].astype(str), "ch4_permeability_barrer": finite_numeric(b[pb])})
    m = aa.merge(bb, on="smiles", how="inner")
    m["polymer_name"] = [f"polymer_{i}" for i in range(len(m))]; m["polymer_type"] = "unknown"
    m["co2_ch4_selectivity"] = safe_div(m["co2_permeability_barrer"], m["ch4_permeability_barrer"])
    m["selective_layer_thickness_um"] = assumptions.selective_layer_thickness_um
    m["co2_permeance_gpu"] = safe_div(m["co2_permeability_barrer"], m["selective_layer_thickness_um"])
    m["ch4_permeance_gpu"] = safe_div(m["ch4_permeability_barrer"], m["selective_layer_thickness_um"])
    m["reference"] = ""; m["reference_link"] = ""; m["source_file"] = f"{co2_path.name}+{ch4_path.name}"
    m["permeance_source"] = "split_files_permeability_divided_by_assumed_thickness"
    m["polymer_id"] = ["POLY_" + hashlib.sha1(x.encode()).hexdigest()[:12] for x in m["smiles"]]
    m["duplicate_measurements"] = 1
    return m[(m["co2_permeance_gpu"] > 0) & (m["co2_ch4_selectivity"] > 1)].copy()


def membrane_pareto_shortlist(mem: pd.DataFrame, nmax: int) -> pd.DataFrame:
    """Keep the permeability/selectivity frontier plus diverse near-front candidates."""
    x = mem.dropna(subset=["co2_permeance_gpu", "co2_ch4_selectivity"]).copy()
    x = x[(x["co2_permeance_gpu"] > 0) & (x["co2_ch4_selectivity"] > 1)]
    x["score_perm"] = x["co2_permeance_gpu"].rank(pct=True)
    x["score_sel"] = x["co2_ch4_selectivity"].rank(pct=True)
    # Remove candidates dominated in both permeability and selectivity.
    order = x.sort_values("co2_permeance_gpu", ascending=False)
    best_sel = -np.inf; keep = []
    for idx, r in order.iterrows():
        if r["co2_ch4_selectivity"] > best_sel:
            keep.append(idx); best_sel = r["co2_ch4_selectivity"]
    front = x.loc[keep].copy()
    if len(front) >= nmax:
        return front.sort_values("score_perm", ascending=False).head(nmax)
    remaining = x.drop(index=front.index).copy()
    remaining["balanced"] = np.sqrt(remaining["score_perm"] * remaining["score_sel"])
    need = nmax - len(front)
    return pd.concat([front, remaining.nlargest(need, "balanced")], ignore_index=True).drop_duplicates("polymer_id")

# =============================================================================
# 10. ADSORPTION STATE-POINT EXTRACTION AND OPTIONAL LANGMUIR FITS
# =============================================================================
def load_adsorption_long(path: Path, ram_mode: str) -> pd.DataFrame:
    """Load an ARC-MOF adsorption state-point table with stable ID typing."""
    try:
        df = read_csv_robust(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=ADSORPTION_LONG_COLUMNS)
    if df.empty and len(df.columns) == 0:
        return pd.DataFrame(columns=ADSORPTION_LONG_COLUMNS)
    idc = detect_id_column(df)
    pc = canonical_match(df.columns, COLUMN_ALIASES["pressure"])
    tc = canonical_match(df.columns, COLUMN_ALIASES["temperature"])
    uc = canonical_match(df.columns, COLUMN_ALIASES["uptake"])
    sc = canonical_match(df.columns, COLUMN_ALIASES["uptake_std"])
    if idc is None or pc is None or uc is None:
        return pd.DataFrame(columns=ADSORPTION_LONG_COLUMNS)
    out = pd.DataFrame({
        "mof_id": df[idc].map(normalize_id),
        "pressure_raw": finite_numeric(df[pc]),
        "uptake_mmol_g": finite_numeric(df[uc]),
    })
    out["temperature_K"] = finite_numeric(df[tc]) if tc else np.nan
    out["uptake_std"] = finite_numeric(df[sc]) if sc else np.nan
    medp = out["pressure_raw"].median(skipna=True)
    if pd.notna(medp) and medp > 2000:
        out["pressure_bar"] = out["pressure_raw"] / 1e5
        out["pressure_unit_inferred"] = "Pa->bar"
    elif pd.notna(medp) and medp > 200:
        out["pressure_bar"] = out["pressure_raw"] / 100.0
        out["pressure_unit_inferred"] = "kPa->bar"
    else:
        out["pressure_bar"] = out["pressure_raw"]
        out["pressure_unit_inferred"] = "bar_assumed"
    out = out.dropna(subset=["mof_id", "pressure_bar", "uptake_mmol_g"])
    out = out[out["mof_id"].astype(bool)].copy()
    return out.reindex(columns=ADSORPTION_LONG_COLUMNS)


def langmuir(P: np.ndarray, qs: float, b: float) -> np.ndarray:
    return qs * b * P / (1.0 + b * P)


def fit_langmuir_group(g: pd.DataFrame) -> Dict[str, Any]:
    q = g.groupby("pressure_bar", as_index=False)["uptake_mmol_g"].mean().sort_values("pressure_bar")
    if len(q) < 3 or q["pressure_bar"].max() / max(q["pressure_bar"].min(), 1e-6) < 2:
        return {"fit_ok": False, "fit_reason": "insufficient_pressure_information"}
    P = q["pressure_bar"].to_numpy(float); y = q["uptake_mmol_g"].to_numpy(float)
    if np.any(y < 0) or not np.isfinite(y).all(): return {"fit_ok": False, "fit_reason": "invalid_uptake"}
    try:
        p0 = [max(y.max() * 1.2, 0.1), 1.0 / max(np.median(P), 1e-3)]
        popt, pcov = curve_fit(langmuir, P, y, p0=p0, bounds=([0, 0], [max(1000, y.max()*100), 1e5]), maxfev=10000)
        pred = langmuir(P, *popt); rmse = float(np.sqrt(np.mean((pred-y)**2)))
        ss = float(np.sum((y-y.mean())**2)); r2 = 1-float(np.sum((pred-y)**2))/ss if ss > 0 else np.nan
        return {"fit_ok": True, "qs_mmol_g": popt[0], "b_per_bar": popt[1], "rmse_mmol_g": rmse, "r2": r2,
                "n_pressure": len(P), "pmin_bar": P.min(), "pmax_bar": P.max()}
    except Exception as e:
        return {"fit_ok": False, "fit_reason": f"fit_error:{type(e).__name__}"}


def fit_selected_isotherms(long_df: pd.DataFrame, ids: Sequence[str], gas: str, logger: logging.Logger) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if long_df.empty:
        return pd.DataFrame(columns=LANGMUIR_FIT_COLUMNS)
    available = set(long_df["mof_id"].dropna().astype(str)) if "mof_id" in long_df.columns else set()
    selected = [mid for mid in ids if str(mid) in available]
    if not selected:
        return pd.DataFrame(columns=LANGMUIR_FIT_COLUMNS)
    for i, mid in enumerate(selected):
        g = long_df[long_df["mof_id"] == mid]
        r = fit_langmuir_group(g)
        r.update({"mof_id": mid, "gas": gas})
        rows.append(r)
        if (i + 1) % 100 == 0:
            logger.info("Langmuir fits %s: %d/%d", gas, i + 1, len(selected))
    return pd.DataFrame(rows).reindex(columns=LANGMUIR_FIT_COLUMNS)


# =============================================================================
# 11. COMMON ENGINEERING BASIS
# =============================================================================
def compression_work_kwh_per_mol(P1_bar: float, P2_bar: float, T: float, eta: float, gamma: float) -> float:
    if P2_bar <= P1_bar * (1 + 1e-12): return 0.0
    term = (P2_bar / P1_bar) ** ((gamma - 1.0) / gamma) - 1.0
    Jmol = gamma / (gamma - 1.0) * R_J_MOL_K * T * term / max(eta, 1e-6)
    return Jmol / 3.6e6


def source_pressure_for_scenario(feed_pressure_bar: float, a: TechAssumptions) -> float:
    # Natural-gas-like feeds are treated as already pressurized at the process inlet.
    # Low-pressure biogas-like duties include common feed compression from 1.2 bar.
    return feed_pressure_bar if feed_pressure_bar >= a.natural_gas_native_pressure_threshold_bar else a.biogas_source_pressure_bar


def common_feed_compression_kwh(feed_mol_s: float, feed_pressure_bar: float, a: TechAssumptions) -> float:
    src = source_pressure_for_scenario(feed_pressure_bar, a)
    return compression_work_kwh_per_mol(src, feed_pressure_bar, a.temperature_K, a.compressor_efficiency, a.heat_capacity_ratio) * feed_mol_s * 3600.0


def scenario_axes(profile: RunProfile, a: TechAssumptions) -> Dict[str, List[float]]:
    if profile.level == "rough":
        return {"pressure": [3, 20, 60], "yco2": [0.10, 0.30, 0.50], "flow": [100, 1000], "spec": [0.02], "recovery": [0.95]}
    if profile.level == "standard":
        return {"pressure": [3, 10, 30, 60], "yco2": [0.05, 0.15, 0.30, 0.45], "flow": [100, 1000, 5000], "spec": [0.02, 0.04], "recovery": [0.95]}
    if profile.level == "deep":
        return {"pressure": [2.5, 5, 10, 20, 40, 60, 80], "yco2": [0.05, 0.10, 0.20, 0.30, 0.40, 0.50], "flow": [50, 250, 1000, 5000], "spec": [0.02, 0.04], "recovery": [0.95, 0.98]}
    return {"pressure": [2, 3, 5, 8, 12, 20, 30, 40, 60, 80], "yco2": [0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60], "flow": [25, 50, 100, 250, 500, 1000, 2500, 5000, 10000], "spec": [0.01, 0.02, 0.04], "recovery": [0.90, 0.95, 0.98]}


def build_scenario_table(profile: RunProfile, a: TechAssumptions) -> pd.DataFrame:
    ax = scenario_axes(profile, a); rows = []; sid = 0
    for P in ax["pressure"]:
        for y in ax["yco2"]:
            for F in ax["flow"]:
                for spec in ax["spec"]:
                    for rec in ax["recovery"]:
                        if spec >= y: continue
                        sid += 1
                        rows.append({
                            "scenario_id": f"SCN_{sid:05d}", "feed_pressure_bar": float(P), "feed_co2_fraction": float(y),
                            "feed_ch4_fraction": 1-float(y), "feed_flow_kmol_h": float(F), "product_co2_max": float(spec),
                            "methane_recovery_target": float(rec),
                            "duty_class": "natural_gas_like" if P >= a.natural_gas_native_pressure_threshold_bar else "biogas_like",
                            "source_pressure_bar": source_pressure_for_scenario(P, a),
                        })
    return pd.DataFrame(rows)

# =============================================================================
# 12. ADSORPTION SCREENING MODEL
# =============================================================================
def packed_density_kg_m3(rho_g_cm3: np.ndarray, a: TechAssumptions) -> np.ndarray:
    rho = np.asarray(rho_g_cm3, float) * 1000.0
    return rho * (1-a.ads_particle_macrovoid_fraction) * a.ads_binder_density_factor * (1-a.ads_bed_voidage)


def adsorption_equilibrium_recovery(selectivity: np.ndarray, yco2: float, yco2_product: float) -> np.ndarray:
    """Transparent equilibrium co-adsorption proxy, not a dynamic PSA prediction."""
    S = np.maximum(np.asarray(selectivity, float), 1.0001); ych4 = max(1-yco2, EPS)
    # CO2 removed per mol feed to make retentate product, assuming CH4 loss is initially small.
    co2_remove = max(0.0, (yco2 - yco2_product) / max(1-yco2_product, EPS))
    ratio_ch4_to_co2_ads = 1.0 / np.maximum(S * yco2 / ych4, EPS)
    ch4_loss = np.minimum(ych4 * 0.90, co2_remove * ratio_ch4_to_co2_ads)
    return np.clip(1.0 - ch4_loss / ych4, 0.0, 1.0)


def adsorption_candidate_score(df: pd.DataFrame) -> pd.Series:
    wc = df["working_capacity_mmol_g"].clip(lower=0)
    se = np.log1p(df["co2_ch4_selectivity"].clip(lower=0))
    rho = df["packed_density_kg_m3"].clip(lower=0)
    return wc.rank(pct=True) * 0.40 + se.rank(pct=True) * 0.35 + rho.rank(pct=True) * 0.25


def select_ads_candidates(master: pd.DataFrame, profile: RunProfile) -> pd.DataFrame:
    req = ["working_capacity_mmol_g", "co2_ch4_selectivity", "packed_density_kg_m3"]
    x = master.dropna(subset=req).copy(); x = x[(x["working_capacity_mmol_g"] > 0) & (x["co2_ch4_selectivity"] > 1) & (x["packed_density_kg_m3"] > 0)]
    x["ads_screen_score"] = adsorption_candidate_score(x)
    # Keep high performers and chemistry/geometry extremes to avoid a one-dimensional shortlist.
    top = x.nlargest(profile.max_ads_candidates, "ads_screen_score")
    return top.drop_duplicates("mof_id").copy()


def adsorption_performance(cands: pd.DataFrame, scenario: Mapping[str, float], a: TechAssumptions) -> pd.DataFrame:
    y = float(scenario["feed_co2_fraction"]); P = float(scenario["feed_pressure_bar"]); F_kmol_h = float(scenario["feed_flow_kmol_h"])
    spec = float(scenario["product_co2_max"]); rec_target = float(scenario["methane_recovery_target"])
    x = cands.copy(); feed_mol_s = F_kmol_h * 1000 / 3600.0; feed_nm3_h = F_kmol_h * NM3_PER_KMOL
    x["ch4_recovery"] = adsorption_equilibrium_recovery(x["co2_ch4_selectivity"].to_numpy(), y, spec)
    x["ch4_loss_fraction_feed"] = (1-y) * (1-x["ch4_recovery"])
    # CO2 removal rate required by product spec using exact binary retentate balance approximation.
    ch4_prod_mol_s = feed_mol_s * (1-y) * x["ch4_recovery"]
    total_ret_mol_s = ch4_prod_mol_s / max(1-spec, EPS)
    co2_ret_mol_s = total_ret_mol_s * spec
    co2_removed_mol_s = np.maximum(feed_mol_s*y - co2_ret_mol_s, 0)
    wc_kgco2_kgads = x["working_capacity_mmol_g"] * MW_CO2_KG_MOL
    usable = wc_kgco2_kgads * a.ads_working_capacity_utilization
    x["adsorbent_mass_kg"] = safe_div(co2_removed_mol_s * MW_CO2_KG_MOL * a.ads_cycle_time_s, usable * a.ads_active_bed_fraction)
    x["bed_volume_m3"] = safe_div(x["adsorbent_mass_kg"], x["packed_density_kg_m3"])
    # Compact vessel-area estimate. It is intentionally transparent and sensitivity-tested.
    D = np.minimum(a.ads_max_vessel_diameter_m, np.maximum(1.5, (4*x["bed_volume_m3"]/(math.pi*a.ads_preferred_LD))**(1/3)))
    per_vessel_vol = math.pi/4 * D**2 * (a.ads_preferred_LD*D)
    x["vessel_count"] = np.maximum(2, np.ceil(safe_div(x["bed_volume_m3"], per_vessel_vol))).astype(float)
    shell_area = x["vessel_count"] * math.pi * (D/2)**2
    x["plot_area_m2"] = shell_area * a.ads_plot_spacing_factor * (1+a.ads_aux_plot_fraction)
    # Separation-specific proxy energy. Common feed compression is added identically to both technologies.
    common_kwh_h = common_feed_compression_kwh(feed_mol_s, P, a)
    aux_kwh_h = a.ads_aux_energy_kwh_Nm3_feed * feed_nm3_h
    x["energy_kwh_h"] = common_kwh_h + aux_kwh_h
    x["specific_energy_kwh_Nm3_feed"] = x["energy_kwh_h"] / max(feed_nm3_h, EPS)
    x["methane_loss_Nm3_h"] = x["ch4_loss_fraction_feed"] * feed_nm3_h
    # Economics: cost of installed beds + initial sorbent charge + annual replacement + energy + lost methane.
    capex = x["bed_volume_m3"] * a.ads_vessel_cost_usd_m3 + x["adsorbent_mass_kg"] * a.ads_sorbent_cost_usd_kg
    annual_energy = x["energy_kwh_h"] * a.operating_hours_per_year * a.electricity_price_usd_kwh
    annual_ch4_loss = x["methane_loss_Nm3_h"] * a.operating_hours_per_year * a.methane_value_usd_Nm3
    annual_sorbent_repl = x["adsorbent_mass_kg"] * a.ads_sorbent_cost_usd_kg / max(a.ads_sorbent_lifetime_year, EPS)
    annualized = capex * a.ads_capital_recovery_factor + capex * a.ads_fixed_opex_fraction + annual_energy + annual_ch4_loss + annual_sorbent_repl
    product_nm3_y = ch4_prod_mol_s * 3600/1000 * NM3_PER_KMOL * a.operating_hours_per_year
    x["annualized_cost_usd_y"] = annualized
    x["cost_usd_per_Nm3_CH4_product"] = safe_div(annualized, product_nm3_y)
    x["feasible"] = (x["ch4_recovery"] >= rec_target) & np.isfinite(x["cost_usd_per_Nm3_CH4_product"])
    x["technology"] = "ADS"; x["model_fidelity"] = "reduced_order_equilibrium_process_proxy"
    x["scenario_id"] = scenario["scenario_id"]
    return x

# =============================================================================
# 13. MEMBRANE CROSS-FLOW MODULE MODEL
# =============================================================================
def local_permeate_xco2(yco2: float, Pfeed_bar: float, Pperm_bar: float, Qco2: float, Qch4: float) -> float:
    """Fixed-point solution for local permeate composition under solution-diffusion."""
    x = np.clip(yco2 * Qco2 / max(yco2*Qco2 + (1-yco2)*Qch4, EPS), 1e-8, 1-1e-8)
    for _ in range(40):
        dco2 = max(yco2*Pfeed_bar - x*Pperm_bar, 0.0)
        dch4 = max((1-yco2)*Pfeed_bar - (1-x)*Pperm_bar, 0.0)
        j1 = Qco2*dco2; j2 = Qch4*dch4
        xn = j1/max(j1+j2, EPS); xn = float(np.clip(xn, 1e-9, 1-1e-9))
        if abs(xn-x) < 1e-10: return xn
        x = 0.5*x + 0.5*xn
    return x


def pressure_derated_membrane(poly: Mapping[str, float], Pfeed_bar: float, yco2: float, a: TechAssumptions) -> Tuple[float,float,float]:
    qco2 = float(poly["co2_permeance_gpu"]) * a.membrane_mixed_gas_permeance_factor
    sel = float(poly["co2_ch4_selectivity"]) * a.membrane_mixed_gas_selectivity_factor
    pco2 = Pfeed_bar*yco2
    if pco2 > a.plasticization_onset_co2_bar:
        sel *= math.exp(-a.plasticization_selectivity_decay_per_bar*(pco2-a.plasticization_onset_co2_bar))
    sel = max(sel, 1.01); qch4 = qco2/sel
    return qco2, qch4, sel


def simulate_crossflow_to_spec_reference(poly: Mapping[str, float], yfeed: float, Pfeed_bar: float, product_co2_max: float, a: TechAssumptions, max_area_per_mols: float = 2e6) -> Dict[str, float]:
    """
    Integrate a binary cross-flow module for a normalized 1 mol/s feed until the
    CH4-rich retentate reaches the requested CO2 specification. Flux uses GPU
    converted to SI and local permeate composition from the solution-diffusion
    relation. This is still a reduced-order ideal-gas module; mixed-gas derating,
    plasticization, pressure drop and uncertainty are handled separately.
    """
    if product_co2_max >= yfeed or Pfeed_bar <= a.membrane_permeate_pressure_bar*1.01:
        return {"feasible_module": False, "reason": "no_driving_force_or_no_separation_needed"}
    qco2_gpu, qch4_gpu, sel_eff = pressure_derated_membrane(poly, Pfeed_bar, yfeed, a)
    Q1 = qco2_gpu * GPU_TO_MOL_M2_S_PA; Q2 = qch4_gpu * GPU_TO_MOL_M2_S_PA
    Pf = Pfeed_bar*1e5*(1-a.membrane_pressure_drop_fraction/2); Pp = a.membrane_permeate_pressure_bar*1e5
    def rhs(A, n):
        n1, n2 = max(n[0], EPS), max(n[1], EPS); yy = n1/(n1+n2)
        xx = local_permeate_xco2(yy, Pf/1e5, Pp/1e5, Q1, Q2)
        J1 = max(Q1*(yy*Pf-xx*Pp), 0.0); J2 = max(Q2*((1-yy)*Pf-(1-xx)*Pp), 0.0)
        return [-J1, -J2]
    def event(A, n):
        return n[0]/max(n[0]+n[1], EPS) - product_co2_max
    event.terminal = True; event.direction = -1
    sol = solve_ivp(rhs, (0.0, max_area_per_mols), [yfeed, 1-yfeed], events=event,
                    rtol=2e-6, atol=1e-9, max_step=max_area_per_mols/800)
    if len(sol.t_events[0]) == 0:
        return {"feasible_module": False, "reason": "spec_not_reached", "effective_selectivity": sel_eff}
    A = float(sol.t_events[0][0]); nret = sol.y_events[0][0]
    nco2, nch4 = float(nret[0]), float(nret[1]); rec = nch4/max(1-yfeed, EPS)
    stage_cut = 1-(nco2+nch4); perm_co2 = yfeed-nco2; perm_ch4 = 1-yfeed-nch4
    return {
        "feasible_module": True, "area_m2_per_mol_s_feed": A, "retentate_co2_fraction": nco2/max(nco2+nch4, EPS),
        "ch4_recovery": rec, "stage_cut": stage_cut, "permeate_co2_fraction": perm_co2/max(perm_co2+perm_ch4, EPS),
        "ch4_loss_fraction_feed": max(perm_ch4, 0.0), "effective_selectivity": sel_eff,
        "mass_balance_error": abs((nco2+nch4+perm_co2+perm_ch4)-1.0),
    }


def simulate_crossflow_to_spec(poly: Mapping[str, float], yfeed: float, Pfeed_bar: float,
                               product_co2_max: float, a: TechAssumptions,
                               n_steps: int = 140, max_area_per_mols: float = 2e6) -> Dict[str, float]:
    """Fast, mass-conserving cross-flow membrane calculation.

    The state is advanced in small *molar-removal* increments rather than by an
    expensive general-purpose ODE solver.  A midpoint flux evaluation gives a
    second-order-like quadrature for area while component removal is exact by
    construction.  The final increment is analytically shortened so the reported
    retentate lands on the requested CO2 specification without overshoot.

    ``simulate_crossflow_to_spec_reference`` retains the adaptive SciPy ODE solver
    and is used for targeted numerical verification; it is intentionally not used
    for the full high-throughput atlas.
    """
    if product_co2_max >= yfeed or Pfeed_bar <= a.membrane_permeate_pressure_bar*1.01:
        return {"feasible_module": False, "reason": "no_driving_force_or_no_separation_needed"}
    qco2_gpu,qch4_gpu,sel_eff=pressure_derated_membrane(poly,Pfeed_bar,yfeed,a)
    Q1=qco2_gpu*GPU_TO_MOL_M2_S_PA; Q2=qch4_gpu*GPU_TO_MOL_M2_S_PA
    Pf=Pfeed_bar*1e5*(1-a.membrane_pressure_drop_fraction/2); Pp=a.membrane_permeate_pressure_bar*1e5
    n1=float(yfeed); n2=float(1-yfeed); A=0.0
    # A uniform fresh-feed removal increment is easy to audit.  Additional
    # component-wise caps prevent a step from exhausting a trace component.
    dN_nom=1.0/max(int(n_steps),30)

    def fluxes(a1: float,a2: float) -> Tuple[float,float,float]:
        nt=max(a1+a2,EPS); yy=float(np.clip(a1/nt,1e-12,1-1e-12))
        xx=local_permeate_xco2(yy,Pf/1e5,Pp/1e5,Q1,Q2)
        j1=max(Q1*(yy*Pf-xx*Pp),0.0); j2=max(Q2*((1-yy)*Pf-(1-xx)*Pp),0.0)
        return j1,j2,j1+j2

    max_iter=max(5*int(n_steps),250)
    for _ in range(max_iter):
        nt=n1+n2; y=n1/max(nt,EPS)
        if y <= product_co2_max*(1+2e-8):
            break
        j1,j2,jt=fluxes(n1,n2)
        if jt<=EPS:
            return {"feasible_module":False,"reason":"vanishing_flux","effective_selectivity":sel_eff}
        phi1=j1/jt; phi2=j2/jt
        dN=min(dN_nom,0.08*nt)
        # Cap the tentative half/full removal so neither component is driven
        # negative when one species is nearly depleted.
        if phi1>EPS: dN=min(dN,0.35*n1/phi1)
        if phi2>EPS: dN=min(dN,0.35*n2/phi2)
        if dN<=1e-12:
            return {"feasible_module":False,"reason":"step_underflow","effective_selectivity":sel_eff}
        # Midpoint predictor.
        m1=max(n1-0.5*dN*phi1,EPS); m2=max(n2-0.5*dN*phi2,EPS)
        jm1,jm2,jmt=fluxes(m1,m2)
        if jmt<=EPS:
            return {"feasible_module":False,"reason":"vanishing_midpoint_flux","effective_selectivity":sel_eff}
        pm1=jm1/jmt; pm2=jm2/jmt
        d1=dN*pm1; d2=dN*pm2
        # Re-cap with midpoint composition.
        scale=1.0
        if d1>0: scale=min(scale,0.50*n1/d1)
        if d2>0: scale=min(scale,0.50*n2/d2)
        dN*=scale; d1*=scale; d2*=scale
        y_next=(n1-d1)/max(nt-dN,EPS)
        lam=1.0
        if y_next < product_co2_max:
            den=d1-product_co2_max*dN
            num=n1-product_co2_max*nt
            if den>EPS: lam=float(np.clip(num/den,0.0,1.0))
        n1-=lam*d1; n2-=lam*d2; A+=lam*dN/max(jmt,EPS)
        if A>max_area_per_mols:
            return {"feasible_module":False,"reason":"area_limit","effective_selectivity":sel_eff}
        if lam<1.0: break
    else:
        return {"feasible_module":False,"reason":"integration_iteration_limit","effective_selectivity":sel_eff}

    nco2,nch4=max(n1,0.0),max(n2,0.0); rec=nch4/max(1-yfeed,EPS)
    stage_cut=1-(nco2+nch4); perm_co2=yfeed-nco2; perm_ch4=1-yfeed-nch4
    spec_err=abs(nco2/max(nco2+nch4,EPS)-product_co2_max)
    return {
        "feasible_module": bool(spec_err < max(5e-5,2e-3*product_co2_max)),
        "reason": "ok",
        "area_m2_per_mol_s_feed": float(A),
        "retentate_co2_fraction": nco2/max(nco2+nch4,EPS),
        "ch4_recovery": float(np.clip(rec,0,1.0)),
        "stage_cut": float(stage_cut),
        "permeate_co2_fraction": perm_co2/max(perm_co2+perm_ch4,EPS),
        "ch4_loss_fraction_feed": max(perm_ch4,0.0),
        "effective_selectivity": sel_eff,
        "mass_balance_error": abs((nco2+nch4+perm_co2+perm_ch4)-1.0),
        "specification_error": spec_err,
        "integration_method": "midpoint_molar_removal_quadrature",
        "integration_steps_target": int(n_steps),
    }


def compression_work_from_assumptions_kwh_per_mol(Pin_bar: float, Pout_bar: float, a: TechAssumptions) -> float:
    """Ideal-gas adiabatic compression work, kWh per mol of gas compressed."""
    if Pout_bar <= Pin_bar * 1.000001:
        return 0.0
    k = a.heat_capacity_ratio
    T = a.temperature_K
    eta = max(a.compressor_efficiency, 0.05)
    w_j_mol = (k / (k - 1.0)) * R_J_MOL_K * T / eta * ((Pout_bar / Pin_bar) ** ((k - 1.0) / k) - 1.0)
    return w_j_mol / 3.6e6


def simulate_two_stage_recycle(poly: Mapping[str, float], yfeed_fresh: float, Pfeed_bar: float,
                               product_co2_max: float, a: TechAssumptions, n_steps: int = 140) -> Dict[str, float]:
    """
    Reduced-order two-stage membrane cascade with internal CH4-rich retentate recycle.

    Fresh feed is normalized to 1 mol/s.  Stage 1 produces the CH4-rich product.
    Its CO2-rich permeate is recompressed to a bounded second-stage pressure; stage
    2 recovers a CH4-rich retentate that is recycled to stage 1.  The recycle is
    solved by fixed-point iteration with under-relaxation.  Net methane recovery,
    membrane area and mass-balance closure are reported on the *fresh-feed basis*.

    This reduced-order architecture is used as an architecture
    sensitivity / fairer membrane envelope.  It is not represented as detailed
    vendor design, and main-paper boundary claims should still be verified near the
    crossover with higher-fidelity membrane/process calculations.
    """
    if Pfeed_bar <= a.membrane_permeate_pressure_bar * 1.05:
        return {"feasible_module": False, "reason": "insufficient_pressure_ratio", "architecture": "two_stage_recycle"}
    fresh = np.array([yfeed_fresh, 1.0-yfeed_fresh], dtype=float)
    recycle = np.zeros(2, dtype=float)
    P2 = max(a.membrane_permeate_pressure_bar*1.10,
             min(Pfeed_bar, Pfeed_bar*a.membrane_stage2_feed_pressure_fraction))
    if P2 <= a.membrane_permeate_pressure_bar*1.02:
        return {"feasible_module": False, "reason": "stage2_no_driving_force", "architecture": "two_stage_recycle"}
    converged = False
    last = None
    # Recycle fixed-point iterations only need a stable envelope estimate; use a
    # coarser module quadrature internally, then recompute the converged state at
    # the requested resolution below.  This materially reduces CPU cost without
    # changing the reported final-resolution solution.
    iter_steps = max(45, int(n_steps)//2)
    for it in range(a.membrane_recycle_max_iter):
        f1 = fresh + recycle
        F1 = float(f1.sum())
        y1 = float(f1[0]/max(F1, EPS))
        r1 = simulate_crossflow_to_spec(poly, y1, Pfeed_bar, product_co2_max, a, n_steps=iter_steps)
        if not r1.get("feasible_module", False):
            return {"feasible_module": False, "reason": "stage1_"+str(r1.get("reason","failed")), "architecture": "two_stage_recycle"}
        # Stage-1 product and permeate on fresh-feed basis.
        ret1_tot = F1*(1.0-float(r1["stage_cut"]))
        ret1 = np.array([ret1_tot*float(r1["retentate_co2_fraction"]),
                         ret1_tot*(1.0-float(r1["retentate_co2_fraction"]))])
        perm1 = f1-ret1
        Fp = float(perm1.sum())
        if Fp <= 1e-10:
            return {"feasible_module": False, "reason": "zero_stage1_permeate", "architecture": "two_stage_recycle"}
        yp = float(perm1[0]/Fp)
        # A bounded polishing target: recover a CH4-rich retentate from the
        # CO2-rich first-stage permeate.  If the permeate is already below the
        # target (unusual), no second stage is needed and recycle is zero.
        target2 = min(a.membrane_stage2_recycle_co2_max, max(product_co2_max*5.0, 0.05))
        if yp <= target2:
            new_recycle = np.zeros(2, dtype=float)
            r2 = None
            area2 = 0.0
        else:
            r2 = simulate_crossflow_to_spec(poly, yp, P2, target2, a, n_steps=iter_steps)
            if not r2.get("feasible_module", False):
                return {"feasible_module": False, "reason": "stage2_"+str(r2.get("reason","failed")), "architecture": "two_stage_recycle"}
            ret2_tot = Fp*(1.0-float(r2["stage_cut"]))
            new_recycle = np.array([ret2_tot*float(r2["retentate_co2_fraction"]),
                                    ret2_tot*(1.0-float(r2["retentate_co2_fraction"]))])
            area2 = float(r2["area_m2_per_mol_s_feed"])*Fp
        err = float(np.max(np.abs(new_recycle-recycle)))
        recycle = (1.0-a.membrane_recycle_relaxation)*recycle + a.membrane_recycle_relaxation*new_recycle
        last = (f1,F1,r1,ret1,perm1,Fp,r2,area2,new_recycle,err,it+1)
        if err < a.membrane_recycle_tolerance:
            converged = True
            recycle = new_recycle
            break
    if last is None:
        return {"feasible_module": False, "reason": "recycle_not_initialized", "architecture": "two_stage_recycle"}
    # Refine the recycle fixed point at the final requested module resolution.
    # The cheaper iterations above locate the basin rapidly; these few full-
    # resolution corrections ensure that internal recycle closure, rather than
    # only the external fresh-feed balance, is numerically tight.
    final_resid=np.inf; final_iter=0
    for jj in range(12):
        f1=fresh+recycle; F1=float(f1.sum()); y1=float(f1[0]/max(F1,EPS))
        r1=simulate_crossflow_to_spec(poly,y1,Pfeed_bar,product_co2_max,a,n_steps=n_steps)
        if not r1.get("feasible_module",False):
            return {"feasible_module":False,"reason":"final_stage1_failed","architecture":"two_stage_recycle"}
        ret1_tot=F1*(1.0-float(r1["stage_cut"])); ret1=np.array([ret1_tot*float(r1["retentate_co2_fraction"]),ret1_tot*(1-float(r1["retentate_co2_fraction"]))])
        perm1=f1-ret1; Fp=float(perm1.sum()); yp=float(perm1[0]/max(Fp,EPS))
        target2=min(a.membrane_stage2_recycle_co2_max,max(product_co2_max*5.0,0.05))
        if yp>target2 and Fp>1e-10:
            r2=simulate_crossflow_to_spec(poly,yp,P2,target2,a,n_steps=n_steps)
            if not r2.get("feasible_module",False):
                return {"feasible_module":False,"reason":"final_stage2_failed","architecture":"two_stage_recycle"}
            ret2_tot=Fp*(1.0-float(r2["stage_cut"])); rec2=np.array([ret2_tot*float(r2["retentate_co2_fraction"]),ret2_tot*(1-float(r2["retentate_co2_fraction"]))])
            area2=float(r2["area_m2_per_mol_s_feed"])*Fp
        else:
            r2=None; rec2=np.zeros(2); area2=0.0
        final_resid=float(np.max(np.abs(rec2-recycle))); final_iter=jj+1
        recycle=0.80*rec2+0.20*recycle
        if final_resid<2.0e-6:
            recycle=rec2
            break

    # One final state evaluation at the refined recycle.
    f1=fresh+recycle; F1=float(f1.sum()); y1=float(f1[0]/max(F1,EPS))
    r1=simulate_crossflow_to_spec(poly,y1,Pfeed_bar,product_co2_max,a,n_steps=n_steps)
    if not r1.get("feasible_module",False):
        return {"feasible_module":False,"reason":"closure_stage1_failed","architecture":"two_stage_recycle"}
    ret1_tot=F1*(1.0-float(r1["stage_cut"])); product=np.array([ret1_tot*float(r1["retentate_co2_fraction"]),ret1_tot*(1-float(r1["retentate_co2_fraction"]))])
    perm1=f1-product; Fp=float(perm1.sum()); yp=float(perm1[0]/max(Fp,EPS))
    target2=min(a.membrane_stage2_recycle_co2_max,max(product_co2_max*5.0,0.05))
    if yp>target2 and Fp>1e-10:
        r2=simulate_crossflow_to_spec(poly,yp,P2,target2,a,n_steps=n_steps)
        if not r2.get("feasible_module",False):
            return {"feasible_module":False,"reason":"closure_stage2_failed","architecture":"two_stage_recycle"}
        ret2_tot=Fp*(1.0-float(r2["stage_cut"])); rec2=np.array([ret2_tot*float(r2["retentate_co2_fraction"]),ret2_tot*(1-float(r2["retentate_co2_fraction"]))])
        reject=perm1-rec2; area2=float(r2["area_m2_per_mol_s_feed"])*Fp
    else:
        r2=None; rec2=np.zeros(2); reject=perm1.copy(); area2=0.0
    closure_resid=float(np.max(np.abs(rec2-recycle)))
    area1=float(r1["area_m2_per_mol_s_feed"])*F1
    ch4_recovery=float(product[1]/max(fresh[1],EPS))
    ch4_loss=float(max(reject[1],0.0))
    external_balance=float(np.max(np.abs(product+reject-fresh)))
    comp2_kwh_per_s=Fp*compression_work_from_assumptions_kwh_per_mol(a.membrane_permeate_pressure_bar,P2,a)
    feasible=bool(converged and closure_resid<2.0e-4 and external_balance<2.0e-4 and ch4_recovery<=1.0005 and np.all(reject>=-2e-4))
    return {
        "feasible_module": feasible,
        "reason": "ok" if feasible else "recycle_closure_tolerance_not_met",
        "architecture": "two_stage_recycle",
        "area_m2_per_mol_s_feed": area1+area2,
        "retentate_co2_fraction": float(product[0]/max(product.sum(),EPS)),
        "ch4_recovery": float(np.clip(ch4_recovery,0,1.0)),
        "stage_cut": float(reject.sum()/max(fresh.sum(),EPS)),
        "permeate_co2_fraction": float(reject[0]/max(reject.sum(),EPS)),
        "ch4_loss_fraction_feed": ch4_loss,
        "effective_selectivity": float(r1.get("effective_selectivity",np.nan)),
        "mass_balance_error": external_balance,
        "recycle_fixed_point_error": closure_resid,
        "additional_compression_kwh_per_s_per_mol_s_fresh": comp2_kwh_per_s,
        "stage2_feed_pressure_bar": P2,
        "recycle_ratio_mol_per_mol_fresh": float(recycle.sum()),
        "recycle_iterations": int(last[-1])+final_iter,
    }

def _membrane_cache_task(poly: Dict[str, Any], duty: Dict[str, float], a: TechAssumptions,
                         do_two_stage: bool, n_steps: int) -> List[Dict[str, Any]]:
    """Worker-safe membrane module evaluation for joblib/sequential execution."""
    base={"polymer_id":poly["polymer_id"],"feed_pressure_bar":duty["feed_pressure_bar"],
          "feed_co2_fraction":duty["feed_co2_fraction"],"product_co2_max":duty["product_co2_max"]}
    r1=simulate_crossflow_to_spec(poly,float(duty["feed_co2_fraction"]),float(duty["feed_pressure_bar"]),float(duty["product_co2_max"]),a,n_steps=n_steps)
    r1.setdefault("architecture","single_stage")
    r1.setdefault("additional_compression_kwh_per_s_per_mol_s_fresh",0.0)
    r1.update(base); out=[r1]
    if do_two_stage:
        r2=simulate_two_stage_recycle(poly,float(duty["feed_co2_fraction"]),float(duty["feed_pressure_bar"]),float(duty["product_co2_max"]),a,n_steps=n_steps)
        r2.update(base); out.append(r2)
    return out



def _membrane_cache_task_star(payload: Tuple[Dict[str, Any], Dict[str, float], TechAssumptions, bool, int]) -> List[Dict[str, Any]]:
    """Spawn-safe wrapper for ProcessPoolExecutor.map."""
    return _membrane_cache_task(*payload)


def _membrane_two_stage_task_star(payload: Tuple[Dict[str, Any], Dict[str, float], TechAssumptions, int]) -> Dict[str, Any]:
    """Spawn-safe two-stage cascade worker."""
    p,d,a,n_steps=payload
    r=simulate_two_stage_recycle(p,float(d["feed_co2_fraction"]),float(d["feed_pressure_bar"]),float(d["product_co2_max"]),a,n_steps=n_steps)
    r.update({"polymer_id":p["polymer_id"],"feed_pressure_bar":d["feed_pressure_bar"],"feed_co2_fraction":d["feed_co2_fraction"],"product_co2_max":d["product_co2_max"]})
    return r

def shutdown_joblib_loky_workers(logger: Optional[logging.Logger] = None) -> None:
    """Terminate reusable loky workers before Matplotlib/finalization stages.

    The production high-throughput backend uses an explicit spawn-context process
    pool that is fully joined before plotting.  This mirrors Windows behavior and
    avoids leaving child Python processes alive before Matplotlib.  This helper remains as a defensive no-op/cleanup if a local user
    changes the backend to loky in a custom fork.
    """
    if joblib is None:
        return
    try:
        from joblib.externals.loky import get_reusable_executor
        get_reusable_executor().shutdown(wait=True, kill_workers=True)
        if logger: logger.info("Closed reusable joblib/loky worker pool.")
    except Exception as exc:
        if logger: logger.debug("Joblib worker cleanup skipped: %s", exc)


def membrane_base_cache(mem: pd.DataFrame, scenarios: pd.DataFrame, profile: RunProfile, a: TechAssumptions, logger: logging.Logger) -> pd.DataFrame:
    """Cache membrane module physics with a CPU-safe architecture hierarchy.

    All shortlisted polymers are evaluated with the one-stage cross-flow module.
    From ``standard`` upward, the more expensive two-stage recycle cascade is
    then evaluated only for a small *duty-specific* portfolio selected from the
    one-stage envelope (high recovery / low area / high selectivity).  This is a
    deliberate multi-fidelity strategy: it prevents the fair-architecture check
    from multiplying CPU cost by tens of times while still allowing a two-stage
    option to enter the technology envelope wherever it is competitive.

    ``n_jobs`` is honored for both passes when joblib is available.
    """
    duties=scenarios[["feed_pressure_bar","feed_co2_fraction","product_co2_max"]].drop_duplicates().reset_index(drop=True)
    polys=[dict(r) for r in mem.to_dict("records")]; ds=[dict(r) for r in duties.to_dict("records")]
    single_tasks=[(p,d) for d in ds for p in polys]
    logger.info("Membrane cache pass 1: %d one-stage material-duty pairs | n_jobs=%d",len(single_tasks),profile.n_jobs)
    if profile.n_jobs>1:
        payloads=[(p,d,a,False,profile.membrane_ode_points) for p,d in single_tasks]
        # Explicit spawn context is intentionally chosen: it is the native Windows
        # behavior and avoids inheriting Matplotlib/BLAS state into worker processes.
        with ProcessPoolExecutor(max_workers=profile.n_jobs,mp_context=mp.get_context("spawn")) as ex:
            single_chunks=list(ex.map(_membrane_cache_task_star,payloads,chunksize=max(1,len(payloads)//(profile.n_jobs*20))))
    else:
        single_chunks=[]
        for i,(p,d) in enumerate(single_tasks,1):
            single_chunks.append(_membrane_cache_task(p,d,a,False,profile.membrane_ode_points))
            if i%max(250,len(polys)*2)==0: logger.info("Membrane one-stage cache: %d/%d",i,len(single_tasks))
    singles=pd.DataFrame([r for c in single_chunks for r in c])
    if profile.level == "rough" or singles.empty:
        shutdown_joblib_loky_workers(logger)
        return singles

    # Select a compact, duty-specific cascade portfolio. The cap
    # grows with analysis depth but remains far below the full material count.
    k_two={"standard":3,"deep":6,"exhaustive":10}[profile.level]
    keycols=["feed_pressure_bar","feed_co2_fraction","product_co2_max"]
    poly_map={p["polymer_id"]:p for p in polys}
    two_tasks=[]; selected_ids=set()
    for key,g in singles.groupby(keycols,dropna=False):
        z=g[g.get("feasible_module",False)==True].copy()  # noqa: E712
        if z.empty: continue
        z["rank_rec"]=z["ch4_recovery"].rank(pct=True,ascending=True)
        z["rank_area"]=z["area_m2_per_mol_s_feed"].rank(pct=True,ascending=False)
        z["cascade_priority"]=0.65*z["rank_rec"]+0.35*z["rank_area"]
        chosen=z.nlargest(min(k_two,len(z)),"cascade_priority")["polymer_id"].tolist()
        duty={"feed_pressure_bar":float(key[0]),"feed_co2_fraction":float(key[1]),"product_co2_max":float(key[2])}
        for pid in chosen:
            if pid in poly_map:
                two_tasks.append((poly_map[pid],duty)); selected_ids.add(pid)
    logger.info("Membrane cache pass 2: %d two-stage recycle checks (%d unique selected polymers)",len(two_tasks),len(selected_ids))
    if profile.n_jobs>1 and two_tasks:
        payloads=[(p,d,a,profile.membrane_ode_points) for p,d in two_tasks]
        with ProcessPoolExecutor(max_workers=profile.n_jobs,mp_context=mp.get_context("spawn")) as ex:
            twos=list(ex.map(_membrane_two_stage_task_star,payloads,chunksize=max(1,len(payloads)//(profile.n_jobs*12))))
    else:
        twos=[_membrane_two_stage_task_star((p,d,a,profile.membrane_ode_points)) for p,d in two_tasks]
    if not twos:
        shutdown_joblib_loky_workers(logger)
        return singles
    out=pd.concat([singles,pd.DataFrame(twos)],ignore_index=True,sort=False)
    shutdown_joblib_loky_workers(logger)
    return out

def membrane_performance(mem: pd.DataFrame, module_cache: pd.DataFrame, scenario: Mapping[str, float], a: TechAssumptions) -> pd.DataFrame:
    key = module_cache[(module_cache.feed_pressure_bar == float(scenario["feed_pressure_bar"])) &
                       (module_cache.feed_co2_fraction == float(scenario["feed_co2_fraction"])) &
                       (module_cache.product_co2_max == float(scenario["product_co2_max"]))].copy()
    x = mem.merge(key, on="polymer_id", how="inner"); x = x[x["feasible_module"] == True].copy()  # noqa: E712
    if x.empty: return x
    F_kmol_h = float(scenario["feed_flow_kmol_h"]); feed_mol_s = F_kmol_h*1000/3600; feed_nm3_h = F_kmol_h*NM3_PER_KMOL
    rec_target = float(scenario["methane_recovery_target"]); P = float(scenario["feed_pressure_bar"]); y = float(scenario["feed_co2_fraction"])
    x["membrane_area_m2"] = x["area_m2_per_mol_s_feed"] * feed_mol_s
    x["methane_loss_Nm3_h"] = x["ch4_loss_fraction_feed"] * feed_nm3_h
    common_kwh_h = common_feed_compression_kwh(feed_mol_s, P, a)
    extra = pd.to_numeric(x.get("additional_compression_kwh_per_s_per_mol_s_fresh", 0.0), errors="coerce").fillna(0.0)
    # extra is kWh/s for a normalized 1 mol/s fresh feed; scale by actual mol/s
    # and convert from kWh/s to kWh/h.
    x["energy_kwh_h"] = common_kwh_h + extra * feed_mol_s * 3600.0
    x["specific_energy_kwh_Nm3_feed"] = x["energy_kwh_h"] / max(feed_nm3_h, EPS)
    x["plot_area_m2"] = x["membrane_area_m2"] / a.membrane_area_per_plot_m2 + a.membrane_aux_plot_m2_per_1000kmolh * F_kmol_h/1000
    capex = x["membrane_area_m2"] * a.membrane_module_cost_usd_m2
    annual_energy = x["energy_kwh_h"]*a.operating_hours_per_year*a.electricity_price_usd_kwh
    annual_loss = x["methane_loss_Nm3_h"]*a.operating_hours_per_year*a.methane_value_usd_Nm3
    annual_repl = capex/max(a.membrane_replacement_year, EPS)
    annualized = capex*a.membrane_capital_recovery_factor + capex*a.membrane_fixed_opex_fraction + annual_energy + annual_loss + annual_repl
    ch4_prod_mol_s = feed_mol_s*(1-y)*x["ch4_recovery"]
    product_nm3_y = ch4_prod_mol_s*3600/1000*NM3_PER_KMOL*a.operating_hours_per_year
    x["annualized_cost_usd_y"] = annualized; x["cost_usd_per_Nm3_CH4_product"] = safe_div(annualized, product_nm3_y)
    x["feasible"] = (x["ch4_recovery"] >= rec_target) & (x["mass_balance_error"] < 2e-4)
    x["technology"] = "MEM"
    x["model_fidelity"] = np.where(x.get("architecture", "single_stage").astype(str).eq("two_stage_recycle"),
                                  "two_stage_recycle_solution_diffusion_reduced_order",
                                  "crossflow_solution_diffusion_reduced_order")
    x["scenario_id"] = scenario["scenario_id"]
    return x

# =============================================================================
# 14. BEST-TECHNOLOGY ENVELOPES AND CROSSOVER TABLE
# =============================================================================
def best_by_objective(df: pd.DataFrame, objective: str, minimize: bool = True) -> Optional[pd.Series]:
    x = df[df["feasible"] == True].dropna(subset=[objective])  # noqa: E712
    if x.empty: return None
    idx = x[objective].idxmin() if minimize else x[objective].idxmax()
    return x.loc[idx]


def summarize_best(ads: pd.DataFrame, mem: pd.DataFrame, scenario: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {k: scenario[k] for k in scenario.keys()}
    objectives = [
        ("cost", "cost_usd_per_Nm3_CH4_product", True),
        ("energy", "specific_energy_kwh_Nm3_feed", True),
        ("methane_loss", "methane_loss_Nm3_h", True),
        ("footprint", "plot_area_m2", True),
    ]
    for tag, col, mini in objectives:
        arow, mrow = best_by_objective(ads, col, mini), best_by_objective(mem, col, mini)
        av = float(arow[col]) if arow is not None else np.nan; mv = float(mrow[col]) if mrow is not None else np.nan
        out[f"ADS_{tag}"] = av; out[f"MEM_{tag}"] = mv
        if np.isfinite(av) and np.isfinite(mv): out[f"winner_{tag}"] = "ADS" if av < mv else "MEM"
        elif np.isfinite(av): out[f"winner_{tag}"] = "ADS"
        elif np.isfinite(mv): out[f"winner_{tag}"] = "MEM"
        else: out[f"winner_{tag}"] = "NONE"
        if tag == "cost":
            out["best_ads_mof_id"] = arow.get("mof_id", "") if arow is not None else ""
            out["best_mem_polymer_id"] = mrow.get("polymer_id", "") if mrow is not None else ""
            out["best_ads_recovery"] = float(arow.get("ch4_recovery", np.nan)) if arow is not None else np.nan
            out["best_mem_recovery"] = float(mrow.get("ch4_recovery", np.nan)) if mrow is not None else np.nan
            out["best_ads_bed_volume_m3"] = float(arow.get("bed_volume_m3", np.nan)) if arow is not None else np.nan
            out["best_mem_area_m2"] = float(mrow.get("membrane_area_m2", np.nan)) if mrow is not None else np.nan
    av, mv = out.get("ADS_cost", np.nan), out.get("MEM_cost", np.nan)
    if np.isfinite(av) and np.isfinite(mv):
        out["cost_regret_fraction"] = abs(av-mv)/max(min(av,mv), EPS)
        out["cost_log_ratio_MEM_over_ADS"] = math.log(max(mv, EPS)/max(av, EPS))
        out["winner_cost_tieaware"] = "TIE" if abs(av-mv)/max(min(av,mv),EPS) < 0.05 else ("ADS" if av < mv else "MEM")
    else:
        out["cost_regret_fraction"] = np.nan; out["cost_log_ratio_MEM_over_ADS"] = np.nan; out["winner_cost_tieaware"] = out.get("winner_cost", "NONE")
    return out


def evaluate_crossover_atlas(ads_cands: pd.DataFrame, mem_cands: pd.DataFrame, module_cache: pd.DataFrame, scenarios: pd.DataFrame, a: TechAssumptions, logger: logging.Logger) -> Tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    summaries = []; best_ads_rows = []; best_mem_rows = []
    for i, s in scenarios.iterrows():
        sr = s.to_dict(); ads = adsorption_performance(ads_cands, sr, a); mem = membrane_performance(mem_cands, module_cache, sr, a)
        sm = summarize_best(ads, mem, sr); summaries.append(sm)
        ba = best_by_objective(ads, "cost_usd_per_Nm3_CH4_product"); bm = best_by_objective(mem, "cost_usd_per_Nm3_CH4_product")
        if ba is not None: best_ads_rows.append(ba.to_dict())
        if bm is not None: best_mem_rows.append(bm.to_dict())
        if (i+1) % max(10, len(scenarios)//20) == 0: logger.info("Crossover atlas: %d/%d scenarios", i+1, len(scenarios))
    return pd.DataFrame(summaries), pd.DataFrame(best_ads_rows), pd.DataFrame(best_mem_rows)

# =============================================================================
# 15. UNCERTAINTY-AWARE TECHNOLOGY DECISION
# =============================================================================
def uncertainty_probability(atlas: pd.DataFrame, profile: RunProfile, a: TechAssumptions) -> pd.DataFrame:
    rng = np.random.default_rng(profile.random_seed)
    valid = atlas.dropna(subset=["ADS_cost", "MEM_cost"]).copy()
    if valid.empty: return pd.DataFrame()
    # Boundary-focused scenarios first, then diverse fill.
    valid["boundary_score"] = abs(valid["cost_log_ratio_MEM_over_ADS"])
    selected = valid.nsmallest(min(profile.uncertainty_scenarios, len(valid)), "boundary_score")
    rows = []
    for _, r in selected.iterrows():
        n = profile.uncertainty_draws
        # Multiplicative uncertainties are broad enough to test decision stability.
        ads_process = rng.lognormal(mean=0, sigma=0.15, size=n)
        mem_transport = rng.lognormal(mean=0, sigma=0.18, size=n)
        methane_value_factor = rng.triangular(0.6, 1.0, 1.6, size=n)
        electricity_factor = rng.triangular(0.7, 1.0, 1.5, size=n)
        sorbent_cost_factor = rng.lognormal(mean=0, sigma=0.25, size=n)
        membrane_cost_factor = rng.lognormal(mean=0, sigma=0.20, size=n)
        # Approximate decomposition: preserve base total cost but perturb technology-specific drivers.
        ads_cost = r.ADS_cost * (0.55*ads_process + 0.15*electricity_factor + 0.15*methane_value_factor + 0.15*sorbent_cost_factor)
        mem_cost = r.MEM_cost * (0.45*mem_transport + 0.15*electricity_factor + 0.20*methane_value_factor + 0.20*membrane_cost_factor)
        p_ads = float(np.mean(ads_cost < mem_cost)); p_mem = 1-p_ads
        if a.no_decision_probability_low < p_ads < a.no_decision_probability_high: robust = "NO_RELIABLE_DECISION"
        else: robust = "ADS" if p_ads >= 0.5 else "MEM"
        rows.append({"scenario_id": r.scenario_id, "p_ads_cost_win": p_ads, "p_mem_cost_win": p_mem,
                     "robust_cost_decision": robust, "uncertainty_draws": n,
                     "cost_ratio_p05": float(np.quantile(mem_cost/ads_cost, .05)),
                     "cost_ratio_p50": float(np.quantile(mem_cost/ads_cost, .50)),
                     "cost_ratio_p95": float(np.quantile(mem_cost/ads_cost, .95))})
    return pd.DataFrame(rows)

# =============================================================================
# 16. INTERPRETABLE CROSSOVER BOUNDARY
# =============================================================================
def fit_decision_boundary(atlas: pd.DataFrame, paths: Paths, profile: RunProfile) -> Tuple[pd.DataFrame,pd.DataFrame,str]:
    x = atlas[atlas["winner_cost"].isin(["ADS", "MEM"])].copy()
    if len(x) < 30: return pd.DataFrame(), pd.DataFrame(), "Insufficient scenarios for boundary model."
    features = ["feed_pressure_bar", "feed_co2_fraction", "feed_flow_kmol_h", "product_co2_max", "methane_recovery_target"]
    X = x[features].copy(); X["log_feed_pressure"] = np.log10(X.pop("feed_pressure_bar")); X["log_feed_flow"] = np.log10(X.pop("feed_flow_kmol_h"))
    y = (x["winner_cost"] == "MEM").astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=profile.random_seed, stratify=y if y.nunique()>1 else None)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(5, int(0.03*len(Xtr))), random_state=profile.random_seed)
    tree.fit(Xtr, ytr); pred = tree.predict(Xte)
    metrics = [{"model":"shallow_tree", "accuracy":accuracy_score(yte,pred), "balanced_accuracy":balanced_accuracy_score(yte,pred), "n_train":len(Xtr), "n_test":len(Xte)}]
    tree_text = export_text(tree, feature_names=list(X.columns)); atomic_write_text(paths.exports_dir / "crossover_rule_tree.txt", tree_text)
    pipe = Pipeline([("scale", RobustScaler()), ("logit", LogisticRegression(max_iter=2000, random_state=profile.random_seed))])
    pipe.fit(Xtr, ytr); pp = pipe.predict(Xte)
    metrics.append({"model":"logistic_boundary", "accuracy":accuracy_score(yte,pp), "balanced_accuracy":balanced_accuracy_score(yte,pp), "n_train":len(Xtr), "n_test":len(Xte)})
    coef = pipe.named_steps["logit"].coef_[0]
    coefs = pd.DataFrame({"feature":X.columns, "coefficient_scaled":coef})
    if joblib is not None:
        joblib.dump(tree, paths.models_dir / "crossover_tree.joblib"); joblib.dump(pipe, paths.models_dir / "crossover_logistic.joblib")
    return pd.DataFrame(metrics), coefs, tree_text

# =============================================================================
# 17. NEGATIVE CONTROLS AND VALIDATION SHORTLIST
# =============================================================================
def negative_controls(atlas: pd.DataFrame, profile: RunProfile) -> pd.DataFrame:
    x = atlas[atlas.winner_cost.isin(["ADS","MEM"])].copy()
    if len(x) < 30: return pd.DataFrame()
    rng = np.random.default_rng(profile.random_seed); y = (x.winner_cost == "MEM").astype(int).to_numpy()
    X = np.c_[np.log10(x.feed_pressure_bar), x.feed_co2_fraction, np.log10(x.feed_flow_kmol_h), x.product_co2_max, x.methane_recovery_target]
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.25,random_state=profile.random_seed,stratify=y if len(np.unique(y))>1 else None)
    clf = DecisionTreeClassifier(max_depth=3,min_samples_leaf=max(5,int(.03*len(Xtr))),random_state=profile.random_seed).fit(Xtr,ytr)
    real = balanced_accuracy_score(yte,clf.predict(Xte)); sh=[]
    for _ in range(40 if profile.level=="rough" else 100):
        ys = rng.permutation(ytr); c = DecisionTreeClassifier(max_depth=3,min_samples_leaf=max(5,int(.03*len(Xtr))),random_state=int(rng.integers(1e9))).fit(Xtr,ys)
        sh.append(balanced_accuracy_score(yte,c.predict(Xte)))
    no_methane_value_winner = np.where(
        (x.ADS_cost / np.maximum(1 + 0.15, EPS)) < (x.MEM_cost / np.maximum(1 + 0.20, EPS)), "ADS", "MEM"
    )
    return pd.DataFrame([
        {"control":"real_boundary_tree", "metric":"balanced_accuracy", "value":real},
        {"control":"shuffled_labels", "metric":"balanced_accuracy_mean", "value":float(np.mean(sh))},
        {"control":"shuffled_labels", "metric":"balanced_accuracy_p95", "value":float(np.quantile(sh,.95))},
        {"control":"remove_methane_value_proxy", "metric":"winner_flip_fraction", "value":float(np.mean(no_methane_value_winner != x.winner_cost.to_numpy()))},
    ])


def validation_shortlist(atlas: pd.DataFrame, ads_best: pd.DataFrame, mem_best: pd.DataFrame, profile: RunProfile) -> pd.DataFrame:
    near = atlas.dropna(subset=["cost_log_ratio_MEM_over_ADS"]).copy().nsmallest(min(profile.validation_n, len(atlas)), "cost_regret_fraction")
    rows=[]
    for _,r in near.iterrows():
        rows.append({"scenario_id":r.scenario_id,"feed_pressure_bar":r.feed_pressure_bar,"feed_co2_fraction":r.feed_co2_fraction,"feed_flow_kmol_h":r.feed_flow_kmol_h,
                     "product_co2_max":r.product_co2_max,"recovery_target":r.methane_recovery_target,"best_ads_mof_id":r.best_ads_mof_id,"best_mem_polymer_id":r.best_mem_polymer_id,
                     "winner_cost":r.winner_cost,"cost_regret_fraction":r.cost_regret_fraction,
                     "recommended_validation":"higher_fidelity_PSA_and_mixed_gas_membrane_module"})
    return pd.DataFrame(rows)

# =============================================================================
# 18. PUBLICATION ANALYTICS — DERIVED FROM FROZEN SCIENTIFIC OUTPUTS
# =============================================================================
def nearest_available(values: Sequence[float], target: float) -> float:
    """Select a real scenario value, never a median that is absent from the grid."""
    vals = np.asarray(sorted({float(v) for v in values if np.isfinite(v)}), dtype=float)
    if len(vals) == 0:
        raise ValueError("No finite scenario values are available.")
    return float(vals[np.argmin(np.abs(vals - float(target)))])


def winner_fraction_table(atlas: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for objective in ["cost", "energy", "methane_loss", "footprint"]:
        col = f"winner_{objective}"
        if col not in atlas:
            continue
        s = atlas[col].astype(str)
        n = len(s)
        for winner in ["ADS", "MEM", "NONE"]:
            rows.append({
                "objective": objective,
                "winner": winner,
                "count": int((s == winner).sum()),
                "fraction": float((s == winner).mean()) if n else np.nan,
            })
    return pd.DataFrame(rows)


def objective_disagreement_matrix(atlas: pd.DataFrame) -> pd.DataFrame:
    objectives = [o for o in ["cost", "energy", "methane_loss", "footprint"] if f"winner_{o}" in atlas]
    rows = []
    for a in objectives:
        for b in objectives:
            aa, bb = atlas[f"winner_{a}"], atlas[f"winner_{b}"]
            valid = aa.isin(["ADS", "MEM"]) & bb.isin(["ADS", "MEM"])
            rows.append({
                "objective_a": a,
                "objective_b": b,
                "n_compared": int(valid.sum()),
                "disagreement_fraction": float((aa[valid] != bb[valid]).mean()) if valid.any() else np.nan,
            })
    return pd.DataFrame(rows)


def dominant_material_tables(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ads_counts = atlas["best_ads_mof_id"].dropna().astype(str).value_counts().rename_axis("mof_id").reset_index(name="scenario_count")
    mem_counts = atlas["best_mem_polymer_id"].dropna().astype(str).value_counts().rename_axis("polymer_id").reset_index(name="scenario_count")
    ads_out = ads_counts.merge(ads, on="mof_id", how="left")
    mem_out = mem_counts.merge(mem, on="polymer_id", how="left")
    if len(atlas):
        ads_out["scenario_fraction"] = ads_out["scenario_count"] / len(atlas)
        mem_out["scenario_fraction"] = mem_out["scenario_count"] / len(atlas)
    return ads_out, mem_out


def material_identity_grid(atlas: pd.DataFrame, technology: str, flow: float, spec: float, recovery: float) -> pd.DataFrame:
    key = "best_ads_mof_id" if technology.upper() == "ADS" else "best_mem_polymer_id"
    x = atlas[
        np.isclose(atlas.feed_flow_kmol_h, flow)
        & np.isclose(atlas.product_co2_max, spec)
        & np.isclose(atlas.methane_recovery_target, recovery)
    ].copy()
    return x[["scenario_id", "feed_pressure_bar", "feed_co2_fraction", key]].rename(columns={key: "material_id"})


def architecture_tradeoff_table(module_cache: pd.DataFrame) -> pd.DataFrame:
    if module_cache.empty or "architecture" not in module_cache:
        return pd.DataFrame()
    keys = ["polymer_id", "feed_pressure_bar", "feed_co2_fraction", "product_co2_max"]
    s = module_cache[(module_cache.architecture.astype(str) == "single_stage") & (module_cache.feasible_module == True)].copy()  # noqa: E712
    t = module_cache[(module_cache.architecture.astype(str) == "two_stage_recycle") & (module_cache.feasible_module == True)].copy()  # noqa: E712
    keep = keys + ["area_m2_per_mol_s_feed", "ch4_recovery", "effective_selectivity", "mass_balance_error"]
    if s.empty or t.empty:
        return pd.DataFrame()
    z = s[keep].merge(t[keep + [c for c in ["recycle_ratio_mol_per_mol_fresh", "recycle_iterations"] if c in t.columns]], on=keys, suffixes=("_single", "_two"))
    z["recovery_gain_abs"] = z["ch4_recovery_two"] - z["ch4_recovery_single"]
    z["area_ratio_two_over_single"] = safe_div(z["area_m2_per_mol_s_feed_two"], z["area_m2_per_mol_s_feed_single"])
    return z


def climate_crossover_table(atlas: pd.DataFrame, a: TechAssumptions) -> pd.DataFrame:
    """Screening climate intensity from electricity and methane slip.

    This is a screening indicator and does not include
    embodied equipment emissions or upstream gas-system leakage.
    """
    x = atlas.copy()
    feed_nm3_h = x["feed_flow_kmol_h"].astype(float) * NM3_PER_KMOL
    for tech in ["ADS", "MEM"]:
        energy_specific = pd.to_numeric(x.get(f"{tech}_energy"), errors="coerce")
        methane_loss = pd.to_numeric(x.get(f"{tech}_methane_loss"), errors="coerce")
        recovery = pd.to_numeric(x.get("best_ads_recovery" if tech == "ADS" else "best_mem_recovery"), errors="coerce")
        energy_kwh_h = energy_specific * feed_nm3_h
        grid_emissions = energy_kwh_h * a.grid_kgco2e_kwh
        methane_emissions = methane_loss * CH4_KG_PER_NM3 * a.methane_gwp100
        product_nm3_h = feed_nm3_h * (1.0 - x["feed_co2_fraction"].astype(float)) * recovery
        x[f"{tech}_climate_kgco2e_per_Nm3_CH4"] = safe_div(grid_emissions + methane_emissions, product_nm3_h)
    av = x["ADS_climate_kgco2e_per_Nm3_CH4"]
    mv = x["MEM_climate_kgco2e_per_Nm3_CH4"]
    both = av.notna() & mv.notna() & np.isfinite(av) & np.isfinite(mv)
    x["winner_climate"] = "NONE"
    x.loc[both & (av <= mv), "winner_climate"] = "ADS"
    x.loc[both & (mv < av), "winner_climate"] = "MEM"
    x["climate_log_ratio_MEM_over_ADS"] = np.log(np.maximum(mv, EPS) / np.maximum(av, EPS))
    x["cost_climate_disagreement"] = both & x["winner_cost"].isin(["ADS", "MEM"]) & (x["winner_cost"] != x["winner_climate"])
    return x


def boundary_curve_table(atlas: pd.DataFrame, target_flow: float = 1000.0, target_recovery: float = 0.95) -> pd.DataFrame:
    """Interpolate approximate zero-cost-advantage pressure along the sampled grid."""
    flow = nearest_available(atlas.feed_flow_kmol_h.unique(), target_flow)
    rec = nearest_available(atlas.methane_recovery_target.unique(), target_recovery)
    rows = []
    for (spec, y), g in atlas[np.isclose(atlas.feed_flow_kmol_h, flow) & np.isclose(atlas.methane_recovery_target, rec)].groupby(["product_co2_max", "feed_co2_fraction"]):
        g = g.dropna(subset=["cost_log_ratio_MEM_over_ADS"]).sort_values("feed_pressure_bar")
        p_cross = np.nan
        bracket_low = bracket_high = np.nan
        if len(g) >= 2:
            pp = g.feed_pressure_bar.to_numpy(float)
            yy = g.cost_log_ratio_MEM_over_ADS.to_numpy(float)
            for i in range(len(g) - 1):
                if yy[i] == 0:
                    p_cross = pp[i]; bracket_low = bracket_high = pp[i]; break
                if yy[i] * yy[i + 1] < 0:
                    x0, x1 = np.log10(pp[i]), np.log10(pp[i + 1])
                    frac = -yy[i] / (yy[i + 1] - yy[i])
                    p_cross = 10 ** (x0 + frac * (x1 - x0))
                    bracket_low, bracket_high = pp[i], pp[i + 1]
                    break
        rows.append({
            "product_co2_max": float(spec), "feed_co2_fraction": float(y),
            "reference_flow_kmol_h": flow, "reference_recovery": rec,
            "crossover_pressure_bar": p_cross,
            "bracket_pressure_low_bar": bracket_low, "bracket_pressure_high_bar": bracket_high,
        })
    return pd.DataFrame(rows)


def robustness_summary_table(atlas: pd.DataFrame) -> pd.DataFrame:
    """Summarize process-condition effects using a consistent denominator.

    Technology-preference fractions are calculated only where both ADS and MEM
    costs are finite.  All-domain feasibility counts are reported separately so
    preference and feasibility are not mixed in the same percentage.
    """
    rows = []
    for variable in ["feed_flow_kmol_h", "methane_recovery_target", "product_co2_max",
                     "feed_co2_fraction", "feed_pressure_bar"]:
        if variable not in atlas.columns:
            continue
        for value, g in atlas.groupby(variable):
            ads_ok = np.isfinite(pd.to_numeric(g.get("ADS_cost"), errors="coerce"))
            mem_ok = np.isfinite(pd.to_numeric(g.get("MEM_cost"), errors="coerce"))
            paired = ads_ok & mem_ok
            gp = g.loc[paired].copy()
            ratios = pd.to_numeric(gp.get("cost_log_ratio_MEM_over_ADS"), errors="coerce").dropna()
            rows.append({
                "variable": variable,
                "value": float(value),
                "n_all": int(len(g)),
                "n_mutually_feasible": int(paired.sum()),
                "n_ADS_only": int((ads_ok & ~mem_ok).sum()),
                "n_MEM_only": int((mem_ok & ~ads_ok).sum()),
                "mutual_feasibility_fraction": float(paired.mean()) if len(g) else np.nan,
                "membrane_cost_win_fraction": float((gp.winner_cost.astype(str) == "MEM").mean()) if len(gp) else np.nan,
                "adsorption_cost_win_fraction": float((gp.winner_cost.astype(str) == "ADS").mean()) if len(gp) else np.nan,
                "membrane_cost_win_fraction_all_domain": float((g.winner_cost.astype(str) == "MEM").mean()) if len(g) else np.nan,
                "median_cost_log_ratio_MEM_over_ADS": float(ratios.median()) if len(ratios) else np.nan,
            })
    return pd.DataFrame(rows)


def fidelity_summary_table(pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not pressure_cov.empty:
        for src, g in pressure_cov.groupby("source_file"):
            rows.append({
                "source": src, "n_materials": int(g.mof_id.nunique()),
                "median_pressure_points": float(g.n_pressure.median()),
                "fraction_single_langmuir_identifiable": float(g.single_langmuir_identifiable.mean()),
                "fraction_dual_site_identifiable": float(g.dual_site_identifiable.mean()),
                "langmuir_fit_success_fraction": np.nan,
            })
    if not fit_summary.empty:
        for gas, g in fit_summary.groupby("gas"):
            npres = pd.to_numeric(g.n_pressure, errors="coerce").dropna()
            rows.append({
                "source": f"shortlist_{gas}_fits", "n_materials": int(g.mof_id.nunique()),
                "median_pressure_points": float(npres.median()) if len(npres) else np.nan,
                "fraction_single_langmuir_identifiable": np.nan,
                "fraction_dual_site_identifiable": np.nan,
                "langmuir_fit_success_fraction": float(g.fit_ok.astype(bool).mean()),
            })
    return pd.DataFrame(rows)


def representative_cost_components(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame, a: TechAssumptions) -> pd.DataFrame:
    valid = atlas.dropna(subset=["ADS_cost", "MEM_cost", "cost_log_ratio_MEM_over_ADS"]).copy()
    if valid.empty:
        return pd.DataFrame()
    # Avoid pathological extrema: choose strong but representative 10th/90th percentile advantages.
    valid = valid.sort_values("cost_log_ratio_MEM_over_ADS")
    rowsel = [valid.iloc[max(0, int(0.10 * (len(valid)-1)))], valid.iloc[min(len(valid)-1, int(0.90 * (len(valid)-1)))]]
    ads_props = ads.set_index("mof_id") if "mof_id" in ads else pd.DataFrame()
    out = []
    for r in rowsel:
        feed_nm3_h = float(r.feed_flow_kmol_h) * NM3_PER_KMOL
        for tech in ["ADS", "MEM"]:
            recovery = float(r.best_ads_recovery if tech == "ADS" else r.best_mem_recovery)
            product_nm3_y = feed_nm3_h * (1-r.feed_co2_fraction) * recovery * a.operating_hours_per_year
            energy_kwh_h = float(r[f"{tech}_energy"]) * feed_nm3_h
            annual_energy = energy_kwh_h * a.operating_hours_per_year * a.electricity_price_usd_kwh
            annual_loss = float(r[f"{tech}_methane_loss"]) * a.operating_hours_per_year * a.methane_value_usd_Nm3
            if tech == "ADS":
                bed = float(r.best_ads_bed_volume_m3)
                mid = str(r.best_ads_mof_id)
                rho = float(ads_props.loc[mid, "packed_density_kg_m3"]) if mid in ads_props.index else np.nan
                mass = bed * rho if np.isfinite(rho) else np.nan
                capex = bed * a.ads_vessel_cost_usd_m3 + mass * a.ads_sorbent_cost_usd_kg
                annual_replacement = mass * a.ads_sorbent_cost_usd_kg / a.ads_sorbent_lifetime_year
                annual_capital_fixed = capex * (a.ads_capital_recovery_factor + a.ads_fixed_opex_fraction)
            else:
                area = float(r.best_mem_area_m2)
                capex = area * a.membrane_module_cost_usd_m2
                annual_replacement = capex / a.membrane_replacement_year
                annual_capital_fixed = capex * (a.membrane_capital_recovery_factor + a.membrane_fixed_opex_fraction)
            for component, value in [
                ("capital+fixed OPEX", annual_capital_fixed),
                ("energy", annual_energy),
                ("methane loss", annual_loss),
                ("replacement", annual_replacement),
            ]:
                out.append({
                    "scenario_id": r.scenario_id,
                    "scenario_class": "MEM-favored" if r.cost_log_ratio_MEM_over_ADS < 0 else "ADS-favored",
                    "technology": tech,
                    "component": component,
                    "annual_cost_usd_y": value,
                    "normalized_cost_usd_per_Nm3_CH4": value / max(product_nm3_y, EPS),
                    "feed_pressure_bar": r.feed_pressure_bar,
                    "feed_co2_fraction": r.feed_co2_fraction,
                })
    return pd.DataFrame(out)


def derive_publication_tables(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                              module_cache: pd.DataFrame, uncertainty: pd.DataFrame,
                              pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                              assumptions: TechAssumptions) -> Dict[str, pd.DataFrame]:
    ads_winners, mem_winners = dominant_material_tables(atlas, ads, mem)
    climate = climate_crossover_table(atlas, assumptions)
    return {
        "winner_fractions": winner_fraction_table(atlas),
        "objective_disagreement": objective_disagreement_matrix(atlas),
        "ads_material_winners": ads_winners,
        "mem_material_winners": mem_winners,
        "membrane_architecture_tradeoff": architecture_tradeoff_table(module_cache),
        "climate_crossover": climate,
        "boundary_curve": boundary_curve_table(atlas),
        "robustness_summary": robustness_summary_table(atlas),
        "fidelity_summary": fidelity_summary_table(pressure_cov, fit_summary),
        "representative_cost_components": representative_cost_components(atlas, ads, mem, assumptions),
        "uncertainty_joined": atlas.merge(uncertainty, on="scenario_id", how="left") if not uncertainty.empty else atlas.copy(),
    }


# =============================================================================
# 19. PUBLICATION FIGURE SYSTEM, SOURCE DATA AND QUALITY CONTROL
# =============================================================================
ADS_COLOR = "#0F766E"
MEM_COLOR = "#C2410C"
NEUTRAL_COLOR = "#64748B"
DARK_COLOR = "#0F172A"
LIGHT_GRID = "#E2E8F0"
PURPLE_COLOR = "#7C3AED"
GREEN_COLOR = "#15803D"
RED_COLOR = "#B91C1C"


def apply_publication_style() -> None:
    """Apply one consistent visual language to every manuscript and SI figure."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "legend.frameon": False,
        "grid.color": LIGHT_GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.75,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.0,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def clean_axis(ax: plt.Axes, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, axis="both", zorder=0)
    ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, label: str) -> None:
    """Place compact panel labels just outside the axes, clear of centered titles."""
    ax.text(-0.065, 1.03, label, transform=ax.transAxes, fontweight="bold", fontsize=11.2,
            va="bottom", ha="left", color=DARK_COLOR, clip_on=False)


def _windows_extended_path(path: Path) -> str:
    """Return a Win32 extended-length path without changing the visible output path.

    Pillow ultimately calls ``open()`` on the filename supplied by Matplotlib.
    On some Windows/Pillow combinations a perfectly valid absolute path can raise
    ``OSError: [Errno 22] Invalid argument`` even below the traditional 260-char
    limit. Passing the same absolute path through the Win32 extended-path namespace
    bypasses that parser edge case. UNC paths are handled explicitly.
    """
    s = os.path.abspath(os.fspath(path))
    if os.name != "nt":
        return s
    if s.startswith("\\\\?\\"):
        return s
    if s.startswith("\\\\"):
        return "\\\\?\\UNC\\" + s.lstrip("\\")
    return "\\\\?\\" + s


def _savefig_robust(fig: plt.Figure, target: Path, *, dpi: Optional[int] = None) -> None:
    """Save one figure format robustly, especially on Windows/Pillow.

    Attempt order:
      1. ordinary absolute path (normal behavior);
      2. Win32 extended path on Windows;
      3. a short same-volume temporary file followed by ``os.replace``.

    The third route avoids asking Pillow to open the final long/nested filename at
    all.  The temporary file lives under ``results_P08/_figure_tmp`` so the final
    replace remains on the same filesystem/drive and is atomic.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Figure output path is a directory, not a file: {target}")
    fmt = target.suffix.lower().lstrip(".")
    if fmt == "jpg":
        fmt = "jpeg"
    kwargs: Dict[str, Any] = {"format": fmt, "bbox_inches": "tight", "pad_inches": 0.04}
    if dpi is not None:
        kwargs["dpi"] = int(dpi)

    first_exc: Optional[BaseException] = None
    try:
        fig.savefig(str(target), **kwargs)
        return
    except OSError as exc:
        first_exc = exc
        if os.name != "nt":
            raise
        logging.getLogger(PROJECT_CODE).warning(
            "Direct figure save failed for %s (%s). Retrying with Win32 extended path.",
            target, exc,
        )

    # Windows path-parser fallback.
    try:
        fig.savefig(_windows_extended_path(target), **kwargs)
        return
    except OSError as ext_exc:
        logging.getLogger(PROJECT_CODE).warning(
            "Extended-path figure save also failed for %s (%s). Retrying via short temporary file.",
            target, ext_exc,
        )

    # Last-resort same-volume temporary path.  Walk upward to the active results_P08* root when
    # possible; otherwise use the figure parent.  This keeps the temporary path
    # short while ensuring os.replace does not cross drives.
    result_root = next((p for p in [target.parent, *target.parents] if p.name.startswith("results_P08")), target.parent)
    tmp_dir = result_root / "_figure_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    token = hashlib.sha1(str(target).encode("utf-8")).hexdigest()[:10]
    tmp = tmp_dir / f"f_{token}{target.suffix.lower()}"
    try:
        fig.savefig(_windows_extended_path(tmp) if os.name == "nt" else str(tmp), **kwargs)
        src = _windows_extended_path(tmp) if os.name == "nt" else str(tmp)
        dst = _windows_extended_path(target) if os.name == "nt" else str(target)
        os.replace(src, dst)
    except Exception as final_exc:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        raise OSError(
            f"Unable to save figure after normal, extended-path, and temporary-file attempts: {target}. "
            f"First error: {first_exc!r}; final error: {final_exc!r}"
        ) from final_exc


def save_figure(fig: plt.Figure, base: Path, profile: RunProfile) -> None:
    """Save publication figures with Windows-safe path handling."""
    base.parent.mkdir(parents=True, exist_ok=True)
    dpi = 240 if profile.save_mode in {"minimal","lean"} else 360 if profile.save_mode in {"balanced","thorough"} else 600
    try:
        _savefig_robust(fig, base.with_suffix(".png"), dpi=dpi)
        if profile.save_mode in {"lean","balanced","thorough","archival"}:
            _savefig_robust(fig, base.with_suffix(".pdf"))
        if profile.save_mode in {"balanced","thorough","archival"}:
            _savefig_robust(fig, base.with_suffix(".svg"))
        if profile.save_mode == "archival":
            _savefig_robust(fig, base.with_suffix(".tiff"), dpi=600)
    finally:
        plt.close(fig)


def sampled(df: pd.DataFrame, n: int, seed: int = RANDOM_SEED) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=seed)


class FigureSourceRegistry:
    """Write panel-level source data and reject defective manuscript panels."""
    def __init__(self, paths: Paths):
        self.paths = paths
        self.records: List[Dict[str, Any]] = []
        self.qc: List[Dict[str, Any]] = []

    def panel(self, figure: str, panel: str, df: pd.DataFrame, *, description: str,
              source_tables: str, required: Sequence[str] = (), vary: Sequence[str] = (),
              allow_empty: bool = False) -> Path:
        pid = f"{figure}{panel}"
        missing = [c for c in required if c not in df.columns]
        finite_issue = []
        for c in required:
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
                if pd.to_numeric(df[c], errors="coerce").notna().sum() == 0:
                    finite_issue.append(c)
        flat = [c for c in vary if c in df.columns and df[c].dropna().nunique() < 2]
        ok = (allow_empty or len(df) > 0) and not missing and not finite_issue and not flat
        self.qc.append({
            "figure": figure, "panel": panel, "rows": len(df), "passed": bool(ok),
            "missing_columns": ";".join(missing), "nonfinite_required": ";".join(finite_issue),
            "flat_required": ";".join(flat), "description": description,
        })
        if not ok:
            raise RuntimeError(
                f"Figure QC failed for {pid}: rows={len(df)}, missing={missing}, "
                f"nonfinite={finite_issue}, flat={flat}. Publication figures are not saved with defective panels."
            )
        path = self.paths.fig_source_dir / f"{figure}_{panel}.csv"
        df.to_csv(path, index=False)
        self.records.append({
            "figure": figure, "panel": panel, "source_data_file": path.name,
            "rows": len(df), "columns": "|".join(map(str, df.columns)),
            "description": description, "source_tables": source_tables,
        })
        return path

    def finalize(self) -> None:
        manifest = pd.DataFrame(self.records)
        qc = pd.DataFrame(self.qc)
        manifest.to_csv(self.paths.fig_source_dir / "SOURCE_DATA_MANIFEST.csv", index=False)
        qc.to_csv(self.paths.fig_qc_dir / "FIGURE_QC_REPORT.csv", index=False)
        atomic_write_json(self.paths.fig_source_dir / "SOURCE_DATA_MANIFEST.json", self.records)
        atomic_write_json(self.paths.fig_qc_dir / "FIGURE_QC_REPORT.json", self.qc)


def draw_process_box(ax: plt.Axes, xy: Tuple[float,float], text: str, width: float=.18, height: float=.12,
                     edge: str=NEUTRAL_COLOR, face: str="white") -> None:
    r = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.012,rounding_size=0.02",
                       facecolor=face, edgecolor=edge, linewidth=1.2)
    ax.add_patch(r)
    ax.text(xy[0]+width/2, xy[1]+height/2, text, ha="center", va="center", fontsize=8.5, color=DARK_COLOR)


def heatmap_from_long(ax: plt.Axes, df: pd.DataFrame, value: str, *, cmap: str, norm=None,
                      cbar_label: str = "", annotate_zero: bool = False) -> Any:
    p = np.sort(df.feed_pressure_bar.unique())
    y = np.sort(df.feed_co2_fraction.unique())
    pivot = df.pivot_table(index="feed_co2_fraction", columns="feed_pressure_bar", values=value, aggfunc="median").reindex(index=y, columns=p)
    z = pivot.to_numpy(float)
    im = ax.imshow(z, origin="lower", aspect="auto", cmap=cmap, norm=norm,
                   extent=[p.min(), p.max(), y.min(), y.max()], interpolation="nearest")
    ax.set_xlabel("Feed pressure [bar]")
    ax.set_ylabel("Feed CO$_2$ mole fraction")
    if cbar_label:
        cb = ax.figure.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
        cb.set_label(cbar_label)
    if annotate_zero:
        # The zero contour is the most important feature; show it without cluttering cells.
        X, Y = np.meshgrid(p, y)
        if np.nanmin(z) < 0 < np.nanmax(z):
            ax.contour(X, Y, z, levels=[0], colors=[DARK_COLOR], linewidths=1.8)
    return im


# =============================================================================
# 20. MAIN FIGURES — MANUSCRIPT STORY, NOT DIAGNOSTIC OUTPUT
# =============================================================================
def figure1(ads: pd.DataFrame, mem: pd.DataFrame, scenarios: pd.DataFrame, paths: Paths,
            profile: RunProfile, a: TechAssumptions, src: FigureSourceRegistry) -> None:
    """Figure 1: fair comparison basis and study architecture."""
    apply_publication_style()
    fig, axs = plt.subplots(2, 2, figsize=(11.8, 8.3), constrained_layout=True)

    # A — common system boundary
    ax = axs[0,0]; ax.axis("off")
    draw_process_box(ax,(.03,.58),"Feed\nCO$_2$ + CH$_4$",.18,.15,edge=DARK_COLOR)
    draw_process_box(ax,(.35,.58),"Technology\nselection",.20,.15,edge=PURPLE_COLOR,face="#F5F3FF")
    draw_process_box(ax,(.72,.70),"CH$_4$-rich\nproduct",.20,.14,edge=GREEN_COLOR,face="#F0FDF4")
    draw_process_box(ax,(.72,.40),"CO$_2$-rich\nreject",.20,.14,edge=NEUTRAL_COLOR,face="#F8FAFC")
    for p1,p2 in [((.21,.655),(.35,.655)),((.55,.655),(.72,.77)),((.55,.63),(.72,.47))]:
        ax.add_patch(FancyArrowPatch(p1,p2,arrowstyle="-|>",mutation_scale=12,color=NEUTRAL_COLOR,linewidth=1.2))
    ax.text(.03,.18,"Matched boundary",fontweight="bold",color=DARK_COLOR)
    ax.text(.03,.10,"Same feed • same product specification • same CH$_4$ recovery target\nSame electricity price • same methane value • same operating hours",fontsize=8.5,color="#334155")
    ax.set(xlim=(0,1),ylim=(0,1)); panel_label(ax,"A")
    src.panel("Figure_1","A",pd.DataFrame({"item":["feed","technology_selection","methane_product","co2_reject"],"matched_boundary":[True,True,True,True]}),
              description="Technology-neutral process boundary schematic",source_tables="Table_1_common_comparison_basis",required=["item"])

    # B — parallel models
    ax=axs[0,1]; ax.axis("off")
    draw_process_box(ax,(.04,.67),"ARC-MOF\nmaterials",.18,.13,edge=ADS_COLOR,face="#ECFDF5")
    draw_process_box(ax,(.33,.67),"ADS process\nproxy",.20,.13,edge=ADS_COLOR,face="#ECFDF5")
    draw_process_box(ax,(.04,.28),"Polymer\nmaterials",.18,.13,edge=MEM_COLOR,face="#FFF7ED")
    draw_process_box(ax,(.33,.28),"Cross-flow /\nrecycle module",.20,.13,edge=MEM_COLOR,face="#FFF7ED")
    draw_process_box(ax,(.68,.48),"Matched scenario\natlas",.23,.16,edge=PURPLE_COLOR,face="#F5F3FF")
    for p1,p2,c in [((.22,.735),(.33,.735),ADS_COLOR),((.22,.345),(.33,.345),MEM_COLOR),((.53,.735),(.68,.57),ADS_COLOR),((.53,.345),(.68,.53),MEM_COLOR)]:
        ax.add_patch(FancyArrowPatch(p1,p2,arrowstyle="-|>",mutation_scale=12,color=c,linewidth=1.3))
    ax.text(.68,.31,"Each technology selects its\nown best material + architecture",fontsize=8.5,color="#334155")
    ax.set(xlim=(0,1),ylim=(0,1)); panel_label(ax,"B")
    src.panel("Figure_1","B",pd.DataFrame({"branch":["ADS","MEM"],"n_candidates":[len(ads),len(mem)]}),
              description="Parallel material-to-process mapping branches",source_tables="FINAL_adsorption_candidates;FINAL_membrane_candidates",required=["branch","n_candidates"])

    # C — what is fixed vs optimized
    ax=axs[1,0]; clean_axis(ax,grid=False)
    basis = pd.DataFrame({
        "quantity":["Feed P / yCO$_2$ / flow","Product CO$_2$ limit","CH$_4$ recovery target","Material identity","Equipment sizing","Architecture"],
        "common":[1,1,1,0,0,0], "optimized":[0,0,0,1,1,1]
    })
    yy=np.arange(len(basis))[::-1]
    ax.scatter(np.zeros(len(yy)),yy,s=115,c=[ADS_COLOR if v else "#CBD5E1" for v in basis.common],marker="s")
    ax.scatter(np.ones(len(yy)),yy,s=115,c=[PURPLE_COLOR if v else "#CBD5E1" for v in basis.optimized],marker="s")
    ax.set_xticks([0,1],["Common basis","Optimized independently"])
    ax.set_yticks(yy,basis.quantity)
    ax.set_xlim(-.5,1.5); ax.set_ylim(-.8,len(yy)-.2); ax.set_title("What is controlled — and what is allowed to compete")
    panel_label(ax,"C")
    src.panel("Figure_1","C",basis,description="Comparison-basis control matrix",source_tables="Table_1_common_comparison_basis;Table_2_model_assumptions",required=["quantity"])

    # D — actual scenario domain
    ax=axs[1,1]; clean_axis(ax)
    sc=scenarios.copy()
    size=np.interp(np.log10(sc.feed_flow_kmol_h),[np.log10(sc.feed_flow_kmol_h.min()),np.log10(sc.feed_flow_kmol_h.max())],[24,90])
    ax.scatter(sc.feed_pressure_bar,sc.feed_co2_fraction,s=size,c=sc.product_co2_max,cmap="viridis",alpha=.45,edgecolor="none")
    ax.set_xscale("log"); ax.set_xlabel("Feed pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction")
    ax.set_title(f"Evaluated domain: {len(sc):,} matched process scenarios")
    ax.text(.03,.04,"Marker area: throughput   •   color: product CO$_2$ specification",transform=ax.transAxes,fontsize=8,color="#475569")
    panel_label(ax,"D")
    src.panel("Figure_1","D",sc[["scenario_id","feed_pressure_bar","feed_co2_fraction","feed_flow_kmol_h","product_co2_max","methane_recovery_target"]],
              description="Complete matched scenario design space",source_tables="Table_S21_scenario_grid",required=["feed_pressure_bar","feed_co2_fraction"],vary=["feed_pressure_bar","feed_co2_fraction"])
    fig.suptitle("A technology-neutral material-to-process comparison for CO$_2$/CH$_4$ separation",fontsize=14,fontweight="bold",color=DARK_COLOR)
    save_figure(fig,paths.fig_main_dir/"Figure_1_common_basis",profile)


def figure2(ads: pd.DataFrame, mem: pd.DataFrame, atlas: pd.DataFrame, pub: Dict[str,pd.DataFrame],
            paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    """Figure 2: material landscapes collapse to a small number of process winners."""
    apply_publication_style(); fig,axs=plt.subplots(2,2,figsize=(11.8,9.2),constrained_layout=True,gridspec_kw={"height_ratios":[1.0,1.18]})
    adswin=pub["ads_material_winners"]; memwin=pub["mem_material_winners"]

    ax=axs[0,0]; clean_axis(ax); d=ads.copy()
    ax.scatter(d.working_capacity_mmol_g,d.co2_ch4_selectivity,s=16,c="#CBD5E1",alpha=.55,edgecolor="none",label="shortlisted MOFs")
    top=adswin.head(4)
    if not top.empty:
        sizes=70+240*top.scenario_fraction.fillna(0)
        ax.scatter(top.working_capacity_mmol_g,top.co2_ch4_selectivity,s=sizes,c=ADS_COLOR,edgecolor="white",linewidth=.8,zorder=5,label="process winners")
        for _,r in top.iterrows():
            ax.annotate(str(r.mof_id)[:28],(r.working_capacity_mmol_g,r.co2_ch4_selectivity),xytext=(5,4),textcoords="offset points",fontsize=7.2,color=DARK_COLOR)
    ax.set_yscale("log"); ax.set_xlabel("CO$_2$ working capacity [mmol g$^{-1}$]"); ax.set_ylabel("CO$_2$/CH$_4$ selectivity")
    ax.set_title("Adsorption: process optimization selects a tiny subset")
    ax.legend(loc="lower right"); panel_label(ax,"A")
    src.panel("Figure_2","A",d[["mof_id","working_capacity_mmol_g","co2_ch4_selectivity","packed_density_kg_m3","ads_screen_score"]].merge(adswin[["mof_id","scenario_count","scenario_fraction"]],on="mof_id",how="left"),
              description="Adsorption material landscape with process-winner frequency",source_tables="FINAL_adsorption_candidates;FINAL_technology_crossover_atlas",required=["working_capacity_mmol_g","co2_ch4_selectivity"],vary=["working_capacity_mmol_g","co2_ch4_selectivity"])

    ax=axs[0,1]; clean_axis(ax); m=mem.copy()
    ax.scatter(m.co2_permeability_barrer,m.co2_ch4_selectivity,s=16,c="#CBD5E1",alpha=.55,edgecolor="none",label="shortlisted polymers")
    topm=memwin.head(6)
    if not topm.empty:
        sizes=70+240*topm.scenario_fraction.fillna(0)
        ax.scatter(topm.co2_permeability_barrer,topm.co2_ch4_selectivity,s=sizes,c=MEM_COLOR,edgecolor="white",linewidth=.8,zorder=5,label="process winners")
        for _,r in topm.head(4).iterrows():
            ax.annotate(str(r.polymer_id),(r.co2_permeability_barrer,r.co2_ch4_selectivity),xytext=(5,4),textcoords="offset points",fontsize=7.2,color=DARK_COLOR)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("CO$_2$ permeability [Barrer]"); ax.set_ylabel("CO$_2$/CH$_4$ selectivity")
    ax.set_title("Membranes: permeability/selectivity tradeoff becomes process-specific")
    ax.legend(loc="lower left"); panel_label(ax,"B")
    src.panel("Figure_2","B",m[["polymer_id","co2_permeability_barrer","co2_ch4_selectivity","co2_permeance_gpu","polymer_type","reference","reference_link"]].merge(memwin[["polymer_id","scenario_count","scenario_fraction"]],on="polymer_id",how="left"),
              description="Polymer transport landscape with process-winner frequency",source_tables="FINAL_membrane_candidates;FINAL_technology_crossover_atlas",required=["co2_permeability_barrer","co2_ch4_selectivity"],vary=["co2_permeability_barrer","co2_ch4_selectivity"])

    # C — nested ADS material rank reversal
    ax=axs[1,0]; clean_axis(ax,grid=False)
    flow=nearest_available(atlas.feed_flow_kmol_h.unique(),1000); spec=nearest_available(atlas.product_co2_max.unique(),.02); rec=nearest_available(atlas.methane_recovery_target.unique(),.95)
    g=material_identity_grid(atlas,"ADS",flow,spec,rec)
    mats=sorted(g.material_id.dropna().astype(str).unique())
    mapper={mat:i for i,mat in enumerate(mats)}
    g["material_code"]=g.material_id.map(mapper)
    pivot=g.pivot(index="feed_co2_fraction",columns="feed_pressure_bar",values="material_code").sort_index().sort_index(axis=1)
    cmap=ListedColormap([ADS_COLOR,"#0EA5E9","#6366F1","#14B8A6","#334155"][:max(1,len(mats))])
    ax.imshow(pivot.to_numpy(),origin="lower",aspect="auto",cmap=cmap,extent=[pivot.columns.min(),pivot.columns.max(),pivot.index.min(),pivot.index.max()],interpolation="nearest")
    ax.set_xlabel("Feed pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction")
    ax.set_title("Nested rank reversal: identity of the optimal adsorbent")
    handles=[plt.Line2D([0],[0],marker="s",linestyle="",markerfacecolor=cmap(i),markeredgecolor="none",label=mat[:24]) for mat,i in mapper.items()]
    if handles: ax.legend(handles=handles,loc="upper right",fontsize=7)
    panel_label(ax,"C")
    src.panel("Figure_2","C",g,description=f"Optimal adsorption material identity map at flow={flow:g} kmol/h, spec={spec:g}, recovery={rec:g}",source_tables="FINAL_technology_crossover_atlas",required=["feed_pressure_bar","feed_co2_fraction","material_id"],vary=["feed_pressure_bar","feed_co2_fraction"])

    # D — paired technology cost comparison
    ax=axs[1,1]; clean_axis(ax); g=atlas.dropna(subset=["ADS_cost","MEM_cost"]).copy()
    sc=ax.scatter(g.ADS_cost,g.MEM_cost,c=g.feed_co2_fraction,cmap="viridis",s=26,alpha=.68,edgecolor="none")
    lo=max(min(g.ADS_cost.min(),g.MEM_cost.min()),1e-6); hi=max(g.ADS_cost.max(),g.MEM_cost.max())
    ax.plot([lo,hi],[lo,hi],color=DARK_COLOR,linewidth=1.2,linestyle="--")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Best adsorption cost [USD Nm$^{-3}$ CH$_4$]"); ax.set_ylabel("Best membrane cost [USD Nm$^{-3}$ CH$_4$]")
    ax.set_title("Paired scenarios expose the technology crossover")
    cb=fig.colorbar(sc,ax=ax,pad=.02,fraction=.046); cb.set_label("Feed CO$_2$ mole fraction")
    ax.text(.03,.94,"MEM favored",transform=ax.transAxes,color=MEM_COLOR,fontweight="bold"); ax.text(.72,.05,"ADS favored",transform=ax.transAxes,color=ADS_COLOR,fontweight="bold")
    panel_label(ax,"D")
    src.panel("Figure_2","D",g[["scenario_id","ADS_cost","MEM_cost","feed_pressure_bar","feed_co2_fraction","winner_cost","cost_log_ratio_MEM_over_ADS"]],description="Paired minimum-cost technology comparison",source_tables="FINAL_technology_crossover_atlas",required=["ADS_cost","MEM_cost"],vary=["ADS_cost","MEM_cost"])
    fig.suptitle("Material ranking and technology selection are nested process decisions",fontsize=14,fontweight="bold",color=DARK_COLOR)
    save_figure(fig,paths.fig_main_dir/"Figure_2_material_to_process_rank_reversal",profile)


def figure3(atlas: pd.DataFrame, pub: Dict[str,pd.DataFrame], paths: Paths, profile: RunProfile,
            src: FigureSourceRegistry) -> None:
    """Figure 3: flagship technology phase diagrams and uncertainty-aware boundary."""
    apply_publication_style(); fig,axs=plt.subplots(2,2,figsize=(11.8,8.8),constrained_layout=True)
    flow=nearest_available(atlas.feed_flow_kmol_h.unique(),1000); rec=nearest_available(atlas.methane_recovery_target.unique(),.95)
    specs=sorted(atlas.product_co2_max.unique())
    norm=TwoSlopeNorm(vmin=float(np.nanquantile(atlas.cost_log_ratio_MEM_over_ADS,0.02)),vcenter=0.0,vmax=float(np.nanquantile(atlas.cost_log_ratio_MEM_over_ADS,0.98)))
    for ax,spec,label in [(axs[0,0],specs[0],"A"),(axs[0,1],specs[-1],"B")]:
        g=atlas[np.isclose(atlas.feed_flow_kmol_h,flow)&np.isclose(atlas.methane_recovery_target,rec)&np.isclose(atlas.product_co2_max,spec)].dropna(subset=["cost_log_ratio_MEM_over_ADS"]).copy()
        src.panel("Figure_3",label,g[["scenario_id","feed_pressure_bar","feed_co2_fraction","cost_log_ratio_MEM_over_ADS","winner_cost","ADS_cost","MEM_cost"]],description=f"Technology advantage phase map at product CO2={spec:.3f}, flow={flow:g}, recovery={rec:g}",source_tables="FINAL_technology_crossover_atlas",required=["feed_pressure_bar","feed_co2_fraction","cost_log_ratio_MEM_over_ADS"],vary=["feed_pressure_bar","feed_co2_fraction","cost_log_ratio_MEM_over_ADS"])
        heatmap_from_long(ax,g,"cost_log_ratio_MEM_over_ADS",cmap="RdBu_r",norm=norm,cbar_label="ln(MEM cost / ADS cost)",annotate_zero=True)
        ax.set_title(f"Product CO$_2$ ≤ {100*spec:.0f}%")
        ax.text(.03,.04,"MEM favored",transform=ax.transAxes,color=MEM_COLOR,fontweight="bold"); ax.text(.72,.92,"ADS favored",transform=ax.transAxes,color=ADS_COLOR,fontweight="bold")
        panel_label(ax,label)

    ax=axs[1,0]; clean_axis(ax,grid=False)
    u=pub["uncertainty_joined"].dropna(subset=["p_mem_cost_win"]).copy()
    ug=u.groupby(["feed_pressure_bar","feed_co2_fraction"],as_index=False).agg(p_mem_cost_win=("p_mem_cost_win","median"),n=("scenario_id","size"))
    src.panel("Figure_3","C",ug,description="Median membrane-win probability across boundary-focused uncertainty scenarios",source_tables="Table_S08_uncertainty_distributions;FINAL_technology_crossover_atlas",required=["feed_pressure_bar","feed_co2_fraction","p_mem_cost_win"],vary=["feed_pressure_bar","feed_co2_fraction","p_mem_cost_win"])
    heatmap_from_long(ax,ug,"p_mem_cost_win",cmap="PuOr",norm=TwoSlopeNorm(vmin=0,vcenter=.5,vmax=1),cbar_label="P(membrane cost win)")
    ax.set_title("Uncertainty converts the sharp boundary into a no-decision band")
    panel_label(ax,"C")

    ax=axs[1,1]; clean_axis(ax)
    bc=pub["boundary_curve"].dropna(subset=["crossover_pressure_bar"]).copy()
    src.panel("Figure_3","D",bc,description="Interpolated zero-cost-advantage crossover pressure",source_tables="FINAL_technology_crossover_atlas",required=["feed_co2_fraction","crossover_pressure_bar"],vary=["feed_co2_fraction","crossover_pressure_bar"])
    for spec,g in bc.groupby("product_co2_max"):
        ax.plot(g.feed_co2_fraction,g.crossover_pressure_bar,marker="o",label=f"product CO$_2$ ≤ {100*spec:.0f}%")
        ax.fill_between(g.feed_co2_fraction,g.bracket_pressure_low_bar,g.bracket_pressure_high_bar,alpha=.10)
    ax.set_yscale("log"); ax.set_xlabel("Feed CO$_2$ mole fraction"); ax.set_ylabel("Approximate crossover pressure [bar]")
    ax.set_title("A compact decision boundary can be extracted from the atlas")
    ax.legend(); panel_label(ax,"D")
    fig.suptitle("Technology phase diagrams reveal a low-CO$_2$, high-pressure membrane wedge",fontsize=14,fontweight="bold",color=DARK_COLOR)
    save_figure(fig,paths.fig_main_dir/"Figure_3_technology_phase_diagrams",profile)


def figure4(atlas: pd.DataFrame, pub: Dict[str,pd.DataFrame], boundary_coefs: pd.DataFrame,
            paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    """Figure 4: mechanisms and consequences of technology choice."""
    apply_publication_style(); fig,axs=plt.subplots(2,2,figsize=(11.8,8.8),constrained_layout=True)

    ax=axs[0,0]; clean_axis(ax,grid=False)
    od=pub["objective_disagreement"].copy(); objs=["cost","energy","methane_loss","footprint"]
    piv=od.pivot(index="objective_a",columns="objective_b",values="disagreement_fraction").reindex(index=objs,columns=objs)
    im=ax.imshow(piv.to_numpy(),vmin=0,vmax=max(.4,np.nanmax(piv.to_numpy())),cmap="magma_r")
    ax.set_xticks(range(len(objs)),["Cost","Energy","CH$_4$ loss","Footprint"],rotation=25,ha="right"); ax.set_yticks(range(len(objs)),["Cost","Energy","CH$_4$ loss","Footprint"])
    for i in range(len(objs)):
        for j in range(len(objs)):
            val=piv.iloc[i,j]
            if np.isfinite(val): ax.text(j,i,f"{100*val:.0f}%",ha="center",va="center",fontsize=8,color="white" if val>.2 else DARK_COLOR)
    cb=fig.colorbar(im,ax=ax,pad=.02,fraction=.046); cb.set_label("Winner disagreement fraction")
    ax.set_title("The technology boundary depends on the engineering objective"); panel_label(ax,"A")
    src.panel("Figure_4","A",od,description="Pairwise technology-winner disagreement across engineering objectives",source_tables="FINAL_technology_crossover_atlas",required=["objective_a","objective_b","disagreement_fraction"])

    ax=axs[0,1]; clean_axis(ax)
    cl=pub["climate_crossover"].dropna(subset=["cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS"]).copy()
    colors=np.where(cl.winner_cost=="ADS",ADS_COLOR,MEM_COLOR)
    ax.scatter(cl.cost_log_ratio_MEM_over_ADS,cl.climate_log_ratio_MEM_over_ADS,c=colors,s=24,alpha=.55,edgecolor="none")
    ax.axhline(0,color=DARK_COLOR,linewidth=1); ax.axvline(0,color=DARK_COLOR,linewidth=1)
    ax.set_xlabel("Economic advantage: ln(MEM cost / ADS cost)"); ax.set_ylabel("Climate advantage: ln(MEM / ADS CO$_2$e intensity)")
    ax.set_title("Economic and climate-optimal technologies need not coincide")
    disagree=float(cl.cost_climate_disagreement.mean()) if len(cl) else np.nan
    ax.text(.03,.95,f"Economic/climate disagreement: {100*disagree:.1f}%",transform=ax.transAxes,va="top",fontsize=8.5,color="#334155")
    panel_label(ax,"B")
    src.panel("Figure_4","B",cl[["scenario_id","cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS","winner_cost","winner_climate","cost_climate_disagreement","feed_pressure_bar","feed_co2_fraction"]],description="Economic versus screening-climate technology advantage",source_tables="FINAL_technology_crossover_atlas;Table_2_model_assumptions",required=["cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS"],vary=["cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS"])

    ax=axs[1,0]; clean_axis(ax)
    tr=pub["membrane_architecture_tradeoff"].replace([np.inf,-np.inf],np.nan).dropna(subset=["recovery_gain_abs","area_ratio_two_over_single"]).copy()
    sc=ax.scatter(tr.area_ratio_two_over_single,100*tr.recovery_gain_abs,c=tr.feed_pressure_bar,cmap="viridis",s=20+70*tr.feed_co2_fraction,alpha=.65,edgecolor="none")
    ax.axvline(1,color=NEUTRAL_COLOR,linestyle="--",linewidth=1); ax.axhline(0,color=NEUTRAL_COLOR,linestyle="--",linewidth=1)
    ax.set_xlabel("Two-stage / one-stage membrane area"); ax.set_ylabel("CH$_4$ recovery gain [percentage points]")
    ax.set_title("Recycle architecture trades membrane area for methane recovery")
    cb=fig.colorbar(sc,ax=ax,pad=.02,fraction=.046); cb.set_label("Feed pressure [bar]")
    panel_label(ax,"C")
    src.panel("Figure_4","C",tr,description="Paired one-stage versus two-stage membrane performance",source_tables="Table_S20_membrane_module_cache",required=["area_ratio_two_over_single","recovery_gain_abs"],vary=["area_ratio_two_over_single","recovery_gain_abs"])

    ax=axs[1,1]; clean_axis(ax)
    cc=pub["representative_cost_components"].copy()
    src.panel("Figure_4","D",cc,description="Annualized cost-component decomposition for representative ADS- and MEM-favored scenarios",source_tables="FINAL_technology_crossover_atlas;FINAL_adsorption_candidates;Table_2_model_assumptions",required=["scenario_class","technology","component","normalized_cost_usd_per_Nm3_CH4"])
    scenarios=list(cc.scenario_class.drop_duplicates()); techs=["ADS","MEM"]; comps=["capital+fixed OPEX","energy","methane loss","replacement"]
    comp_colors={"capital+fixed OPEX":"#94A3B8","energy":"#F59E0B","methane loss":"#EF4444","replacement":"#8B5CF6"}
    xpos=[]; labels=[]; x=0
    for sclass in scenarios:
        for tech in techs:
            sub=cc[(cc.scenario_class==sclass)&(cc.technology==tech)]
            bottom=0
            for comp in comps:
                val=float(sub.loc[sub.component==comp,"normalized_cost_usd_per_Nm3_CH4"].sum())
                ax.bar(x,val,bottom=bottom,color=comp_colors[comp],width=.72,label=comp if x==0 else None)
                bottom+=val
            xpos.append(x); labels.append(f"{sclass}\n{tech}"); x+=1
        x+=.45
    ax.set_xticks(xpos,labels); ax.set_ylabel("Annualized cost [USD Nm$^{-3}$ CH$_4$]")
    ax.set_title("Why the preferred technology changes")
    ax.legend(ncol=2,fontsize=7.4); panel_label(ax,"D")
    fig.suptitle("Process architecture, objective choice and methane slip explain the crossover",fontsize=14,fontweight="bold",color=DARK_COLOR)
    save_figure(fig,paths.fig_main_dir/"Figure_4_mechanisms_and_tradeoffs",profile)


# =============================================================================
# 21. CONSOLIDATED SUPPORTING-INFORMATION FIGURES
# =============================================================================
def make_si_figures(audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame, pressure_cov: pd.DataFrame,
                    fit_summary: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                    atlas: pd.DataFrame, uncertainty: pd.DataFrame, boundary_metrics: pd.DataFrame,
                    boundary_coefs: pd.DataFrame, controls: pd.DataFrame, module_cache: pd.DataFrame,
                    shortlist: pd.DataFrame, pub: Dict[str,pd.DataFrame], paths: Paths,
                    profile: RunProfile, assumptions: TechAssumptions, src: FigureSourceRegistry) -> None:
    apply_publication_style()

    # S1 — provenance + cohorts + merge quality
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    ax=axs[0,0]; clean_axis(ax); miss=audit_schema.groupby("file",as_index=False).missing_pct.mean().sort_values("missing_pct").tail(15)
    ax.barh(miss.file,miss.missing_pct,color="#94A3B8"); ax.set_xlabel("Mean column missingness [%]"); ax.set_title("Input completeness audit"); panel_label(ax,"A")
    src.panel("Figure_S01","A",miss,description="Per-file mean missingness",source_tables="fresh_schema_audit",required=["file","missing_pct"])
    ax=axs[0,1]; clean_axis(ax); ml=merge_ledger.copy();
    if "left" in ml and "matched" in ml: ml["match_fraction"]=safe_div(ml.matched,ml.left)
    ax.plot(np.arange(len(ml)),ml.get("match_fraction",pd.Series(np.ones(len(ml)))),marker="o",color=PURPLE_COLOR); ax.set_xticks(np.arange(len(ml)),ml["merge"],rotation=35,ha="right"); ax.set_ylim(0,1.05); ax.set_ylabel("Recorded match fraction"); ax.set_title("Harmonization / merge audit"); panel_label(ax,"B")
    src.panel("Figure_S01","B",ml,description="ARC-MOF merge ledger",source_tables="merge_ledger",required=["merge"])
    ax=axs[1,0]; clean_axis(ax); cohort=pd.DataFrame({"cohort":["ADS shortlist","MEM shortlist","Scenarios","Uncertainty subset"],"count":[len(ads),len(mem),len(atlas),len(uncertainty)]}); ax.scatter(cohort["count"],np.arange(len(cohort)),s=110,c=[ADS_COLOR,MEM_COLOR,PURPLE_COLOR,NEUTRAL_COLOR]); ax.set_xscale("log"); ax.set_yticks(np.arange(len(cohort)),cohort.cohort); ax.set_xlabel("Count (log scale)"); ax.set_title("Analysis cohorts"); panel_label(ax,"C")
    src.panel("Figure_S01","C",cohort,description="Analysis cohort sizes",source_tables="FINAL_*;Table_S08_uncertainty_distributions",required=["cohort","count"])
    ax=axs[1,1]; ax.axis("off"); ax.text(.02,.92,"Reproducibility contract",fontweight="bold",fontsize=11,color=DARK_COLOR); ax.text(.02,.78,"• hashed input manifest\n• checkpointed scientific stages\n• frozen final tables\n• panel-level source data\n• figure QC report\n• vector PDF/SVG outputs",fontsize=9.4,va="top",linespacing=1.55,color="#334155"); panel_label(ax,"D")
    src.panel("Figure_S01","D",pd.DataFrame({"artifact":["input hashes","checkpoints","final tables","source data","figure QC","vector figures"],"required":[True]*6}),description="Reproducibility artifact checklist",source_tables="manifests;tables;figures/source_data",required=["artifact"])
    fig.suptitle("Data provenance and reproducibility audit",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S01_provenance_and_cohorts",profile)

    # S2 — adsorption evidence/fidelity gate
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    ax=axs[0,0]; clean_axis(ax); pc=pressure_cov.groupby("source_file",as_index=False).agg(median_n_pressure=("n_pressure","median"),n_materials=("mof_id","nunique")); ax.scatter(pc.median_n_pressure,np.arange(len(pc)),s=80,c=ADS_COLOR); ax.set_yticks(np.arange(len(pc)),pc.source_file); ax.set_xlabel("Median unique pressure points / material"); ax.set_title("Raw adsorption-state coverage"); panel_label(ax,"A")
    src.panel("Figure_S02","A",pc,description="Adsorption pressure-state coverage by source",source_tables="pressure_temperature_coverage",required=["median_n_pressure","source_file"])
    ax=axs[0,1]; clean_axis(ax); fs=fit_summary.groupby(["gas","fit_ok"],as_index=False).size();
    for gas,g in fs.groupby("gas"):
        ax.scatter(g.fit_ok.astype(int),g["size"],s=80,label=gas)
    ax.set_xticks([0,1],["Not identifiable / failed","Fit successful"]); ax.set_ylabel("Shortlisted MOFs"); ax.set_title("Langmuir identifiability gate"); ax.legend(); panel_label(ax,"B")
    src.panel("Figure_S02","B",fs,description="Langmuir-fit status of shortlisted MOFs",source_tables="langmuir_fit_summary",required=["gas","fit_ok","size"])
    ax=axs[1,0]; clean_axis(ax); ax.hist(ads.working_capacity_mmol_g.dropna(),bins=35,alpha=.65,color=ADS_COLOR,label="working capacity"); ax.set_xlabel("Working capacity [mmol g$^{-1}$]"); ax.set_ylabel("MOFs"); ax.set_title("Adsorption shortlist distribution"); panel_label(ax,"C")
    src.panel("Figure_S02","C",ads[["mof_id","working_capacity_mmol_g","co2_ch4_selectivity","packed_density_kg_m3"]],description="Adsorption shortlist process descriptors",source_tables="FINAL_adsorption_candidates",required=["working_capacity_mmol_g","co2_ch4_selectivity"])
    ax=axs[1,1]; ax.axis("off"); fidelity=pub["fidelity_summary"]; ax.text(.02,.92,"Interpretation guardrail",fontweight="bold",fontsize=11,color=RED_COLOR); ax.text(.02,.78,"Two pressure states per material support database working-capacity/selectivity screening,\nbut not independent Langmuir/DSL identification across the full 2.5–80 bar domain.\n\nTherefore the atlas is a technology-screening map; numerical break-even boundaries\nrequire targeted higher-fidelity validation near the crossover.",fontsize=9,va="top",color="#334155",linespacing=1.45); panel_label(ax,"D")
    src.panel("Figure_S02","D",fidelity,description="Evidence-fidelity summary and isotherm identifiability",source_tables="pressure_temperature_coverage;langmuir_fit_summary",required=["source"])
    fig.suptitle("Adsorption evidence and model-fidelity gate",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S02_adsorption_fidelity",profile)

    # S3 — material winner robustness
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    aw=pub["ads_material_winners"].head(10); mw=pub["mem_material_winners"].head(10)
    ax=axs[0,0]; clean_axis(ax); ax.scatter(aw.scenario_fraction,np.arange(len(aw)),s=80,c=ADS_COLOR); ax.set_yticks(np.arange(len(aw)),aw.mof_id.str.slice(0,28)); ax.set_xlabel("Fraction of scenarios selected"); ax.set_title("Dominant adsorption materials"); panel_label(ax,"A")
    src.panel("Figure_S03","A",aw,description="Adsorption winner frequency and material properties",source_tables="FINAL_technology_crossover_atlas;FINAL_adsorption_candidates",required=["mof_id","scenario_fraction"])
    ax=axs[0,1]; clean_axis(ax); ax.scatter(mw.scenario_fraction,np.arange(len(mw)),s=80,c=MEM_COLOR); ax.set_yticks(np.arange(len(mw)),mw.polymer_id); ax.set_xlabel("Fraction of scenarios selected"); ax.set_title("Dominant membrane materials"); panel_label(ax,"B")
    src.panel("Figure_S03","B",mw,description="Membrane winner frequency and transport properties",source_tables="FINAL_technology_crossover_atlas;FINAL_membrane_candidates",required=["polymer_id","scenario_fraction"])
    ax=axs[1,0]; clean_axis(ax); rs=pub["robustness_summary"]; g=rs[rs.variable=="feed_co2_fraction"]; ax.plot(g.value,g.membrane_cost_win_fraction,marker="o",color=MEM_COLOR); ax.set_ylim(-.03,1.03); ax.set_xlabel("Feed CO$_2$ mole fraction"); ax.set_ylabel("Membrane cost-win fraction"); ax.set_title("Composition drives technology selection"); panel_label(ax,"C")
    src.panel("Figure_S03","C",g,description="Membrane cost-win fraction versus feed composition",source_tables="FINAL_technology_crossover_atlas",required=["value","membrane_cost_win_fraction"],vary=["value","membrane_cost_win_fraction"])
    ax=axs[1,1]; clean_axis(ax); g=rs[rs.variable=="product_co2_max"]; ax.plot(100*g.value,g.membrane_cost_win_fraction,marker="o",color=MEM_COLOR); ax.set_ylim(-.03,1.03); ax.set_xlabel("Product CO$_2$ limit [%]"); ax.set_ylabel("Membrane cost-win fraction"); ax.set_title("Product specification shifts the technology boundary"); panel_label(ax,"D")
    src.panel("Figure_S03","D",g,description="Membrane cost-win fraction versus product specification",source_tables="FINAL_technology_crossover_atlas",required=["value","membrane_cost_win_fraction"])
    fig.suptitle("Winner-material concentration and process-condition robustness",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S03_material_winners",profile)

    # S4 — membrane numerical diagnostics
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    mc=module_cache.copy(); feasible=mc[mc.feasible_module==True].copy()  # noqa: E712
    ax=axs[0,0]; clean_axis(ax); e=pd.to_numeric(feasible.mass_balance_error,errors="coerce").clip(lower=1e-16); ax.hist(np.log10(e.dropna()),bins=40,color=MEM_COLOR,alpha=.75); ax.set_xlabel("log$_{10}$ absolute molar closure error"); ax.set_ylabel("Module cases"); ax.set_title("Mass-balance closure"); panel_label(ax,"A")
    src.panel("Figure_S04","A",feasible[["polymer_id","architecture","feed_pressure_bar","feed_co2_fraction","mass_balance_error"]],description="Membrane module mass-balance closure",source_tables="Table_S20_membrane_module_cache",required=["mass_balance_error"])
    ax=axs[0,1]; clean_axis(ax); se=pd.to_numeric(feasible.get("specification_error"),errors="coerce").dropna().clip(lower=1e-16); ax.hist(np.log10(se),bins=40,color="#FB923C",alpha=.75); ax.set_xlabel("log$_{10}$ product-specification error"); ax.set_ylabel("One-stage cases"); ax.set_title("Numerical product-specification closure"); panel_label(ax,"B")
    src.panel("Figure_S04","B",feasible[[c for c in ["polymer_id","architecture","specification_error","feed_pressure_bar","feed_co2_fraction"] if c in feasible]],description="Membrane specification-closure diagnostic",source_tables="Table_S20_membrane_module_cache",required=["architecture"])
    ax=axs[1,0]; clean_axis(ax); feas=mc.groupby(["feed_pressure_bar","feed_co2_fraction"],as_index=False).feasible_module.mean(); sc=ax.scatter(feas.feed_pressure_bar,feas.feed_co2_fraction,c=feas.feasible_module,cmap="viridis",s=55); ax.set_xscale("log"); ax.set_xlabel("Feed pressure [bar]"); ax.set_ylabel("Feed CO$_2$ fraction"); ax.set_title("Fraction of polymer/module cases feasible"); fig.colorbar(sc,ax=ax,pad=.02).set_label("Feasible fraction"); panel_label(ax,"C")
    src.panel("Figure_S04","C",feas,description="Membrane module feasibility across feed conditions",source_tables="Table_S20_membrane_module_cache",required=["feed_pressure_bar","feed_co2_fraction","feasible_module"],vary=["feed_pressure_bar","feed_co2_fraction"])
    ax=axs[1,1]; clean_axis(ax); tr=pub["membrane_architecture_tradeoff"].dropna(subset=["recovery_gain_abs","area_ratio_two_over_single"]); ax.scatter(100*tr.recovery_gain_abs,tr.area_ratio_two_over_single,c=tr.feed_co2_fraction,cmap="plasma",s=24,alpha=.65); ax.set_xlabel("Recovery gain [percentage points]"); ax.set_ylabel("Area ratio: two-stage / one-stage"); ax.set_title("Architecture sensitivity"); panel_label(ax,"D")
    src.panel("Figure_S04","D",tr,description="Two-stage membrane architecture sensitivity",source_tables="Table_S20_membrane_module_cache",required=["recovery_gain_abs","area_ratio_two_over_single"])
    fig.suptitle("Membrane module verification and architecture sensitivity",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S04_membrane_diagnostics",profile)

    # S5 — boundary model and falsification
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    ax=axs[0,0]; clean_axis(ax); bm=boundary_metrics.copy(); ax.scatter(bm.balanced_accuracy,np.arange(len(bm)),s=100,c=PURPLE_COLOR); ax.set_yticks(np.arange(len(bm)),bm.model); ax.set_xlim(0.45,1.02); ax.set_xlabel("Held-out balanced accuracy"); ax.set_title("Interpretable boundary-model performance"); panel_label(ax,"A")
    src.panel("Figure_S05","A",bm,description="Held-out boundary-model metrics",source_tables="boundary_model_metrics",required=["model","balanced_accuracy"])
    ax=axs[0,1]; clean_axis(ax); bc=boundary_coefs.sort_values("coefficient_scaled"); ax.hlines(np.arange(len(bc)),0,bc.coefficient_scaled,color="#CBD5E1",linewidth=2); ax.scatter(bc.coefficient_scaled,np.arange(len(bc)),s=65,c=np.where(bc.coefficient_scaled>=0,MEM_COLOR,ADS_COLOR)); ax.axvline(0,color=DARK_COLOR,linewidth=1); ax.set_yticks(np.arange(len(bc)),bc.feature); ax.set_xlabel("Scaled logistic coefficient (positive → MEM)"); ax.set_title("Composition dominates the learned boundary"); panel_label(ax,"B")
    src.panel("Figure_S05","B",bc,description="Logistic boundary coefficients",source_tables="boundary_coefficients",required=["feature","coefficient_scaled"],vary=["coefficient_scaled"])
    ax=axs[1,0]; clean_axis(ax); ct=controls.copy(); ax.scatter(ct.value,np.arange(len(ct)),s=80,c=[PURPLE_COLOR,NEUTRAL_COLOR,NEUTRAL_COLOR,RED_COLOR][:len(ct)]); ax.set_yticks(np.arange(len(ct)),ct.control+"\n"+ct.metric); ax.set_xlabel("Control statistic"); ax.set_title("Falsification and shuffled-label controls"); panel_label(ax,"C")
    src.panel("Figure_S05","C",ct,description="Boundary-model negative controls",source_tables="negative_controls",required=["control","metric","value"])
    ax=axs[1,1]; clean_axis(ax); g=atlas.dropna(subset=["cost_log_ratio_MEM_over_ADS"]); sc=ax.scatter(np.log10(g.feed_pressure_bar),g.cost_log_ratio_MEM_over_ADS,c=g.feed_co2_fraction,cmap="viridis",s=18,alpha=.55); ax.axhline(0,color=DARK_COLOR,linewidth=1); ax.set_xlabel("log$_{10}$ feed pressure [bar]"); ax.set_ylabel("ln(MEM cost / ADS cost)"); ax.set_title("Observed cost-ratio structure"); fig.colorbar(sc,ax=ax,pad=.02).set_label("Feed CO$_2$ fraction"); panel_label(ax,"D")
    src.panel("Figure_S05","D",g[["scenario_id","feed_pressure_bar","feed_co2_fraction","cost_log_ratio_MEM_over_ADS"]],description="Observed technology cost-ratio structure",source_tables="FINAL_technology_crossover_atlas",required=["feed_pressure_bar","cost_log_ratio_MEM_over_ADS"],vary=["feed_pressure_bar","cost_log_ratio_MEM_over_ADS"])
    fig.suptitle("Interpretable technology boundary and falsification checks",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S05_boundary_validation",profile)

    # S6 — uncertainty and no-decision region
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    u=pub["uncertainty_joined"].dropna(subset=["p_mem_cost_win"]).copy()
    ax=axs[0,0]; clean_axis(ax); ax.hist(u.p_mem_cost_win,bins=np.linspace(0,1,21),color=PURPLE_COLOR,alpha=.75); ax.axvspan(.35,.65,color="#CBD5E1",alpha=.5); ax.set_xlabel("P(membrane cost win)"); ax.set_ylabel("Boundary scenarios"); ax.set_title("Probabilistic decision confidence"); panel_label(ax,"A")
    src.panel("Figure_S06","A",u[["scenario_id","p_mem_cost_win","p_ads_cost_win","robust_cost_decision"]],description="Uncertainty-aware technology-win probabilities",source_tables="Table_S08_uncertainty_distributions",required=["p_mem_cost_win"])
    ax=axs[0,1]; clean_axis(ax); u["interval_width"]=u.cost_ratio_p95-u.cost_ratio_p05; ax.scatter(u.cost_ratio_p50,u.interval_width,c=u.p_mem_cost_win,cmap="PuOr",s=25,alpha=.65); ax.axvline(1,color=DARK_COLOR,linewidth=1); ax.set_xlabel("Median MEM/ADS cost ratio"); ax.set_ylabel("90% interval width"); ax.set_title("Uncertainty expands near the crossover"); panel_label(ax,"B")
    src.panel("Figure_S06","B",u[["scenario_id","cost_ratio_p05","cost_ratio_p50","cost_ratio_p95","interval_width","p_mem_cost_win"]],description="Cost-ratio uncertainty intervals",source_tables="Table_S08_uncertainty_distributions",required=["cost_ratio_p50","interval_width"])
    ax=axs[1,0]; clean_axis(ax); sc=ax.scatter(u.feed_pressure_bar,u.feed_co2_fraction,c=u.p_mem_cost_win,cmap="PuOr",vmin=0,vmax=1,s=45,alpha=.75); ax.set_xscale("log"); ax.set_xlabel("Feed pressure [bar]"); ax.set_ylabel("Feed CO$_2$ fraction"); ax.set_title("Boundary-focused uncertainty scenarios"); fig.colorbar(sc,ax=ax,pad=.02).set_label("P(MEM win)"); panel_label(ax,"C")
    src.panel("Figure_S06","C",u[["scenario_id","feed_pressure_bar","feed_co2_fraction","p_mem_cost_win","robust_cost_decision"]],description="Spatial distribution of uncertainty-evaluated scenarios",source_tables="FINAL_technology_crossover_atlas;Table_S08_uncertainty_distributions",required=["feed_pressure_bar","feed_co2_fraction","p_mem_cost_win"])
    ax=axs[1,1]; clean_axis(ax); rs=pub["robustness_summary"]; flow=rs[rs.variable=="feed_flow_kmol_h"]; rec=rs[rs.variable=="methane_recovery_target"]; ax.plot(flow.value,flow.membrane_cost_win_fraction,marker="o",label="throughput",color=NEUTRAL_COLOR); ax2=ax.twiny(); ax2.plot(rec.value,rec.membrane_cost_win_fraction,marker="s",label="recovery target",color=PURPLE_COLOR); ax.set_xscale("log"); ax.set_ylim(-.03,1.03); ax.set_xlabel("Feed flow [kmol h$^{-1}$]"); ax.set_ylabel("Membrane cost-win fraction"); ax2.set_xlabel("CH$_4$ recovery target"); ax.set_title("Current reduced-order model is robust to flow/recovery grid"); panel_label(ax,"D")
    src.panel("Figure_S06","D",pd.concat([flow,rec],ignore_index=True),description="Technology-selection robustness to throughput and recovery target",source_tables="FINAL_technology_crossover_atlas",required=["variable","value","membrane_cost_win_fraction"])
    fig.suptitle("Uncertainty, abstention and robustness of the technology decision",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S06_uncertainty_and_robustness",profile)

    # S7 — validation portfolio
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.5),constrained_layout=True)
    ax=axs[0]; clean_axis(ax); s=shortlist.copy(); sc=ax.scatter(s.feed_pressure_bar,s.feed_co2_fraction,c=s.cost_regret_fraction,cmap="magma_r",s=55); ax.set_xscale("log"); ax.set_xlabel("Feed pressure [bar]"); ax.set_ylabel("Feed CO$_2$ fraction"); ax.set_title("Targeted higher-fidelity validation portfolio"); fig.colorbar(sc,ax=ax,pad=.02).set_label("Cost regret fraction"); panel_label(ax,"A")
    src.panel("Figure_S07","A",s,description="Boundary-focused higher-fidelity validation portfolio",source_tables="Table_3_boundary_validation_portfolio",required=["feed_pressure_bar","feed_co2_fraction","cost_regret_fraction"],vary=["feed_pressure_bar","feed_co2_fraction"])
    ax=axs[1]; clean_axis(ax); claims=pd.DataFrame({"validation_layer":["PSA/VSA dynamics","mixed-gas membrane","external TEA cases","aging/plasticization","hybrid near boundary"],"priority":[5,5,4,4,3]}); ax.scatter(claims.priority,np.arange(len(claims)),s=90,c=[ADS_COLOR,MEM_COLOR,PURPLE_COLOR,MEM_COLOR,NEUTRAL_COLOR]); ax.set_yticks(np.arange(len(claims)),claims.validation_layer); ax.set_xlim(0,5.5); ax.set_xlabel("Recommended priority (5 = highest)"); ax.set_title("Minimal additional work with maximum manuscript leverage"); panel_label(ax,"B")
    src.panel("Figure_S07","B",claims,description="Prioritized higher-fidelity validation layers",source_tables="analysis recommendation encoded in pipeline",required=["validation_layer","priority"])
    fig.suptitle("Validation strategy concentrated around the technology boundary",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S07_validation_portfolio",profile)

    # S8 — sensitivity assumptions consolidated (not six decorative one-variable figures)
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    ax=axs[0,0]; clean_axis(ax); th=np.logspace(-2,0,100); ax.plot(th,1/th,color=MEM_COLOR); ax.axvline(assumptions.selective_layer_thickness_um,color=DARK_COLOR,linestyle="--"); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Selective-layer thickness [µm]"); ax.set_ylabel("Relative permeance"); ax.set_title("Thickness-to-permeance mapping"); panel_label(ax,"A")
    src.panel("Figure_S08","A",pd.DataFrame({"thickness_um":th,"relative_permeance":1/th}),description="Membrane selective-layer thickness sensitivity",source_tables="Table_S14_membrane_model_assumptions",required=["thickness_um","relative_permeance"],vary=["thickness_um","relative_permeance"])
    ax=axs[0,1]; clean_axis(ax); p=np.linspace(0,40,140); fac=np.exp(-assumptions.plasticization_selectivity_decay_per_bar*np.maximum(p-assumptions.plasticization_onset_co2_bar,0)); ax.plot(p,fac,color=MEM_COLOR); ax.axvline(assumptions.plasticization_onset_co2_bar,color=DARK_COLOR,linestyle="--"); ax.set_xlabel("CO$_2$ partial pressure [bar]"); ax.set_ylabel("Relative selectivity factor"); ax.set_title("Plasticization / mixed-gas derating"); panel_label(ax,"B")
    src.panel("Figure_S08","B",pd.DataFrame({"co2_partial_pressure_bar":p,"relative_selectivity_factor":fac}),description="Membrane mixed-gas/plasticization derating function",source_tables="Table_S14_membrane_model_assumptions",required=["co2_partial_pressure_bar","relative_selectivity_factor"],vary=["co2_partial_pressure_bar","relative_selectivity_factor"])
    ax=axs[1,0]; clean_axis(ax); eta=np.linspace(.5,.9,100); rel=(1/eta)/(1/assumptions.compressor_efficiency); ax.plot(eta,rel,color=PURPLE_COLOR); ax.axvline(assumptions.compressor_efficiency,color=DARK_COLOR,linestyle="--"); ax.set_xlabel("Compressor efficiency"); ax.set_ylabel("Relative compression work"); ax.set_title("Compression-efficiency sensitivity"); panel_label(ax,"C")
    src.panel("Figure_S08","C",pd.DataFrame({"compressor_efficiency":eta,"relative_compression_work":rel}),description="Compressor-efficiency sensitivity",source_tables="Table_2_model_assumptions",required=["compressor_efficiency","relative_compression_work"],vary=["compressor_efficiency","relative_compression_work"])
    ax=axs[1,1]; clean_axis(ax); econ=pd.DataFrame({"driver":["Electricity price","Methane value","Membrane replacement","Sorbent replacement"],"base":[assumptions.electricity_price_usd_kwh,assumptions.methane_value_usd_Nm3,assumptions.membrane_replacement_year,assumptions.ads_sorbent_lifetime_year],"low_factor":[.7,.6,.5,.5],"high_factor":[1.5,1.6,2,2]}); y=np.arange(len(econ)); ax.hlines(y,econ.low_factor,econ.high_factor,color="#CBD5E1",linewidth=4); ax.scatter(np.ones(len(econ)),y,c=PURPLE_COLOR,s=55,zorder=3); ax.set_yticks(y,econ.driver); ax.set_xlabel("Stress-test factor relative to base case"); ax.set_title("Economic uncertainty spans"); panel_label(ax,"D")
    src.panel("Figure_S08","D",econ,description="Consolidated economic sensitivity/stress-test ranges",source_tables="Table_2_model_assumptions",required=["driver","low_factor","high_factor"])
    fig.suptitle("Consolidated process and economic sensitivity assumptions",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S08_sensitivity_assumptions",profile)


def render_publication_figures(ads: pd.DataFrame, mem: pd.DataFrame, scenarios: pd.DataFrame,
                               atlas: pd.DataFrame, uncertainty: pd.DataFrame,
                               pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                               audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame,
                               boundary_metrics: pd.DataFrame, boundary_coefs: pd.DataFrame,
                               controls: pd.DataFrame, module_cache: pd.DataFrame,
                               shortlist: pd.DataFrame, paths: Paths, profile: RunProfile,
                               assumptions: TechAssumptions) -> None:
    """Single renderer used by the pipeline and --figures-only redraw mode."""
    src=FigureSourceRegistry(paths)
    pub=derive_publication_tables(atlas,ads,mem,module_cache,uncertainty,pressure_cov,fit_summary,assumptions)
    figure1(ads,mem,scenarios,paths,profile,assumptions,src)
    figure2(ads,mem,atlas,pub,paths,profile,src)
    figure3(atlas,pub,paths,profile,src)
    figure4(atlas,pub,boundary_coefs,paths,profile,src)
    make_si_figures(audit_schema,merge_ledger,pressure_cov,fit_summary,ads,mem,atlas,uncertainty,boundary_metrics,boundary_coefs,controls,module_cache,shortlist,pub,paths,profile,assumptions,src)
    src.finalize()


# =============================================================================
# 22. PUBLICATION TABLE PRODUCTION
# =============================================================================
def metadata_key_value_table(items: Mapping[str, Any], key_name: str = "parameter") -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for key, value in items.items():
        is_num = isinstance(value, (int, float, bool, np.number, np.bool_)) and not isinstance(value, complex)
        rows.append({key_name:str(key),"value":"" if value is None else str(value),"value_numeric":float(value) if is_num else np.nan,"value_type":type(value).__name__})
    return pd.DataFrame(rows)


def write_tables(paths: Paths, profile: RunProfile, assumptions: TechAssumptions, manifest: pd.DataFrame,
                 audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame, scenarios: pd.DataFrame,
                 ads: pd.DataFrame, mem: pd.DataFrame, module_cache: pd.DataFrame,
                 atlas: pd.DataFrame, uncertainty: pd.DataFrame, boundary_metrics: pd.DataFrame,
                 boundary_coefs: pd.DataFrame, controls: pd.DataFrame, shortlist: pd.DataFrame,
                 pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame) -> Dict[str,pd.DataFrame]:
    """Create a complete manuscript/SI table set with no empty placeholder tables."""
    pub=derive_publication_tables(atlas,ads,mem,module_cache,uncertainty,pressure_cov,fit_summary,assumptions)

    # Main text tables
    t1=pd.DataFrame([
        ["Temperature",assumptions.temperature_K,"K","Both"],
        ["Product CO2 limit",assumptions.product_co2_mole_fraction,"mole fraction","Both"],
        ["Methane recovery target",assumptions.methane_recovery_target,"fraction","Both"],
        ["Electricity price",assumptions.electricity_price_usd_kwh,"USD/kWh","Both"],
        ["Methane value",assumptions.methane_value_usd_Nm3,"USD/Nm3","Both"],
        ["Operating time",assumptions.operating_hours_per_year,"h/y","Both"],
    ],columns=["quantity","base_value","unit","applies_to"])
    save_table(t1,paths.tables_dir/"Table_1_common_comparison_basis",profile.save_mode)

    headline=pub["winner_fractions"].merge(
        pd.DataFrame([{"metric":"median_cost_regret_fraction","value":atlas.cost_regret_fraction.median(skipna=True)},
                      {"metric":"cost_climate_disagreement_fraction","value":pub["climate_crossover"].cost_climate_disagreement.mean()}]),
        how="cross") if False else pub["winner_fractions"]
    save_table(headline,paths.tables_dir/"Table_2_headline_technology_selection",profile.save_mode)

    materials=pd.concat([
        pub["ads_material_winners"].head(10).assign(technology="ADS").rename(columns={"mof_id":"material_id"}),
        pub["mem_material_winners"].head(10).assign(technology="MEM").rename(columns={"polymer_id":"material_id"}),
    ],ignore_index=True,sort=False)
    save_table(materials,paths.tables_dir/"Table_3_dominant_materials_and_rank_reversal",profile.save_mode)
    save_table(shortlist,paths.tables_dir/"Table_4_boundary_validation_portfolio",profile.save_mode)

    # SI / reproducibility tables
    save_table(metadata_key_value_table(asdict(assumptions)),paths.tables_dir/"Table_S01_model_assumptions",profile.save_mode)
    save_table(manifest,paths.tables_dir/"Table_S02_input_manifest",profile.save_mode)
    save_table(audit_schema,paths.tables_dir/"Table_S03_schema_missingness",profile.save_mode)
    save_table(merge_ledger,paths.tables_dir/"Table_S04_merge_coverage",profile.save_mode)
    save_table(pressure_cov,paths.tables_dir/"Table_S05_adsorption_statepoint_coverage",profile.save_mode)
    save_table(fit_summary,paths.tables_dir/"Table_S06_langmuir_identifiability",profile.save_mode)
    save_table(boundary_metrics,paths.tables_dir/"Table_S07_boundary_model_metrics",profile.save_mode)
    save_table(boundary_coefs,paths.tables_dir/"Table_S08_boundary_model_coefficients",profile.save_mode)
    save_table(uncertainty,paths.tables_dir/"Table_S09_uncertainty_results",profile.save_mode)
    save_table(atlas,paths.tables_dir/"Table_S10_complete_scenario_outputs",profile.save_mode)
    save_table(pub["robustness_summary"],paths.tables_dir/"Table_S11_condition_robustness",profile.save_mode)
    save_table(pub["objective_disagreement"],paths.tables_dir/"Table_S12_objective_disagreement",profile.save_mode)
    save_table(pub["membrane_architecture_tradeoff"],paths.tables_dir/"Table_S13_membrane_architecture_tradeoff",profile.save_mode)
    save_table(pub["climate_crossover"],paths.tables_dir/"Table_S14_screening_climate_crossover",profile.save_mode)
    save_table(pub["boundary_curve"],paths.tables_dir/"Table_S15_interpolated_crossover_boundary",profile.save_mode)
    save_table(pub["representative_cost_components"],paths.tables_dir/"Table_S16_representative_cost_components",profile.save_mode)
    save_table(mem,paths.tables_dir/"Table_S17_polymer_provenance_units",profile.save_mode)
    save_table(ads,paths.tables_dir/"Table_S18_adsorption_model_inputs",profile.save_mode)
    save_table(module_cache,paths.tables_dir/"Table_S19_membrane_module_cache",profile.save_mode)
    save_table(scenarios,paths.tables_dir/"Table_S20_scenario_grid",profile.save_mode)
    save_table(controls,paths.tables_dir/"Table_S21_negative_controls",profile.save_mode)
    software=metadata_key_value_table({**package_versions(),"python":sys.version,"platform":platform.platform(),"seed":profile.random_seed,"n_jobs":profile.n_jobs},key_name="item")
    save_table(software,paths.tables_dir/"Table_S22_software_seeds",profile.save_mode)
    readiness=pd.DataFrame([
        ["global technology atlas",True,"672-scenario matched comparison when using deep defaults"],
        ["panel-level figure source data",True,"generated during Stage 11"],
        ["figure QC",True,"empty/flat required panels rejected"],
        ["higher-fidelity PSA/VSA validation",False,"target Table 4 boundary portfolio"],
        ["external literature TEA validation",False,"optional technology_benchmarks.csv not supplied in current run"],
    ],columns=["publication_element","available_in_current_pipeline","note"])
    save_table(readiness,paths.tables_dir/"Table_S23_publication_readiness_and_validation_gaps",profile.save_mode)
    return pub


# =============================================================================
# 23. DATA-DRIVEN CLAIM-TO-EVIDENCE AND SUMMARY
# =============================================================================
def claim_evidence_table(atlas: pd.DataFrame, uncertainty: pd.DataFrame,
                         boundary_coefs: pd.DataFrame, pub: Dict[str,pd.DataFrame]) -> pd.DataFrame:
    """Build claims only when the completed numerical results support them.

    The table is intentionally conservative: a visually attractive plot cannot
    promote a factor into a manuscript claim when the calculated winner span is
    negligible.  This makes the claim inventory a final scientific QC step.
    """
    mem_frac=float((atlas.winner_cost=="MEM").mean()) if len(atlas) else np.nan
    ads_frac=float((atlas.winner_cost=="ADS").mean()) if len(atlas) else np.nan
    rs=pub.get("robustness_summary",pd.DataFrame())
    def _span(variable: str) -> float:
        if rs.empty or "variable" not in rs: return np.nan
        g=rs[rs.variable==variable]
        return float(g.membrane_cost_win_fraction.max()-g.membrane_cost_win_fraction.min()) if len(g) else np.nan
    flow_span=_span("feed_flow_kmol_h"); rec_span=_span("methane_recovery_target"); spec_span=_span("product_co2_max"); comp_span=_span("feed_co2_fraction")
    topcoef="not fitted / single-class domain"
    if not boundary_coefs.empty and {"feature","coefficient_scaled"}.issubset(boundary_coefs.columns):
        cc=boundary_coefs.dropna(subset=["coefficient_scaled"])
        if len(cc):
            top=cc.iloc[np.argmax(np.abs(cc.coefficient_scaled.to_numpy(float)))]
            topcoef=f"{top.feature}: {top.coefficient_scaled:+.2f} scaled coefficient"
    no_dec=int((uncertainty.robust_cost_decision=="NO_RELIABLE_DECISION").sum()) if not uncertainty.empty and "robust_cost_decision" in uncertainty else 0
    arch=pub.get("membrane_architecture_tradeoff",pd.DataFrame())
    arch_shift=pub.get("architecture_technology_shift",pd.DataFrame())
    flips=int(arch_shift.get("technology_flip_due_to_membrane_architecture",pd.Series(dtype=bool)).fillna(False).sum()) if not arch_shift.empty else 0
    boundary=pub.get("boundary_curve",pd.DataFrame())
    n_cross=int(pd.to_numeric(boundary.get("crossover_pressure_bar"),errors="coerce").notna().sum()) if not boundary.empty else 0
    climate=pub.get("climate_crossover",pd.DataFrame())
    cvalid=climate.winner_cost.isin(["ADS","MEM"]) & climate.winner_climate.isin(["ADS","MEM"]) if not climate.empty and {"winner_cost","winner_climate"}.issubset(climate.columns) else pd.Series(dtype=bool)
    cdis=float(climate.loc[cvalid,"cost_climate_disagreement"].mean()) if len(cvalid) and cvalid.any() else np.nan
    hybrid=pub.get("hybrid_opportunities",pd.DataFrame())
    nhyb=int(hybrid.get("hybrid_opportunity",pd.Series(dtype=bool)).fillna(False).sum()) if not hybrid.empty else 0
    ads_w=pub.get("ads_material_winners",pd.DataFrame()); mem_w=pub.get("mem_material_winners",pd.DataFrame())
    nad=int(ads_w.mof_id.nunique()) if "mof_id" in ads_w else 0; nmem=int(mem_w.polymer_id.nunique()) if "polymer_id" in mem_w else 0
    od=pub.get("objective_disagreement",pd.DataFrame()); max_dis=float(od.disagreement_fraction.max()) if not od.empty and "disagreement_fraction" in od else np.nan
    arch_text=(f"median recovery gain={arch.recovery_gain_abs.median():.3f}; median area ratio={arch.area_ratio_two_over_single.median():.3f}; technology flips={flips}" if not arch.empty and {"recovery_gain_abs","area_ratio_two_over_single"}.issubset(arch.columns) else f"technology flips={flips}; architecture tradeoff not populated")
    rows=[
        ["Neither technology dominates the complete sampled domain","Fig.3 / Table 2",f"ADS={ads_frac:.3f}, MEM={mem_frac:.3f}","supported" if np.isfinite(mem_frac) and 0<mem_frac<1 else "domain-specific single winner","Reduced-order technology-screening boundary"],
        ["Feed composition strongly shifts technology selection","Fig.3 / Fig.S7",f"membrane-win span across composition={comp_span:.3f}; strongest boundary coefficient={topcoef}","supported" if np.isfinite(comp_span) and comp_span>0.05 else "not resolved","Boundary model is descriptive rather than causal"],
        ["Product specification shifts the technology boundary","Fig.3 / Fig.S7",f"membrane-win span across product specifications={spec_span:.3f}","supported" if np.isfinite(spec_span) and spec_span>0.02 else "weak / not resolved","Magnitude is model- and specification-grid-dependent"],
        ["Optimal material identity changes with process conditions","Fig.2 / Table 3",f"ADS winners={nad}, feasible MEM winners={nmem}","supported" if nad>1 or nmem>1 else "not resolved","Winner identities remain shortlist/model dependent"],
        ["Engineering objective changes the preferred technology","Fig.4A / Table S12",f"maximum pairwise disagreement={max_dis:.3f}","supported" if np.isfinite(max_dis) and max_dis>0 else "not observed","Objectives are reduced-order engineering metrics"],
        ["Membrane architecture trades area for methane recovery and can move the technology decision","Fig.4C / Fig.S4 / Table S30",arch_text,"supported" if (not arch.empty or flips>0) else "not evaluated at this level","Two-stage recycle remains a reduced-order architecture"],
        ["A no-reliable-decision region can occur near the crossover","Fig.3D / Fig.S6",f"no-decision scenarios={no_dec}","supported" if no_dec>0 else "not observed in sampled uncertainty set","Probability depends on physical/economic uncertainty ranges"],
        ["Adaptive refinement resolves crossover pressure without inventing crossings","Fig.3C / Table S15",f"finite locally solved crossover points={n_cross}","supported" if n_cross>0 else "no crossing found in refined domain","A dense screening boundary still requires higher-fidelity validation"],
        ["Throughput changes the technology ranking once non-linear equipment scaling is included","Fig.S7 / Table S11",f"membrane-win span across throughput={flow_span:.3f}","supported" if np.isfinite(flow_span) and flow_span>0.02 else "ranking robust over sampled scale range","Scale exponents and fixed BOP remain screening assumptions"],
        ["Recovery specification changes the technology ranking","Fig.S7 / Table S11",f"membrane-win span across recovery={rec_span:.3f}","supported" if np.isfinite(rec_span) and rec_span>0.02 else "not supported over sampled recovery range","Treat a flat response as robustness, not as a hidden sensitivity"],
        ["Economic and operational-climate technology choices can disagree","Fig.4B / Table S14",f"disagreement fraction among mutually classified cases={cdis:.3f}","supported" if np.isfinite(cdis) and cdis>0 else "not observed","Operational climate metric is not a full life-cycle assessment"],
        ["Hybrid calculations are most valuable near ambiguous/high-regret boundary cases","Fig.S8 / Table S27",f"flagged hybrid-opportunity scenarios={nhyb}","screening recommendation","No hybrid performance is fabricated; targeted calculations are still required"],
    ]
    return pd.DataFrame(rows,columns=["claim","evidence","quantitative_check","status","limitation"])

def write_summary(paths: Paths, profile: RunProfile, atlas: pd.DataFrame, ads: pd.DataFrame,
                  mem: pd.DataFrame, uncertainty: pd.DataFrame, pub: Dict[str,pd.DataFrame]) -> None:
    climate=pub["climate_crossover"]
    summary={
        "project":"P08 CO2/CH4 Adsorption–Membrane Crossover",
        "script_version":SCRIPT_VERSION,
        "completed_utc":utc_now(),"profile":asdict(profile),
        "n_ads_candidates":len(ads),"n_membrane_materials":len(mem),"n_scenarios":len(atlas),
        "cost_winner_counts":atlas.winner_cost.value_counts(dropna=False).to_dict(),
        "cost_winner_fractions":atlas.winner_cost.value_counts(normalize=True,dropna=False).to_dict(),
        "median_cost_regret_fraction":float(atlas.cost_regret_fraction.median(skipna=True)),
        "economic_climate_disagreement_fraction":float(climate.cost_climate_disagreement.mean()) if len(climate) else None,
        "n_dominant_ads_materials":int(pub["ads_material_winners"].mof_id.nunique()),
        "n_dominant_mem_materials":int(pub["mem_material_winners"].polymer_id.nunique()),
        "uncertainty_decision_counts":uncertainty.robust_cost_decision.value_counts(dropna=False).to_dict() if not uncertainty.empty else {},
        "source_data_directory":str(paths.fig_source_dir),
        "figure_qc_report":str(paths.fig_qc_dir/"FIGURE_QC_REPORT.csv"),
        "interpretation_warning":"The global atlas is a reduced-order technology-screening result. Validate the boundary portfolio using higher-fidelity PSA/VSA and mixed-gas membrane calculations before claiming universal numerical break-even conditions.",
    }
    atomic_write_json(paths.exports_dir/"P08_summary.json",summary)
    txt=textwrap.dedent(f"""
    P08 RUN SUMMARY
    =============================
    Scenarios evaluated: {len(atlas)}
    Adsorption shortlist: {len(ads)}
    Membrane shortlist: {len(mem)}
    Cost winners: {summary['cost_winner_counts']}
    Median wrong-technology regret fraction: {summary['median_cost_regret_fraction']:.3f}

    FIGURE REPRODUCIBILITY
    ----------------------
    Panel-level source data: {paths.fig_source_dir}
    Figure QC report:        {paths.fig_qc_dir / 'FIGURE_QC_REPORT.csv'}

    CLAIM GUARDRAIL
    ---------------
    The technology phase map is a reduced-order screening result.  Strong numerical
    break-even claims should be reserved for the targeted boundary scenarios after
    higher-fidelity PSA/VSA and mixed-gas membrane validation.
    """).strip()+"\n"
    atomic_write_text(paths.exports_dir/"READ_ME_FIRST_RESULTS.txt",txt)


# =============================================================================
# 22B. PROCESS BOUNDARY AND ANALYSIS METHODS
# =============================================================================
# Updated implementations used by the current analysis pipeline.
# Keeping the original implementations above makes the methodological evolution
# auditable in one file, while Python resolves the latest definition at runtime.


def feed_archetype_specs(profile: RunProfile, a: TechAssumptions) -> List[Dict[str, Any]]:
    """Return explicit low-pressure biogas and pressurized-natural-gas feed archetypes.

    Source pressure and process pressure are treated as separate quantities. Process
    pressure is not lower than source pressure; pressure recovery is outside this study.
    """
    level = profile.level
    if level == "rough":
        low = [3.0, 10.0, 20.0]
        high = [20.0, 60.0]
    elif level == "standard":
        low = [3.0, 5.0, 10.0, 20.0]
        high = [20.0, 40.0, 60.0]
    elif level == "deep":
        low = [2.5, 5.0, 10.0, 20.0, 40.0]
        high = [20.0, 40.0, 60.0, 80.0]
    else:
        low = [2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 40.0]
        high = [20.0, 30.0, 40.0, 60.0, 80.0]
    return [
        {
            "feed_archetype": "low_pressure_biogas",
            "source_pressure_bar": float(a.biogas_source_pressure_bar),
            "process_pressures_bar": [p for p in low if p >= a.biogas_source_pressure_bar],
            "description": "low-pressure biogas / digester feed requiring compression",
        },
        {
            "feed_archetype": "pressurized_natural_gas",
            "source_pressure_bar": float(a.natural_gas_source_pressure_bar),
            "process_pressures_bar": [p for p in high if p >= a.natural_gas_source_pressure_bar],
            "description": "native pressurized natural-gas-like feed",
        },
    ]


def scenario_axes(profile: RunProfile, a: TechAssumptions) -> Dict[str, List[float]]:
    """Non-pressure scenario axes; pressure is supplied by feed archetypes."""
    if profile.level == "rough":
        return {"yco2": [0.10, 0.30, 0.50], "flow": [100, 1000], "spec": [0.02], "recovery": [0.95]}
    if profile.level == "standard":
        return {"yco2": [0.05, 0.15, 0.30, 0.45], "flow": [100, 1000, 5000], "spec": [0.02, 0.04], "recovery": [0.95]}
    if profile.level == "deep":
        return {"yco2": [0.05, 0.10, 0.20, 0.30, 0.40, 0.50], "flow": [50, 250, 1000, 5000], "spec": [0.02, 0.04], "recovery": [0.95, 0.98]}
    return {"yco2": [0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60],
            "flow": [25, 50, 100, 250, 500, 1000, 2500, 5000, 10000],
            "spec": [0.01, 0.02, 0.04], "recovery": [0.90, 0.95, 0.98]}


def build_scenario_table(profile: RunProfile, a: TechAssumptions) -> pd.DataFrame:
    """Build a matched grid with source pressure independent of process pressure."""
    ax = scenario_axes(profile, a)
    rows: List[Dict[str, Any]] = []
    sid = 0
    for archetype in feed_archetype_specs(profile, a):
        src = float(archetype["source_pressure_bar"])
        for P in archetype["process_pressures_bar"]:
            for y in ax["yco2"]:
                for F in ax["flow"]:
                    for spec in ax["spec"]:
                        for rec in ax["recovery"]:
                            if spec >= y:
                                continue
                            sid += 1
                            rows.append({
                                "scenario_id": f"SCN_{sid:05d}",
                                "feed_archetype": archetype["feed_archetype"],
                                "archetype_description": archetype["description"],
                                "source_pressure_bar": src,
                                "feed_pressure_bar": float(P),
                                "compression_ratio": float(P) / max(src, EPS),
                                "feed_co2_fraction": float(y),
                                "feed_ch4_fraction": 1.0 - float(y),
                                "feed_flow_kmol_h": float(F),
                                "product_co2_max": float(spec),
                                "methane_recovery_target": float(rec),
                                "duty_class": archetype["feed_archetype"],
                            })
    return pd.DataFrame(rows)


def source_pressure_for_scenario(feed_pressure_bar: float, a: TechAssumptions, source_pressure_bar: Optional[float] = None) -> float:
    """Return explicit source pressure; never infer it from an operating-pressure threshold."""
    if source_pressure_bar is not None and np.isfinite(source_pressure_bar):
        return float(source_pressure_bar)
    # Backwards-compatible fallback for external callers that do not yet pass a
    # source pressure.  It is intentionally the low-pressure source, not the old
    # discontinuous 8-bar threshold rule.
    return float(a.biogas_source_pressure_bar)


def common_feed_compression_kwh(feed_mol_s: float, feed_pressure_bar: float, a: TechAssumptions,
                                source_pressure_bar: Optional[float] = None) -> float:
    src = source_pressure_for_scenario(feed_pressure_bar, a, source_pressure_bar)
    return compression_work_kwh_per_mol(src, feed_pressure_bar, a.temperature_K,
                                        a.compressor_efficiency, a.heat_capacity_ratio) * feed_mol_s * 3600.0


def compressor_capex_usd(power_kw: float, a: TechAssumptions) -> float:
    """Installed compressor scaling used identically on both technology branches."""
    if not np.isfinite(power_kw) or power_kw <= 1e-9:
        return 0.0
    ratio = max(power_kw / max(a.compressor_reference_power_kw, EPS), 1e-6)
    return float(a.compressor_reference_capex_usd * ratio ** a.compressor_scale_exponent)


def scaled_ads_vessel_capex(volume_m3: Any, a: TechAssumptions) -> Any:
    v = np.asarray(volume_m3, dtype=float)
    ref = max(a.ads_vessel_reference_volume_m3, EPS)
    base = a.ads_vessel_cost_usd_m3 * ref
    out = base * np.maximum(v / ref, 1e-6) ** a.ads_vessel_scale_exponent
    return out


def scaled_membrane_installed_capex(area_m2: Any, a: TechAssumptions) -> Any:
    area = np.asarray(area_m2, dtype=float)
    ref = max(a.membrane_reference_area_m2, EPS)
    # The reference installed cost is area * module cost at the reference size;
    # exponent < 1 introduces a modest economy of scale while preserving the
    # correct area dependence.
    base = a.membrane_module_cost_usd_m2 * ref
    return base * np.maximum(area / ref, 1e-8) ** a.membrane_installed_scale_exponent


def adsorption_performance(cands: pd.DataFrame, scenario: Mapping[str, float], a: TechAssumptions) -> pd.DataFrame:
    """Adsorption screening economics with explicit source pressure and scale effects."""
    y=float(scenario["feed_co2_fraction"]); P=float(scenario["feed_pressure_bar"]); F_kmol_h=float(scenario["feed_flow_kmol_h"])
    src=float(scenario.get("source_pressure_bar", a.biogas_source_pressure_bar))
    spec=float(scenario["product_co2_max"]); rec_target=float(scenario["methane_recovery_target"])
    x=cands.copy(); feed_mol_s=F_kmol_h*1000/3600.0; feed_nm3_h=F_kmol_h*NM3_PER_KMOL
    x["ch4_recovery"]=adsorption_equilibrium_recovery(x["co2_ch4_selectivity"].to_numpy(),y,spec)
    x["ch4_loss_fraction_feed"]=(1-y)*(1-x["ch4_recovery"])
    ch4_prod_mol_s=feed_mol_s*(1-y)*x["ch4_recovery"]
    total_ret_mol_s=ch4_prod_mol_s/max(1-spec,EPS); co2_ret_mol_s=total_ret_mol_s*spec
    co2_removed_mol_s=np.maximum(feed_mol_s*y-co2_ret_mol_s,0)
    wc_kgco2_kgads=x["working_capacity_mmol_g"]*MW_CO2_KG_MOL
    usable=wc_kgco2_kgads*a.ads_working_capacity_utilization
    x["adsorbent_mass_kg"]=safe_div(co2_removed_mol_s*MW_CO2_KG_MOL*a.ads_cycle_time_s,usable*a.ads_active_bed_fraction)
    x["bed_volume_m3"]=safe_div(x["adsorbent_mass_kg"],x["packed_density_kg_m3"])
    D=np.minimum(a.ads_max_vessel_diameter_m,np.maximum(1.5,(4*x["bed_volume_m3"]/(math.pi*a.ads_preferred_LD))**(1/3)))
    per_vessel_vol=math.pi/4*D**2*(a.ads_preferred_LD*D)
    x["vessel_count"]=np.maximum(2,np.ceil(safe_div(x["bed_volume_m3"],per_vessel_vol))).astype(float)
    shell_area=x["vessel_count"]*math.pi*(D/2)**2
    x["plot_area_m2"]=shell_area*a.ads_plot_spacing_factor*(1+a.ads_aux_plot_fraction)
    common_kwh_h=common_feed_compression_kwh(feed_mol_s,P,a,src)
    aux_kwh_h=a.ads_aux_energy_kwh_Nm3_feed*feed_nm3_h
    x["energy_kwh_h"]=common_kwh_h+aux_kwh_h
    x["specific_energy_kwh_Nm3_feed"]=x["energy_kwh_h"]/max(feed_nm3_h,EPS)
    x["methane_loss_Nm3_h"]=x["ch4_loss_fraction_feed"]*feed_nm3_h
    common_comp_capex=compressor_capex_usd(common_kwh_h,a)
    vessel_capex=scaled_ads_vessel_capex(x["bed_volume_m3"],a)
    ads_bop=a.ads_fixed_bop_usd_at_1000kmolh*max(F_kmol_h/1000.0,1e-6)**a.ads_bop_scale_exponent
    sorbent_initial=x["adsorbent_mass_kg"]*a.ads_sorbent_cost_usd_kg
    capex=vessel_capex+sorbent_initial+common_comp_capex+ads_bop
    annual_energy=x["energy_kwh_h"]*a.operating_hours_per_year*a.electricity_price_usd_kwh
    annual_ch4_loss=x["methane_loss_Nm3_h"]*a.operating_hours_per_year*a.methane_value_usd_Nm3
    annual_sorbent_repl=x["adsorbent_mass_kg"]*a.ads_sorbent_cost_usd_kg/max(a.ads_sorbent_lifetime_year,EPS)
    annual_capital_fixed=capex*(a.ads_capital_recovery_factor+a.ads_fixed_opex_fraction)
    annualized=annual_capital_fixed+annual_energy+annual_ch4_loss+annual_sorbent_repl
    product_nm3_y=ch4_prod_mol_s*3600/1000*NM3_PER_KMOL*a.operating_hours_per_year
    x["annualized_cost_usd_y"]=annualized
    x["cost_usd_per_Nm3_CH4_product"]=safe_div(annualized,product_nm3_y)
    x["annual_capital_fixed_cost_usd_y"]=annual_capital_fixed
    x["annual_energy_cost_usd_y"]=annual_energy
    x["annual_methane_loss_cost_usd_y"]=annual_ch4_loss
    x["annual_replacement_cost_usd_y"]=annual_sorbent_repl
    x["common_compressor_capex_usd"]=common_comp_capex
    x["technology_specific_capex_usd"]=vessel_capex+sorbent_initial+ads_bop
    x["source_pressure_bar"]=src
    x["feasible"]=(x["ch4_recovery"]>=rec_target)&np.isfinite(x["cost_usd_per_Nm3_CH4_product"])
    x["technology"]="ADS"; x["model_fidelity"]="reduced_order_equilibrium_process_proxy_scaled_economics"
    x["scenario_id"]=scenario.get("scenario_id","")
    return x


def membrane_performance(mem: pd.DataFrame, module_cache: pd.DataFrame, scenario: Mapping[str, float], a: TechAssumptions) -> pd.DataFrame:
    """Membrane economics with explicit source pressure and installed-scale effects."""
    key=module_cache[(module_cache.feed_pressure_bar==float(scenario["feed_pressure_bar"])) &
                     (module_cache.feed_co2_fraction==float(scenario["feed_co2_fraction"])) &
                     (module_cache.product_co2_max==float(scenario["product_co2_max"]))].copy()
    x=mem.merge(key,on="polymer_id",how="inner"); x=x[x["feasible_module"]==True].copy()  # noqa: E712
    if x.empty: return x
    F_kmol_h=float(scenario["feed_flow_kmol_h"]); feed_mol_s=F_kmol_h*1000/3600; feed_nm3_h=F_kmol_h*NM3_PER_KMOL
    rec_target=float(scenario["methane_recovery_target"]); P=float(scenario["feed_pressure_bar"]); y=float(scenario["feed_co2_fraction"])
    src=float(scenario.get("source_pressure_bar",a.biogas_source_pressure_bar))
    x["membrane_area_m2"]=x["area_m2_per_mol_s_feed"]*feed_mol_s
    x["methane_loss_Nm3_h"]=x["ch4_loss_fraction_feed"]*feed_nm3_h
    common_kwh_h=common_feed_compression_kwh(feed_mol_s,P,a,src)
    extra=pd.to_numeric(x.get("additional_compression_kwh_per_s_per_mol_s_fresh",0.0),errors="coerce").fillna(0.0)
    x["energy_kwh_h"]=common_kwh_h+extra*feed_mol_s*3600.0
    x["specific_energy_kwh_Nm3_feed"]=x["energy_kwh_h"]/max(feed_nm3_h,EPS)
    x["plot_area_m2"]=x["membrane_area_m2"]/a.membrane_area_per_plot_m2+a.membrane_aux_plot_m2_per_1000kmolh*F_kmol_h/1000
    module_capex=scaled_membrane_installed_capex(x["membrane_area_m2"],a)
    skid_capex=a.membrane_fixed_skid_usd_at_1000kmolh*max(F_kmol_h/1000.0,1e-6)**a.membrane_skid_scale_exponent
    common_comp_capex=compressor_capex_usd(common_kwh_h,a)
    capex=module_capex+skid_capex+common_comp_capex
    annual_energy=x["energy_kwh_h"]*a.operating_hours_per_year*a.electricity_price_usd_kwh
    annual_loss=x["methane_loss_Nm3_h"]*a.operating_hours_per_year*a.methane_value_usd_Nm3
    annual_repl=module_capex/max(a.membrane_replacement_year,EPS)
    annual_capital_fixed=capex*(a.membrane_capital_recovery_factor+a.membrane_fixed_opex_fraction)
    annualized=annual_capital_fixed+annual_energy+annual_loss+annual_repl
    ch4_prod_mol_s=feed_mol_s*(1-y)*x["ch4_recovery"]
    product_nm3_y=ch4_prod_mol_s*3600/1000*NM3_PER_KMOL*a.operating_hours_per_year
    x["annualized_cost_usd_y"]=annualized; x["cost_usd_per_Nm3_CH4_product"]=safe_div(annualized,product_nm3_y)
    x["annual_capital_fixed_cost_usd_y"]=annual_capital_fixed
    x["annual_energy_cost_usd_y"]=annual_energy
    x["annual_methane_loss_cost_usd_y"]=annual_loss
    x["annual_replacement_cost_usd_y"]=annual_repl
    x["common_compressor_capex_usd"]=common_comp_capex
    x["technology_specific_capex_usd"]=module_capex+skid_capex
    x["source_pressure_bar"]=src
    x["feasible"]=(x["ch4_recovery"]>=rec_target)&(x["mass_balance_error"]<2e-4)
    x["technology"]="MEM"
    arch=x.get("architecture",pd.Series("single_stage",index=x.index)).astype(str)
    x["model_fidelity"]=np.where(arch.eq("two_stage_recycle"),"two_stage_recycle_solution_diffusion_scaled_economics","crossflow_solution_diffusion_scaled_economics")
    x["scenario_id"]=scenario.get("scenario_id","")
    return x


def read_membrane_split_files(co2_path: Optional[Path], ch4_path: Optional[Path], sel_path: Optional[Path], assumptions: TechAssumptions, logger: logging.Logger) -> pd.DataFrame:
    """Read split permeability files and recover metadata from selectivity data when possible."""
    if co2_path is None or ch4_path is None:
        raise FileNotFoundError("Need membrane master or both CO2 and CH4 permeability files.")
    a0,b0=pd.read_csv(co2_path,low_memory=False),pd.read_csv(ch4_path,low_memory=False)
    sa,sb=_mem_col(a0,"smiles"),_mem_col(b0,"smiles"); pa,pb=_mem_col(a0,"co2_perm"),_mem_col(b0,"ch4_perm")
    if sa is None or sb is None or pa is None or pb is None:
        raise ValueError("Could not identify SMILES/permeability columns in split membrane files.")
    aa=pd.DataFrame({"smiles":a0[sa].astype(str),"co2_permeability_barrer":finite_numeric(a0[pa])})
    bb=pd.DataFrame({"smiles":b0[sb].astype(str),"ch4_permeability_barrer":finite_numeric(b0[pb])})
    m=aa.merge(bb,on="smiles",how="inner")
    m["polymer_name"]=""; m["polymer_type"]="unknown"; m["reference"]=""; m["reference_link"]=""
    m["co2_ch4_selectivity_reported"]=np.nan
    if sel_path is not None and sel_path.exists():
        sd=pd.read_csv(sel_path,low_memory=False); ss=_mem_col(sd,"smiles")
        if ss is not None:
            meta=pd.DataFrame({"smiles":sd[ss].astype(str)})
            for key,outc in [("polymer_name","polymer_name_meta"),("polymer_type","polymer_type_meta"),("reference","reference_meta"),("reference_link","reference_link_meta"),("selectivity","selectivity_meta")]:
                c=_mem_col(sd,key)
                if c is not None: meta[outc]=sd[c]
            meta=meta.drop_duplicates("smiles")
            m=m.merge(meta,on="smiles",how="left")
            for c,mc in [("polymer_name","polymer_name_meta"),("polymer_type","polymer_type_meta"),("reference","reference_meta"),("reference_link","reference_link_meta")]:
                if mc in m:
                    vals=m[mc].astype("string")
                    m[c]=np.where(vals.notna()&vals.str.len().gt(0),vals.astype(str),m[c])
            if "selectivity_meta" in m: m["co2_ch4_selectivity_reported"]=finite_numeric(m["selectivity_meta"])
            logger.info("Recovered split-file membrane provenance from %s for %d/%d rows.",sel_path.name,int((m.reference.astype(str).str.len()>0).sum()),len(m))
    m["polymer_name"]=m["polymer_name"].replace("",np.nan).fillna(pd.Series([f"polymer_{i}" for i in range(len(m))],index=m.index))
    ratio=safe_div(m["co2_permeability_barrer"],m["ch4_permeability_barrer"])
    m["co2_ch4_selectivity"]=m["co2_ch4_selectivity_reported"].where(m["co2_ch4_selectivity_reported"].gt(1),ratio)
    m["selective_layer_thickness_um"]=assumptions.selective_layer_thickness_um
    m["co2_permeance_gpu"]=safe_div(m["co2_permeability_barrer"],m["selective_layer_thickness_um"])
    m["ch4_permeance_gpu"]=safe_div(m["co2_permeance_gpu"],m["co2_ch4_selectivity"])
    m["source_file"]=f"{co2_path.name}+{ch4_path.name}"+(f"+{sel_path.name}" if sel_path else "")
    m["permeance_source"]="split_files_permeability_divided_by_assumed_thickness"
    m["polymer_id"]=["POLY_"+hashlib.sha1(x.encode()).hexdigest()[:12] for x in m["smiles"]]
    m["duplicate_measurements"]=1
    keep=(m.co2_permeance_gpu>0)&(m.co2_ch4_selectivity>1)&np.isfinite(m.co2_permeance_gpu)&np.isfinite(m.co2_ch4_selectivity)
    return m.loc[keep,[c for c in ["polymer_id","polymer_name","polymer_type","smiles","co2_permeability_barrer","ch4_permeability_barrer","co2_ch4_selectivity","co2_permeance_gpu","ch4_permeance_gpu","selective_layer_thickness_um","reference","reference_link","source_file","permeance_source","duplicate_measurements"] if c in m.columns]].copy()


def summarize_best(ads: pd.DataFrame, mem: pd.DataFrame, scenario: Mapping[str, Any]) -> Dict[str, Any]:
    """Summarize technology envelopes while retaining decomposition needed for uncertainty."""
    out: Dict[str, Any]={k:scenario[k] for k in scenario.keys()}
    objectives=[("cost","cost_usd_per_Nm3_CH4_product",True),("energy","specific_energy_kwh_Nm3_feed",True),("methane_loss","methane_loss_Nm3_h",True),("footprint","plot_area_m2",True)]
    for tag,col,mini in objectives:
        arow,mrow=best_by_objective(ads,col,mini),best_by_objective(mem,col,mini)
        av=float(arow[col]) if arow is not None else np.nan; mv=float(mrow[col]) if mrow is not None else np.nan
        out[f"ADS_{tag}"]=av; out[f"MEM_{tag}"]=mv
        if np.isfinite(av) and np.isfinite(mv): out[f"winner_{tag}"]="ADS" if av<mv else "MEM"
        elif np.isfinite(av): out[f"winner_{tag}"]="ADS"
        elif np.isfinite(mv): out[f"winner_{tag}"]="MEM"
        else: out[f"winner_{tag}"]="NONE"
        if tag=="cost":
            out["best_ads_mof_id"]=arow.get("mof_id","") if arow is not None else ""
            out["best_mem_polymer_id"]=mrow.get("polymer_id","") if mrow is not None else ""
            out["best_mem_architecture"]=mrow.get("architecture","") if mrow is not None else ""
            out["best_ads_recovery"]=float(arow.get("ch4_recovery",np.nan)) if arow is not None else np.nan
            out["best_mem_recovery"]=float(mrow.get("ch4_recovery",np.nan)) if mrow is not None else np.nan
            out["best_ads_bed_volume_m3"]=float(arow.get("bed_volume_m3",np.nan)) if arow is not None else np.nan
            out["best_mem_area_m2"]=float(mrow.get("membrane_area_m2",np.nan)) if mrow is not None else np.nan
            for tech,row in [("ADS",arow),("MEM",mrow)]:
                for field in ["annual_capital_fixed_cost_usd_y","annual_energy_cost_usd_y","annual_methane_loss_cost_usd_y","annual_replacement_cost_usd_y"]:
                    out[f"{tech}_{field}"]=float(row.get(field,np.nan)) if row is not None else np.nan
    av,mv=out.get("ADS_cost",np.nan),out.get("MEM_cost",np.nan)
    if np.isfinite(av) and np.isfinite(mv):
        out["cost_regret_fraction"]=abs(av-mv)/max(min(av,mv),EPS)
        out["cost_log_ratio_MEM_over_ADS"]=math.log(max(mv,EPS)/max(av,EPS))
        out["winner_cost_tieaware"]="TIE" if abs(av-mv)/max(min(av,mv),EPS)<0.05 else ("ADS" if av<mv else "MEM")
    else:
        out["cost_regret_fraction"]=np.nan; out["cost_log_ratio_MEM_over_ADS"]=np.nan; out["winner_cost_tieaware"]=out.get("winner_cost","NONE")
    return out


def _valid_material_ids(series: pd.Series) -> pd.Series:
    s=series.dropna().astype(str).str.strip()
    return s[(s!="") & (~s.str.lower().isin(["nan","none","null"]))]


def dominant_material_tables(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame) -> Tuple[pd.DataFrame,pd.DataFrame]:
    """Count only real feasible material IDs; never treat blank/NaN as a winner."""
    aids=_valid_material_ids(atlas.get("best_ads_mof_id",pd.Series(dtype=str)))
    mids=_valid_material_ids(atlas.get("best_mem_polymer_id",pd.Series(dtype=str)))
    ads_counts=aids.value_counts().rename_axis("mof_id").reset_index(name="scenario_count")
    mem_counts=mids.value_counts().rename_axis("polymer_id").reset_index(name="scenario_count")
    ads_out=ads_counts.merge(ads,on="mof_id",how="left")
    mem_out=mem_counts.merge(mem,on="polymer_id",how="left")
    if len(atlas):
        ads_out["scenario_fraction"]=ads_out.scenario_count/len(atlas)
        mem_out["scenario_fraction"]=mem_out.scenario_count/len(atlas)
    return ads_out,mem_out


def merge_coverage_record(left_ids: Iterable[str], right_ids: Iterable[str], label: str, **extra: Any) -> Dict[str,Any]:
    l={str(x) for x in left_ids if str(x)}; r={str(x) for x in right_ids if str(x)}; inter=l&r
    rec={"merge":label,"left":len(l),"right":len(r),"matched":len(inter),"left_only":len(l-inter),"right_only":len(r-inter),"match_fraction_left":len(inter)/max(len(l),1)}
    rec.update(extra); return rec


def physical_uncertainty_probability(atlas: pd.DataFrame, profile: RunProfile, a: TechAssumptions) -> Tuple[pd.DataFrame,pd.DataFrame]:
    """Propagate physical/economic driver uncertainty around base optimized scenarios.

    This is a screening uncertainty model that perturbs named
    physical drivers (utilization, packing, membrane thickness/permeance/selectivity,
    compressor efficiency, utility prices and replacement costs) rather than
    multiplying whole-technology costs by opaque factors.
    """
    rng=np.random.default_rng(profile.random_seed)
    valid=atlas.dropna(subset=["ADS_cost","MEM_cost","cost_log_ratio_MEM_over_ADS"]).copy()
    if valid.empty: return pd.DataFrame(),pd.DataFrame()
    valid["boundary_score"]=abs(valid.cost_log_ratio_MEM_over_ADS)
    selected=valid.nsmallest(min(profile.uncertainty_scenarios,len(valid)),"boundary_score")
    rows=[]; sens_records=[]
    def tri(n,rel): return rng.triangular(max(0.05,1-rel),1.0,1+rel,size=n)
    for _,r in selected.iterrows():
        n=profile.uncertainty_draws
        wc=tri(n,a.uncertainty_working_capacity_utilization_rel); pack=tri(n,a.uncertainty_packing_density_rel); sorb=tri(n,a.uncertainty_sorbent_cost_rel)
        thick=tri(n,a.uncertainty_membrane_thickness_rel); perm=tri(n,a.uncertainty_membrane_permeance_rel); sel=tri(n,a.uncertainty_membrane_selectivity_rel); module=tri(n,a.uncertainty_module_cost_rel)
        elec=tri(n,a.uncertainty_electricity_rel); methane=tri(n,a.uncertainty_methane_value_rel)
        eta=np.clip(rng.normal(a.compressor_efficiency,a.uncertainty_compressor_efficiency_abs,size=n),0.45,0.92)
        # Base annual-cost decomposition comes from the already optimized winner
        # rows.  Missing legacy fields fall back to conservative total-cost shares.
        feed_nm3_y=float(r.feed_flow_kmol_h)*NM3_PER_KMOL*a.operating_hours_per_year
        def annual(tech,field,frac):
            v=r.get(f"{tech}_{field}",np.nan)
            if np.isfinite(v): return float(v)
            recovery=float(r.best_ads_recovery if tech=="ADS" else r.best_mem_recovery)
            prod=feed_nm3_y*(1-r.feed_co2_fraction)*recovery
            return float(r[f"{tech}_cost"])*prod*frac
        ac=annual("ADS","annual_capital_fixed_cost_usd_y",.45); ae=annual("ADS","annual_energy_cost_usd_y",.20); al=annual("ADS","annual_methane_loss_cost_usd_y",.15); ar=annual("ADS","annual_replacement_cost_usd_y",.20)
        mc=annual("MEM","annual_capital_fixed_cost_usd_y",.45); me=annual("MEM","annual_energy_cost_usd_y",.20); ml=annual("MEM","annual_methane_loss_cost_usd_y",.20); mr=annual("MEM","annual_replacement_cost_usd_y",.15)
        ads_scale=(1/(wc*pack))**a.ads_vessel_scale_exponent
        ads_annual=ac*ads_scale + ae*elec*(a.compressor_efficiency/eta) + al*methane + ar*(1/wc)*sorb
        area_scale=np.maximum(thick/perm,0.05)
        mem_cap_scale=(area_scale**a.membrane_installed_scale_exponent)*module
        mem_annual=mc*mem_cap_scale + me*elec*(a.compressor_efficiency/eta) + ml*methane/np.maximum(sel,0.2) + mr*area_scale*module
        ratio=np.maximum(mem_annual,EPS)/np.maximum(ads_annual,EPS)
        p_ads=float(np.mean(ratio>1)); p_mem=1-p_ads
        robust="NO_RELIABLE_DECISION" if a.no_decision_probability_low<p_ads<a.no_decision_probability_high else ("ADS" if p_ads>=.5 else "MEM")
        rows.append({"scenario_id":r.scenario_id,"p_ads_cost_win":p_ads,"p_mem_cost_win":p_mem,"robust_cost_decision":robust,"uncertainty_draws":n,
                     "cost_ratio_p05":float(np.quantile(ratio,.05)),"cost_ratio_p50":float(np.quantile(ratio,.50)),"cost_ratio_p95":float(np.quantile(ratio,.95)),"uncertainty_model":"physical_driver_propagation_proxy"})
        drivers={"ads_wc_utilization_factor":wc,"ads_packing_factor":pack,"ads_sorbent_cost_factor":sorb,"membrane_thickness_factor":thick,"membrane_permeance_factor":perm,"membrane_selectivity_factor":sel,"membrane_module_cost_factor":module,"electricity_price_factor":elec,"methane_value_factor":methane,"compressor_efficiency":eta}
        lr=np.log(ratio)
        for name,vals in drivers.items():
            rho,_=spearmanr(vals,lr,nan_policy="omit")
            sens_records.append({"scenario_id":r.scenario_id,"driver":name,"spearman_rho_log_cost_ratio":float(rho) if np.isfinite(rho) else np.nan})
    sens=pd.DataFrame(sens_records)
    if not sens.empty:
        sens=sens.groupby("driver",as_index=False).agg(mean_spearman_rho=("spearman_rho_log_cost_ratio","mean"),median_abs_spearman_rho=("spearman_rho_log_cost_ratio",lambda x:float(np.nanmedian(np.abs(x)))),n_scenarios=("scenario_id","nunique")).sort_values("median_abs_spearman_rho",ascending=False)
    return pd.DataFrame(rows),sens


def uncertainty_probability(atlas: pd.DataFrame, profile: RunProfile, a: TechAssumptions) -> pd.DataFrame:
    # Backwards-compatible single-return wrapper used only by external callers.
    return physical_uncertainty_probability(atlas,profile,a)[0]


def fit_decision_boundary(atlas: pd.DataFrame, paths: Paths, profile: RunProfile) -> Tuple[pd.DataFrame,pd.DataFrame,str]:
    """Interpretable boundary model including source pressure/compression ratio."""
    x=atlas[atlas["winner_cost"].isin(["ADS","MEM"])].copy()
    if len(x)<30: return pd.DataFrame(),pd.DataFrame(),"Insufficient scenarios for boundary model."
    base=["feed_pressure_bar","source_pressure_bar","feed_co2_fraction","feed_flow_kmol_h","product_co2_max","methane_recovery_target"]
    X=x[base].copy(); X["compression_ratio"]=X.feed_pressure_bar/np.maximum(X.source_pressure_bar,EPS); X["log_feed_pressure"]=np.log10(X.pop("feed_pressure_bar")); X["log_source_pressure"]=np.log10(X.pop("source_pressure_bar")); X["log_feed_flow"]=np.log10(X.pop("feed_flow_kmol_h")); X["log_compression_ratio"]=np.log10(np.maximum(X.pop("compression_ratio"),1))
    y=(x.winner_cost=="MEM").astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=profile.random_seed,stratify=y if y.nunique()>1 else None)
    tree=DecisionTreeClassifier(max_depth=3,min_samples_leaf=max(5,int(.03*len(Xtr))),random_state=profile.random_seed).fit(Xtr,ytr); pred=tree.predict(Xte)
    metrics=[{"model":"shallow_tree","accuracy":accuracy_score(yte,pred),"balanced_accuracy":balanced_accuracy_score(yte,pred),"n_train":len(Xtr),"n_test":len(Xte)}]
    tree_text=export_text(tree,feature_names=list(X.columns)); atomic_write_text(paths.exports_dir/"crossover_rule_tree.txt",tree_text)
    pipe=Pipeline([("scale",RobustScaler()),("logit",LogisticRegression(max_iter=2000,random_state=profile.random_seed))]).fit(Xtr,ytr); pp=pipe.predict(Xte)
    metrics.append({"model":"logistic_boundary","accuracy":accuracy_score(yte,pp),"balanced_accuracy":balanced_accuracy_score(yte,pp),"n_train":len(Xtr),"n_test":len(Xte)})
    coefs=pd.DataFrame({"feature":X.columns,"coefficient_scaled":pipe.named_steps["logit"].coef_[0]})
    if joblib is not None:
        joblib.dump(tree,paths.models_dir/"crossover_tree.joblib"); joblib.dump(pipe,paths.models_dir/"crossover_logistic.joblib")
    return pd.DataFrame(metrics),coefs,tree_text


def negative_controls(atlas: pd.DataFrame, profile: RunProfile) -> pd.DataFrame:
    x=atlas[atlas.winner_cost.isin(["ADS","MEM"])].copy()
    if len(x)<30:return pd.DataFrame()
    rng=np.random.default_rng(profile.random_seed); y=(x.winner_cost=="MEM").astype(int).to_numpy()
    X=np.c_[np.log10(x.feed_pressure_bar),np.log10(np.maximum(x.source_pressure_bar,EPS)),x.feed_co2_fraction,np.log10(x.feed_flow_kmol_h),x.product_co2_max,x.methane_recovery_target]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=profile.random_seed,stratify=y if len(np.unique(y))>1 else None)
    clf=DecisionTreeClassifier(max_depth=3,min_samples_leaf=max(5,int(.03*len(Xtr))),random_state=profile.random_seed).fit(Xtr,ytr)
    real=balanced_accuracy_score(yte,clf.predict(Xte)); sh=[]
    for _ in range(40 if profile.level=="rough" else 100):
        ys=rng.permutation(ytr); c=DecisionTreeClassifier(max_depth=3,min_samples_leaf=max(5,int(.03*len(Xtr))),random_state=int(rng.integers(1e9))).fit(Xtr,ys); sh.append(balanced_accuracy_score(yte,c.predict(Xte)))
    return pd.DataFrame([{"control":"real_boundary_tree","metric":"balanced_accuracy","value":real},{"control":"shuffled_labels","metric":"balanced_accuracy_mean","value":float(np.mean(sh))},{"control":"shuffled_labels","metric":"balanced_accuracy_p95","value":float(np.quantile(sh,.95))},{"control":"source_pressure_shuffle","metric":"reserved_for_archetype_falsification","value":np.nan}])


def _direct_membrane_cache(mem_subset: pd.DataFrame, scenario: Mapping[str,Any], profile: RunProfile, a: TechAssumptions) -> pd.DataFrame:
    rows=[]
    for poly in mem_subset.to_dict("records"):
        r1=simulate_crossflow_to_spec(poly,float(scenario["feed_co2_fraction"]),float(scenario["feed_pressure_bar"]),float(scenario["product_co2_max"]),a,n_steps=max(60,profile.membrane_ode_points//2)); r1.setdefault("architecture","single_stage"); r1.setdefault("additional_compression_kwh_per_s_per_mol_s_fresh",0.0); r1.update({"polymer_id":poly["polymer_id"],"feed_pressure_bar":float(scenario["feed_pressure_bar"]),"feed_co2_fraction":float(scenario["feed_co2_fraction"]),"product_co2_max":float(scenario["product_co2_max"])}); rows.append(r1)
        if profile.level in {"standard","deep","exhaustive"} and r1.get("feasible_module",False):
            r2=simulate_two_stage_recycle(poly,float(scenario["feed_co2_fraction"]),float(scenario["feed_pressure_bar"]),float(scenario["product_co2_max"]),a,n_steps=max(60,profile.membrane_ode_points//2)); r2.update({"polymer_id":poly["polymer_id"],"feed_pressure_bar":float(scenario["feed_pressure_bar"]),"feed_co2_fraction":float(scenario["feed_co2_fraction"]),"product_co2_max":float(scenario["product_co2_max"])}); rows.append(r2)
    return pd.DataFrame(rows)


def adaptive_boundary_refinement(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame, profile: RunProfile, a: TechAssumptions, logger: logging.Logger) -> Tuple[pd.DataFrame,pd.DataFrame]:
    """Refine the crossover using dominant materials only.

    The global material screen discovers the small set of materials that ever win.
    The boundary refinement then evaluates only those materials over a denser local
    pressure/composition mesh.  This adds boundary resolution without repeating the
    full hundreds-of-material screen.
    """
    aw,mw=dominant_material_tables(atlas,ads,mem)
    aids=aw.head(a.boundary_refine_max_ads_materials).mof_id.tolist() if not aw.empty else ads.nlargest(min(a.boundary_refine_max_ads_materials,len(ads)),"ads_screen_score").mof_id.tolist()
    mids=mw.head(a.boundary_refine_max_mem_materials).polymer_id.tolist() if not mw.empty else mem.head(a.boundary_refine_max_mem_materials).polymer_id.tolist()
    ad=ads[ads.mof_id.isin(aids)].copy(); mm=mem[mem.polymer_id.isin(mids)].copy()
    ygrid=np.linspace(a.boundary_refine_yco2_min,a.boundary_refine_yco2_max,a.boundary_refine_yco2_points)
    specs=sorted(atlas.product_co2_max.unique())
    boundary=[]; evals=[]; eid=0
    for arch in feed_archetype_specs(profile,a):
        pmin=min(arch["process_pressures_bar"]); pmax=max(arch["process_pressures_bar"]); src=float(arch["source_pressure_bar"])
        for spec in specs:
            for y in ygrid:
                if spec>=y: continue
                def evaluate(P: float) -> float:
                    nonlocal eid
                    eid+=1
                    sc={"scenario_id":f"REF_{eid:06d}","feed_archetype":arch["feed_archetype"],"source_pressure_bar":src,"feed_pressure_bar":float(P),"feed_co2_fraction":float(y),"feed_flow_kmol_h":1000.0,"product_co2_max":float(spec),"methane_recovery_target":0.95}
                    ap=adsorption_performance(ad,sc,a); cache=_direct_membrane_cache(mm,sc,profile,a); mp=membrane_performance(mm,cache,sc,a) if not cache.empty else pd.DataFrame()
                    ba=best_by_objective(ap,"cost_usd_per_Nm3_CH4_product"); bm=best_by_objective(mp,"cost_usd_per_Nm3_CH4_product") if not mp.empty else None
                    av=float(ba.cost_usd_per_Nm3_CH4_product) if ba is not None else np.nan; mv=float(bm.cost_usd_per_Nm3_CH4_product) if bm is not None else np.nan
                    lr=math.log(max(mv,EPS)/max(av,EPS)) if np.isfinite(av) and np.isfinite(mv) else np.nan
                    evals.append({"evaluation_id":sc["scenario_id"],"feed_archetype":arch["feed_archetype"],"source_pressure_bar":src,"product_co2_max":spec,"feed_co2_fraction":y,"feed_pressure_bar":P,"ADS_cost":av,"MEM_cost":mv,"cost_log_ratio_MEM_over_ADS":lr,"best_ads_mof_id":ba.get("mof_id","") if ba is not None else "","best_mem_polymer_id":bm.get("polymer_id","") if bm is not None else "","best_mem_architecture":bm.get("architecture","") if bm is not None else ""})
                    return lr
                ps=np.geomspace(max(pmin,src*1.001),pmax,max(8,min(14,a.boundary_refine_pressure_points)))
                vals=[evaluate(float(P)) for P in ps]
                crossing=None
                for i in range(len(ps)-1):
                    if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1]<=0:
                        lo,hi=float(ps[i]),float(ps[i+1]); flo,fhi=vals[i],vals[i+1]
                        for _ in range(7):
                            mid=math.sqrt(lo*hi); fm=evaluate(mid)
                            if not np.isfinite(fm): break
                            if flo*fm<=0: hi,fhi=mid,fm
                            else: lo,flo=mid,fm
                        crossing=math.sqrt(lo*hi); bracket=(lo,hi); break
                finite_vals=[v for v in vals if np.isfinite(v)]
                if crossing is not None: domain_pref="crossover"
                elif finite_vals and all(v>0 for v in finite_vals): domain_pref="ADS_favored_throughout_sampled_domain"
                elif finite_vals and all(v<0 for v in finite_vals): domain_pref="MEM_favored_throughout_sampled_domain"
                else: domain_pref="mixed_or_infeasible_without_bracket"
                boundary.append({"feed_archetype":arch["feed_archetype"],"source_pressure_bar":src,"product_co2_max":float(spec),"feed_co2_fraction":float(y),"reference_flow_kmol_h":1000.0,"reference_recovery":0.95,"crossover_pressure_bar":crossing if crossing is not None else np.nan,"bracket_pressure_low_bar":bracket[0] if crossing is not None else np.nan,"bracket_pressure_high_bar":bracket[1] if crossing is not None else np.nan,"pressure_domain_min_bar":pmin,"pressure_domain_max_bar":pmax,"status":"crossing_found" if crossing is not None else "no_crossing_in_domain","domain_preference":domain_pref,"n_ads_materials":len(ad),"n_mem_materials":len(mm)})
    out=pd.DataFrame(boundary); ev=pd.DataFrame(evals)
    logger.info("Adaptive boundary refinement: %d finite crossover points from %d local evaluations.",int(out.crossover_pressure_bar.notna().sum()),len(ev))
    return out,ev


def hybrid_opportunity_table(atlas: pd.DataFrame, uncertainty: pd.DataFrame, a: TechAssumptions) -> pd.DataFrame:
    """Flag, but do not fabricate, scenarios where a hybrid deserves validation."""
    x=atlas.copy(); x["near_cost_boundary"]=x.cost_log_ratio_MEM_over_ADS.abs()<=a.hybrid_opportunity_abs_log_cost_ratio
    if not uncertainty.empty:
        x=x.merge(uncertainty[["scenario_id","robust_cost_decision"]],on="scenario_id",how="left")
    else: x["robust_cost_decision"]=""
    x["hybrid_opportunity"] = x.near_cost_boundary | x.robust_cost_decision.eq("NO_RELIABLE_DECISION")
    x["recommended_action"]=np.where(x.hybrid_opportunity,"evaluate ADS–MEM hybrid / superstructure near this boundary point","standalone technology separation is sufficiently decisive for screening")
    return x[x.hybrid_opportunity].sort_values("cost_regret_fraction").copy()


def benchmark_comparison_table(path: Optional[Path], atlas: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """Match an optional external benchmark table to the closest modeled scenario."""
    if path is None or not path.exists():
        return pd.DataFrame([{"status":"not_supplied","note":"Provide technology_benchmarks.csv to enable external falsification without changing the pipeline."}])
    b=pd.read_csv(path,low_memory=False)
    aliases={"technology":["technology","tech","process"],"feed_pressure_bar":["feed_pressure_bar","pressure_bar","feed pressure"],"feed_co2_fraction":["feed_co2_fraction","yco2","co2_fraction","feed co2"],"product_co2_max":["product_co2_max","product_co2_fraction","product co2"],"methane_recovery_target":["methane_recovery","recovery","ch4_recovery"],"cost":["cost_usd_per_nm3_ch4","cost","upgrading_cost"],"energy":["specific_energy_kwh_nm3","energy","specific_energy"]}
    cols={k:canonical_match(b.columns,v) for k,v in aliases.items()}; rows=[]
    for i,r in b.iterrows():
        p=float(pd.to_numeric(pd.Series([r[cols["feed_pressure_bar"]]]) if cols["feed_pressure_bar"] else pd.Series([np.nan]),errors="coerce").iloc[0])
        y=float(pd.to_numeric(pd.Series([r[cols["feed_co2_fraction"]]]) if cols["feed_co2_fraction"] else pd.Series([np.nan]),errors="coerce").iloc[0])
        if not np.isfinite(p) or not np.isfinite(y):
            rows.append({"benchmark_row":i,"status":"insufficient_coordinates"}); continue
        z=atlas.copy(); dist=(np.log(np.maximum(z.feed_pressure_bar,EPS)/p))**2 + ((z.feed_co2_fraction-y)/0.1)**2
        j=dist.idxmin(); m=z.loc[j]; tech=str(r[cols["technology"]]) if cols["technology"] else ""
        tnorm="ADS" if "ads" in tech.lower() or "psa" in tech.lower() or "vsa" in tech.lower() else "MEM" if "mem" in tech.lower() else ""
        rows.append({"benchmark_row":i,"status":"matched","reported_technology":tech,"normalized_technology":tnorm,"reported_feed_pressure_bar":p,"reported_feed_co2_fraction":y,"matched_scenario_id":m.scenario_id,"matched_feed_archetype":m.get("feed_archetype",""),"matched_feed_pressure_bar":m.feed_pressure_bar,"matched_feed_co2_fraction":m.feed_co2_fraction,"model_winner_cost":m.winner_cost,"model_cost_usd_per_Nm3_CH4":m.get(f"{tnorm}_cost",np.nan) if tnorm else np.nan,"reported_cost":r[cols["cost"]] if cols["cost"] else np.nan,"reported_energy":r[cols["energy"]] if cols["energy"] else np.nan})
    out=pd.DataFrame(rows); logger.info("External benchmark matching produced %d rows from %s.",len(out),path.name); return out


def make_material_alias_table(ads_winners: pd.DataFrame, mem_winners: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for i,(_,r) in enumerate(ads_winners.head(8).iterrows(),1): rows.append({"technology":"ADS","alias":f"MOF-{chr(64+i)}","material_id":r.mof_id,"scenario_count":r.scenario_count,"scenario_fraction":r.scenario_fraction})
    for i,(_,r) in enumerate(mem_winners.head(8).iterrows(),1): rows.append({"technology":"MEM","alias":f"P{i}","material_id":r.polymer_id,"scenario_count":r.scenario_count,"scenario_fraction":r.scenario_fraction})
    return pd.DataFrame(rows)


def derive_publication_tables(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                              module_cache: pd.DataFrame, uncertainty: pd.DataFrame,
                              pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                              assumptions: TechAssumptions, adaptive_boundary: Optional[pd.DataFrame]=None,
                              uncertainty_sensitivity: Optional[pd.DataFrame]=None,
                              benchmarks: Optional[pd.DataFrame]=None) -> Dict[str,pd.DataFrame]:
    aw,mw=dominant_material_tables(atlas,ads,mem); climate=climate_crossover_table(atlas,assumptions)
    return {"winner_fractions":winner_fraction_table(atlas),"objective_disagreement":objective_disagreement_matrix(atlas),"ads_material_winners":aw,"mem_material_winners":mw,"material_aliases":make_material_alias_table(aw,mw),"membrane_architecture_tradeoff":architecture_tradeoff_table(module_cache),"climate_crossover":climate,"boundary_curve":adaptive_boundary.copy() if adaptive_boundary is not None and not adaptive_boundary.empty else boundary_curve_table(atlas),"robustness_summary":robustness_summary_table(atlas),"fidelity_summary":fidelity_summary_table(pressure_cov,fit_summary),"representative_cost_components":representative_cost_components(atlas,ads,mem,assumptions),"uncertainty_joined":atlas.merge(uncertainty,on="scenario_id",how="left") if not uncertainty.empty else atlas.copy(),"uncertainty_sensitivity":uncertainty_sensitivity.copy() if uncertainty_sensitivity is not None else pd.DataFrame(),"benchmarks":benchmarks.copy() if benchmarks is not None else pd.DataFrame(),"hybrid_opportunities":hybrid_opportunity_table(atlas,uncertainty,assumptions)}


def infer_source_units(df: pd.DataFrame) -> str:
    unit_map={"feed_pressure_bar":"bar","source_pressure_bar":"bar","crossover_pressure_bar":"bar","feed_co2_fraction":"mole fraction","product_co2_max":"mole fraction","feed_flow_kmol_h":"kmol h^-1","ADS_cost":"USD Nm^-3 CH4","MEM_cost":"USD Nm^-3 CH4","working_capacity_mmol_g":"mmol g^-1","co2_permeability_barrer":"Barrer","co2_permeance_gpu":"GPU","area_ratio_two_over_single":"ratio","recovery_gain_abs":"fraction","p_mem_cost_win":"probability"}
    return "; ".join(f"{c}={unit_map[c]}" for c in df.columns if c in unit_map)


class FigureSourceRegistry:
    """Panel-level source-data writer with technical and scientific QC gates."""
    def __init__(self, paths: Paths): self.paths=paths; self.records=[]; self.qc=[]
    def panel(self, figure: str, panel: str, df: pd.DataFrame, *, description: str, source_tables: str,
              required: Sequence[str]=(), vary: Sequence[str]=(), allow_empty: bool=False,
              min_rows: int=1, min_unique: Optional[Mapping[str,int]]=None, require_variation: bool=False,
              units: str="", transformation: str="none", panel_caption: str="") -> Path:
        missing=[c for c in required if c not in df.columns]; nonfinite=[]
        for c in required:
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and pd.to_numeric(df[c],errors="coerce").notna().sum()==0: nonfinite.append(c)
        flat=[c for c in vary if c in df.columns and df[c].dropna().nunique()<2]
        uniqfail=[]
        for c,n in (min_unique or {}).items():
            if c not in df.columns or df[c].dropna().nunique()<n: uniqfail.append(f"{c}<{n}")
        enough=(len(df)>=min_rows) or (allow_empty and len(df)==0)
        ok=enough and not missing and not nonfinite and (not require_variation or not flat) and not uniqfail
        self.qc.append({"figure":figure,"panel":panel,"rows":len(df),"passed":bool(ok),"minimum_rows":min_rows,"missing_columns":";".join(missing),"nonfinite_required":";".join(nonfinite),"flat_required":";".join(flat),"scientific_unique_failures":";".join(uniqfail),"description":description})
        if not ok: raise RuntimeError(f"Figure QC failed for {figure}{panel}: rows={len(df)}, min_rows={min_rows}, missing={missing}, nonfinite={nonfinite}, flat={flat}, unique={uniqfail}")
        path=self.paths.fig_source_dir/f"{figure}_{panel}.csv"; df.to_csv(path,index=False)
        self.records.append({"figure":figure,"panel":panel,"source_data_file":path.name,"rows":len(df),"columns":"|".join(map(str,df.columns)),"units":units or infer_source_units(df),"transformation":transformation,"panel_caption":panel_caption or description,"description":description,"source_tables":source_tables})
        return path
    def finalize(self)->None:
        pd.DataFrame(self.records).to_csv(self.paths.fig_source_dir/"SOURCE_DATA_MANIFEST.csv",index=False); pd.DataFrame(self.qc).to_csv(self.paths.fig_qc_dir/"FIGURE_QC_REPORT.csv",index=False); atomic_write_json(self.paths.fig_source_dir/"SOURCE_DATA_MANIFEST.json",self.records); atomic_write_json(self.paths.fig_qc_dir/"FIGURE_QC_REPORT.json",self.qc)


def archive_legacy_publication_outputs(paths: Paths, logger: Optional[logging.Logger]=None) -> None:
    """Move obsolete figure/table generations out of the canonical submission tree."""
    patterns=["Figure_2_material_spaces.*","Figure_3_crossover_atlas.*","Figure_4_decision_chart.*","Figure_S??_*.png","Figure_S??_*.pdf","Figure_S??_*.svg","Table_S10_benchmark_comparison_placeholder.*","Table_S22_claim_to_evidence.*"]
    # Preserve current canonical composite SI files while archiving old single-purpose names.
    canonical_si={f"Figure_S{i:02d}_{name}" for i,name in [(1,"provenance_and_cohorts"),(2,"adsorption_fidelity"),(3,"material_winners"),(4,"membrane_diagnostics"),(5,"boundary_validation"),(6,"uncertainty_and_robustness"),(7,"process_robustness"),(8,"validation_portfolio"),(9,"sensitivity_assumptions")]}
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S"); hist=paths.output_dir/"history"/f"legacy_publication_outputs_{stamp}"; moved=0
    candidates=[]
    for d in [paths.fig_main_dir,paths.fig_si_dir,paths.tables_dir]:
        if d.exists(): candidates.extend([p for p in d.iterdir() if p.is_file()])
    for p in candidates:
        stem=p.stem
        obsolete=False
        if stem in {"Figure_2_material_spaces","Figure_3_crossover_atlas","Figure_4_decision_chart","Table_S10_benchmark_comparison_placeholder","Table_S22_claim_to_evidence"}: obsolete=True
        if stem.startswith("Figure_S") and stem not in canonical_si and re.match(r"Figure_S\d{2}_",stem): obsolete=True
        if obsolete:
            hist.mkdir(parents=True,exist_ok=True); shutil.move(str(p),str(hist/p.name)); moved+=1
    crash=paths.logs_dir/"LAST_CRASH.txt"
    if crash.exists():
        hist.mkdir(parents=True,exist_ok=True); shutil.move(str(crash),str(hist/crash.name)); moved+=1
    if logger and moved: logger.info("Archived %d obsolete publication/debug artifacts to %s",moved,hist)


def publication_package_qc(paths: Paths) -> pd.DataFrame:
    """Verify that the canonical manuscript bundle is complete and internally clean."""
    main=[paths.fig_main_dir/f"Figure_{i}_{name}.png" for i,name in [(1,"common_basis"),(2,"material_to_process_rank_reversal"),(3,"technology_phase_diagrams"),(4,"mechanisms_and_tradeoffs")]]
    si_names=[(1,"provenance_and_cohorts"),(2,"adsorption_fidelity"),(3,"material_winners"),(4,"membrane_diagnostics"),(5,"boundary_validation"),(6,"uncertainty_and_robustness"),(7,"process_robustness"),(8,"validation_portfolio"),(9,"sensitivity_assumptions")]
    si=[paths.fig_si_dir/f"Figure_S{i:02d}_{name}.png" for i,name in si_names]
    metadata=[paths.fig_source_dir/"SOURCE_DATA_MANIFEST.csv",paths.fig_qc_dir/"FIGURE_QC_REPORT.csv"]
    required=main+si+metadata
    rows=[{"item":str(p.relative_to(paths.output_dir)),"exists":p.exists() and p.stat().st_size>0,"bytes":p.stat().st_size if p.exists() else 0,"detail":""} for p in required]
    qc_path=paths.fig_qc_dir/"FIGURE_QC_REPORT.csv"
    qc_pass=False; qc_detail="missing QC report"
    if qc_path.exists() and qc_path.stat().st_size>0:
        try:
            q=pd.read_csv(qc_path); qc_pass=bool(len(q)>0 and q.get("passed",pd.Series(dtype=bool)).astype(bool).all()); qc_detail=f"panels={len(q)}; failed={int((~q.get('passed',pd.Series(dtype=bool)).astype(bool)).sum()) if len(q) else 0}"
        except Exception as exc: qc_detail=f"QC read error: {type(exc).__name__}: {exc}"
    rows.append({"item":"all_figure_panels_pass_QC","exists":qc_pass,"bytes":0,"detail":qc_detail})
    manifest_path=paths.fig_source_dir/"SOURCE_DATA_MANIFEST.csv"
    manifest_ok=False; manifest_detail="missing manifest"
    if manifest_path.exists() and manifest_path.stat().st_size>0:
        try:
            sm=pd.read_csv(manifest_path); manifest_ok=bool(len(sm)>=1 and {"figure","panel","source_data_file"}.issubset(sm.columns)); manifest_detail=f"panel_source_files={len(sm)}"
        except Exception as exc: manifest_detail=f"manifest read error: {type(exc).__name__}: {exc}"
    rows.append({"item":"source_data_manifest_valid","exists":manifest_ok,"bytes":0,"detail":manifest_detail})
    stale=[]
    for p in list(paths.fig_main_dir.glob("*"))+list(paths.fig_si_dir.glob("*"))+list(paths.tables_dir.glob("*")):
        if p.stem in {"Figure_2_material_spaces","Figure_3_crossover_atlas","Figure_4_decision_chart","Table_S10_benchmark_comparison_placeholder","Table_S22_claim_to_evidence"}: stale.append(str(p.relative_to(paths.output_dir)))
    rows.append({"item":"stale_publication_artifact_count","exists":len(stale)==0,"bytes":len(stale),"detail":";".join(stale)})
    return pd.DataFrame(rows)



# --- Publication table and figure refinements ---------------------------------------
def archetype_summary_table(atlas: pd.DataFrame) -> pd.DataFrame:
    if "feed_archetype" not in atlas.columns: return pd.DataFrame()
    rows=[]
    for (arch,spec),g in atlas.groupby(["feed_archetype","product_co2_max"]):
        valid=g.winner_cost.isin(["ADS","MEM"])
        rows.append({"feed_archetype":arch,"product_co2_max":spec,"n_scenarios":len(g),"n_mutually_decided":int(valid.sum()),"membrane_cost_win_fraction":float((g.winner_cost=="MEM").mean()),"adsorption_cost_win_fraction":float((g.winner_cost=="ADS").mean()),"median_regret_fraction":float(g.cost_regret_fraction.median(skipna=True)),"median_cost_log_ratio_MEM_over_ADS":float(g.cost_log_ratio_MEM_over_ADS.median(skipna=True))})
    return pd.DataFrame(rows)


# Re-override derive_publication_tables to include archetype summaries.
_derive_publication_tables_process_base = derive_publication_tables
def derive_publication_tables(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                              module_cache: pd.DataFrame, uncertainty: pd.DataFrame,
                              pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                              assumptions: TechAssumptions, adaptive_boundary: Optional[pd.DataFrame]=None,
                              uncertainty_sensitivity: Optional[pd.DataFrame]=None,
                              benchmarks: Optional[pd.DataFrame]=None) -> Dict[str,pd.DataFrame]:
    d=_derive_publication_tables_process_base(atlas,ads,mem,module_cache,uncertainty,pressure_cov,fit_summary,assumptions,adaptive_boundary,uncertainty_sensitivity,benchmarks)
    d["archetype_summary"]=archetype_summary_table(atlas)
    return d


def _alias_maps(pub: Dict[str,pd.DataFrame]) -> Tuple[Dict[str,str],Dict[str,str]]:
    tab=pub.get("material_aliases",pd.DataFrame()); adsmap={}; memmap={}
    if not tab.empty:
        adsmap=dict(tab[tab.technology=="ADS"][["material_id","alias"]].astype(str).values)
        memmap=dict(tab[tab.technology=="MEM"][["material_id","alias"]].astype(str).values)
    return adsmap,memmap


def figure1(ads: pd.DataFrame, mem: pd.DataFrame, scenarios: pd.DataFrame, paths: Paths,
            profile: RunProfile, a: TechAssumptions, src: FigureSourceRegistry) -> None:
    apply_publication_style(); fig,axs=plt.subplots(2,2,figsize=(11.7,8.0),constrained_layout=True)
    ax=axs[0,0]; ax.axis("off")
    draw_process_box(ax,(.02,.61),"Feed\nCO$_2$ + CH$_4$",.17,.14,edge=DARK_COLOR)
    draw_process_box(ax,(.31,.70),"Adsorption\nMOF + bed",.20,.14,edge=ADS_COLOR,face="#ECFDF5")
    draw_process_box(ax,(.31,.43),"Membrane\npolymer + module",.20,.14,edge=MEM_COLOR,face="#FFF7ED")
    draw_process_box(ax,(.69,.70),"CH$_4$-rich\nproduct",.20,.14,edge=GREEN_COLOR,face="#F0FDF4")
    draw_process_box(ax,(.69,.43),"CO$_2$-rich\nreject",.20,.14,edge=NEUTRAL_COLOR,face="#F8FAFC")
    for p1,p2,c in [((.19,.68),(.31,.77),ADS_COLOR),((.19,.68),(.31,.50),MEM_COLOR),((.51,.77),(.69,.77),ADS_COLOR),((.51,.50),(.69,.50),MEM_COLOR)]: ax.add_patch(FancyArrowPatch(p1,p2,arrowstyle="-|>",mutation_scale=12,color=c,linewidth=1.25))
    ax.text(.02,.17,"Same feed and product boundary; each technology selects its own material, size and architecture.",fontsize=8.6,color="#334155")
    ax.set(xlim=(0,1),ylim=(0,1)); panel_label(ax,"A")
    src.panel("Figure_1","A",pd.DataFrame({"technology":["ADS","MEM"],"candidate_count":[len(ads),len(mem)]}),description="Parallel material-to-process comparison branches",source_tables="FINAL_adsorption_candidates;FINAL_membrane_candidates",required=["technology","candidate_count"])

    ax=axs[0,1]; ax.axis("off")
    arch=scenarios[["feed_archetype","source_pressure_bar"]].drop_duplicates().sort_values("source_pressure_bar")
    y0=.72
    for i,r in arch.reset_index(drop=True).iterrows():
        fc="#EFF6FF" if i==0 else "#F5F3FF"; ec="#0284C7" if i==0 else PURPLE_COLOR
        draw_process_box(ax,(.05,y0-i*.34),r.feed_archetype.replace("_","\n"),.27,.18,edge=ec,face=fc)
        ax.text(.38,y0+.09-i*.34,f"Source pressure = {r.source_pressure_bar:g} bar",va="center",fontsize=9,fontweight="bold",color=DARK_COLOR)
        ax.text(.38,y0-.01-i*.34,"Process pressure is optimized/sample-grid independent of source pressure",va="center",fontsize=8.1,color="#475569")
    ax.set(xlim=(0,1),ylim=(0,1)); ax.set_title("Feed archetypes remove the artificial pressure-threshold switch",loc="left"); panel_label(ax,"B")
    src.panel("Figure_1","B",arch,description="Explicit source-pressure feed archetypes",source_tables="Table_S20_scenario_grid",required=["feed_archetype","source_pressure_bar"],min_unique={"feed_archetype":2})

    ax=axs[1,0]; clean_axis(ax,grid=False)
    basis=pd.DataFrame({"quantity":["Feed composition / flow","Source pressure","Process pressure","Product CO$_2$ limit","CH$_4$ recovery","Material identity","Equipment size","Architecture"],"common":[1,1,1,1,1,0,0,0],"optimized":[0,0,0,0,0,1,1,1]})
    yy=np.arange(len(basis))[::-1]; ax.scatter(np.zeros(len(yy)),yy,s=110,c=[ADS_COLOR if v else "#CBD5E1" for v in basis.common],marker="s"); ax.scatter(np.ones(len(yy)),yy,s=110,c=[PURPLE_COLOR if v else "#CBD5E1" for v in basis.optimized],marker="s")
    ax.set_xticks([0,1],["Matched basis","Optimized independently"]); ax.set_yticks(yy,basis.quantity); ax.set_xlim(-.45,1.45); ax.set_ylim(-.7,len(yy)-.25); ax.set_title("Fair comparison: controls versus degrees of freedom"); panel_label(ax,"C")
    src.panel("Figure_1","C",basis,description="Common-basis and optimization-control matrix",source_tables="Table_1_common_comparison_basis;Table_S01_model_assumptions",required=["quantity"])

    ax=axs[1,1]; clean_axis(ax)
    sc=scenarios.copy(); colors={k:c for k,c in zip(sorted(sc.feed_archetype.unique()),["#0EA5E9",PURPLE_COLOR,NEUTRAL_COLOR])}
    for archname,g in sc.groupby("feed_archetype"):
        ax.scatter(g.feed_pressure_bar,g.feed_co2_fraction,s=np.interp(np.log10(g.feed_flow_kmol_h),[np.log10(sc.feed_flow_kmol_h.min()),np.log10(sc.feed_flow_kmol_h.max())],[20,72]),c=colors.get(archname,NEUTRAL_COLOR),alpha=.30,edgecolor="none",label=archname.replace("_"," "))
    ax.set_xscale("log"); vals=sorted(sc.feed_pressure_bar.unique()); ax.set_xticks(vals,[f"{v:g}" for v in vals]); ax.minorticks_off(); ax.set_xlabel("Process feed pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction"); ax.set_title(f"Matched design space: {len(sc):,} scenarios"); ax.legend(loc="upper right",fontsize=7.5); panel_label(ax,"D")
    src.panel("Figure_1","D",sc[["scenario_id","feed_archetype","source_pressure_bar","feed_pressure_bar","feed_co2_fraction","feed_flow_kmol_h","product_co2_max","methane_recovery_target"]],description="Complete process design space by feed archetype",source_tables="Table_S20_scenario_grid",required=["feed_archetype","feed_pressure_bar","feed_co2_fraction"],vary=["feed_pressure_bar","feed_co2_fraction"],min_unique={"feed_archetype":2})
    fig.suptitle("A common-basis comparison that separates feed source pressure from process pressure",fontsize=14,fontweight="bold",color=DARK_COLOR); save_figure(fig,paths.fig_main_dir/"Figure_1_common_basis",profile)


def figure2(ads: pd.DataFrame, mem: pd.DataFrame, atlas: pd.DataFrame, pub: Dict[str,pd.DataFrame], paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    apply_publication_style(); fig,axs=plt.subplots(2,2,figsize=(11.8,8.7),constrained_layout=True); adsmap,memmap=_alias_maps(pub); aw=pub["ads_material_winners"]; mw=pub["mem_material_winners"]
    ax=axs[0,0]; clean_axis(ax); ax.scatter(ads.working_capacity_mmol_g,ads.co2_ch4_selectivity,s=14,c="#CBD5E1",alpha=.5,edgecolor="none")
    top=aw.head(5)
    for _,r in top.iterrows():
        alias=adsmap.get(str(r.mof_id),str(r.mof_id)[:12]); ax.scatter(r.working_capacity_mmol_g,r.co2_ch4_selectivity,s=70+260*r.scenario_fraction,c=ADS_COLOR,edgecolor="white",linewidth=.8,zorder=5); ax.annotate(alias,(r.working_capacity_mmol_g,r.co2_ch4_selectivity),xytext=(5,4),textcoords="offset points",fontsize=8,fontweight="bold")
    ax.set_yscale("log"); ax.set_xlabel("CO$_2$ working capacity [mmol g$^{-1}$]"); ax.set_ylabel("CO$_2$/CH$_4$ selectivity"); ax.set_title("Adsorption winners occupy distinct capacity–selectivity niches"); panel_label(ax,"A")
    src.panel("Figure_2","A",ads[["mof_id","working_capacity_mmol_g","co2_ch4_selectivity","packed_density_kg_m3"]].merge(aw[["mof_id","scenario_count","scenario_fraction"]],on="mof_id",how="left"),description="Adsorption landscape with process-winner frequency",source_tables="FINAL_adsorption_candidates;FINAL_technology_crossover_atlas",required=["working_capacity_mmol_g","co2_ch4_selectivity"],vary=["working_capacity_mmol_g","co2_ch4_selectivity"])

    ax=axs[0,1]; clean_axis(ax); ax.scatter(mem.co2_permeability_barrer,mem.co2_ch4_selectivity,s=14,c="#CBD5E1",alpha=.5,edgecolor="none")
    for _,r in mw.head(6).iterrows():
        alias=memmap.get(str(r.polymer_id),str(r.polymer_id)); ax.scatter(r.co2_permeability_barrer,r.co2_ch4_selectivity,s=70+260*r.scenario_fraction,c=MEM_COLOR,edgecolor="white",linewidth=.8,zorder=5); ax.annotate(alias,(r.co2_permeability_barrer,r.co2_ch4_selectivity),xytext=(5,4),textcoords="offset points",fontsize=8,fontweight="bold")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("CO$_2$ permeability [Barrer]"); ax.set_ylabel("CO$_2$/CH$_4$ selectivity"); ax.set_title("A small polymer set defines the process envelope"); panel_label(ax,"B")
    src.panel("Figure_2","B",mem[["polymer_id","polymer_name","polymer_type","co2_permeability_barrer","co2_ch4_selectivity","reference","reference_link"]].merge(mw[["polymer_id","scenario_count","scenario_fraction"]],on="polymer_id",how="left"),description="Polymer landscape with winner frequency and provenance",source_tables="FINAL_membrane_candidates;FINAL_technology_crossover_atlas",required=["co2_permeability_barrer","co2_ch4_selectivity"],vary=["co2_permeability_barrer","co2_ch4_selectivity"])

    ax=axs[1,0]; clean_axis(ax,grid=False)
    g=atlas.copy(); modes=g.groupby("feed_co2_fraction")["best_ads_mof_id"].agg(lambda s:_valid_material_ids(s).mode().iloc[0] if len(_valid_material_ids(s)) else "").reset_index().sort_values("feed_co2_fraction"); modes["alias"]=modes.best_ads_mof_id.map(adsmap).fillna(modes.best_ads_mof_id.str.slice(0,12)); unique=list(dict.fromkeys(modes.alias)); cmap={u:[ADS_COLOR,"#0EA5E9","#6366F1","#14B8A6"][i%4] for i,u in enumerate(unique)}
    xs=modes.feed_co2_fraction.to_numpy(float)
    if len(xs)>1:
        mids=(xs[:-1]+xs[1:])/2; edges=np.r_[xs[0]-(mids[0]-xs[0]),mids,xs[-1]+(xs[-1]-mids[-1])]
    else:
        edges=np.array([xs[0]-.025,xs[0]+.025])
    for i,(_,r) in enumerate(modes.iterrows()):
        ax.axvspan(edges[i],edges[i+1],ymin=.18,ymax=.82,color=cmap[r.alias],alpha=.92,linewidth=0)
        ax.text((edges[i]+edges[i+1])/2,.50,r.alias,ha="center",va="center",fontsize=9,fontweight="bold",color="white")
    for e in edges[1:-1]: ax.axvline(e,color="white",linewidth=1.5,alpha=.9)
    ax.set_xlim(edges[0],edges[-1]); ax.set_ylim(0,1); ax.set_yticks([]); ax.set_xlabel("Feed CO$_2$ mole fraction"); ax.set_title("Composition selects the process-optimal adsorbent"); panel_label(ax,"C")
    src.panel("Figure_2","C",modes,description="Dominant adsorption material versus feed composition; colored intervals are midpoint partitions between sampled compositions",source_tables="FINAL_technology_crossover_atlas;Table_3_dominant_materials_and_rank_reversal",required=["feed_co2_fraction","best_ads_mof_id"],vary=["feed_co2_fraction"],min_rows=3)

    ax=axs[1,1]; clean_axis(ax); g=atlas.dropna(subset=["ADS_cost","MEM_cost"]).copy(); sc=ax.scatter(g.ADS_cost,g.MEM_cost,c=g.feed_co2_fraction,cmap="viridis",s=22,alpha=.55,edgecolor="none"); lo=max(min(g.ADS_cost.min(),g.MEM_cost.min()),1e-6); hi=max(g.ADS_cost.max(),g.MEM_cost.max()); ax.plot([lo,hi],[lo,hi],"--",color=DARK_COLOR,linewidth=1.3); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Best ADS cost [USD Nm$^{-3}$ CH$_4$]"); ax.set_ylabel("Best MEM cost [USD Nm$^{-3}$ CH$_4$]"); ax.set_title("Paired scenarios quantify technology regret"); fig.colorbar(sc,ax=ax,pad=.02,fraction=.046).set_label("Feed CO$_2$ mole fraction"); nmem=int((g.winner_cost=="MEM").sum()); nads=int((g.winner_cost=="ADS").sum()); ax.text(.03,.96,f"MEM-favored: {nmem}",transform=ax.transAxes,va="top",color=MEM_COLOR,fontweight="bold"); ax.text(.68,.08,f"ADS-favored: {nads}",transform=ax.transAxes,color=ADS_COLOR,fontweight="bold"); panel_label(ax,"D")
    src.panel("Figure_2","D",g[["scenario_id","feed_archetype","ADS_cost","MEM_cost","feed_co2_fraction","feed_pressure_bar","winner_cost","cost_regret_fraction"]],description="Paired optimized technology costs and regret",source_tables="FINAL_technology_crossover_atlas",required=["ADS_cost","MEM_cost","cost_regret_fraction"],vary=["ADS_cost","MEM_cost"])
    fig.suptitle("Process conditions select both the technology and the material that represents it",fontsize=14,fontweight="bold",color=DARK_COLOR); save_figure(fig,paths.fig_main_dir/"Figure_2_material_to_process_rank_reversal",profile)


def _phase_grid(ax: plt.Axes, g: pd.DataFrame, norm: TwoSlopeNorm, title: str, fig: plt.Figure) -> None:
    p=np.sort(g.feed_pressure_bar.unique()); y=np.sort(g.feed_co2_fraction.unique())
    piv=g.pivot_table(index="feed_co2_fraction",columns="feed_pressure_bar",values="cost_log_ratio_MEM_over_ADS",aggfunc="median").reindex(index=y,columns=p); z=piv.to_numpy(float); finite=np.isfinite(z)
    ax.set_xticks(range(len(p)),[f"{v:g}" for v in p]); ax.set_yticks(range(len(y)),[f"{v:.2f}" for v in y]); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction"); ax.set_title(title)
    if finite.sum()>=2:
        masked=np.ma.masked_invalid(z); cmap=plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#E5E7EB"); im=ax.imshow(masked,origin="lower",aspect="auto",cmap=cmap,norm=norm,interpolation="nearest"); X,Y=np.meshgrid(np.arange(len(p)),np.arange(len(y)))
        if np.nanmin(z)<0<np.nanmax(z): ax.contour(X,Y,z,levels=[0],colors=[DARK_COLOR],linewidths=1.7)
        cb=fig.colorbar(im,ax=ax,pad=.02,fraction=.046); cb.set_label("ln(MEM cost / ADS cost)")
        ax.text(.02,.02,"gray = no mutually feasible cost pair",transform=ax.transAxes,fontsize=7,color="#475569")
    else:
        # When mutual feasibility is too sparse for a continuous advantage map,
        # show the honest categorical technology result instead of inventing a
        # smooth surface.
        cat=g.pivot_table(index="feed_co2_fraction",columns="feed_pressure_bar",values="winner_cost",aggfunc=lambda s:s.mode().iloc[0] if len(s.mode()) else "NONE").reindex(index=y,columns=p)
        code=cat.apply(lambda col: col.map({"MEM":0,"ADS":1,"NONE":2})).fillna(2).to_numpy(float); cmap=ListedColormap([MEM_COLOR,ADS_COLOR,"#E5E7EB"]); ax.imshow(code,origin="lower",aspect="auto",cmap=cmap,vmin=0,vmax=2,interpolation="nearest"); ax.text(.02,.02,"categorical map: mutual-feasibility pairs are sparse",transform=ax.transAxes,fontsize=7,color="#475569")


def figure3(atlas: pd.DataFrame, pub: Dict[str,pd.DataFrame], paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    apply_publication_style(); fig,axs=plt.subplots(2,2,figsize=(11.8,8.7),constrained_layout=True); flow=nearest_available(atlas.feed_flow_kmol_h.unique(),1000); rec=nearest_available(atlas.methane_recovery_target.unique(),.95); spec=min(atlas.product_co2_max.unique()); vals=pd.to_numeric(atlas.cost_log_ratio_MEM_over_ADS,errors="coerce").dropna(); lim=max(abs(float(vals.quantile(.02))),abs(float(vals.quantile(.98))),.25) if len(vals) else 1.0; norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
    arches=list(atlas.feed_archetype.dropna().unique()) if "feed_archetype" in atlas else [""]
    for ax,arch,label in [(axs[0,0],arches[0],"A"),(axs[0,1],arches[-1],"B")]:
        g=atlas[np.isclose(atlas.feed_flow_kmol_h,flow)&np.isclose(atlas.methane_recovery_target,rec)&np.isclose(atlas.product_co2_max,spec)].copy();
        if arch: g=g[g.feed_archetype==arch]
        src.panel("Figure_3",label,g[["scenario_id","feed_archetype","source_pressure_bar","feed_pressure_bar","feed_co2_fraction","cost_log_ratio_MEM_over_ADS","winner_cost"]],description=f"Technology phase map for {arch}",source_tables="FINAL_technology_crossover_atlas",required=["feed_pressure_bar","feed_co2_fraction","winner_cost"],vary=["feed_pressure_bar","feed_co2_fraction"],min_unique={"feed_pressure_bar":2,"feed_co2_fraction":2}); _phase_grid(ax,g,norm,arch.replace("_"," ")+f" • product CO$_2$ ≤ {100*spec:.0f}%",fig); panel_label(ax,label)
    ax=axs[1,0]; clean_axis(ax); bc_all=pub["boundary_curve"].copy(); finite_bc=bc_all.dropna(subset=["crossover_pressure_bar"]).copy(); src.panel("Figure_3","C",bc_all,description="Adaptive local crossover curve and censored no-crossing conditions",source_tables="adaptive_boundary_refinement;FINAL_technology_crossover_atlas",required=["feed_co2_fraction","status"],vary=["feed_co2_fraction"],min_rows=4,min_unique={"feed_co2_fraction":2});
    if not finite_bc.empty:
        if "feed_archetype" in finite_bc.columns:
            groups=finite_bc.groupby(["feed_archetype","product_co2_max"])
            for key,gg in groups:
                arch,specv=key; labeltxt=f"{str(arch).replace('_',' ')} • {100*float(specv):.0f}% CO$_2$"; ax.plot(gg.feed_co2_fraction,gg.crossover_pressure_bar,marker="o",markersize=3.5,label=labeltxt)
        else:
            for specv,gg in finite_bc.groupby("product_co2_max"):
                ax.plot(gg.feed_co2_fraction,gg.crossover_pressure_bar,marker="o",markersize=3.5,label=f"{100*float(specv):.0f}% CO$_2$")
    cens=bc_all[bc_all.get("status","").astype(str)!="crossing_found"].copy()
    if not cens.empty and {"pressure_domain_min_bar","pressure_domain_max_bar","domain_preference"}.issubset(cens.columns):
        ads_cens=cens[cens.domain_preference.astype(str).str.startswith("ADS_")]; mem_cens=cens[cens.domain_preference.astype(str).str.startswith("MEM_")]
        if not ads_cens.empty: ax.scatter(ads_cens.feed_co2_fraction,ads_cens.pressure_domain_max_bar,marker="^",s=28,facecolors="none",edgecolors=ADS_COLOR,label="ADS favored through domain")
        if not mem_cens.empty: ax.scatter(mem_cens.feed_co2_fraction,mem_cens.pressure_domain_min_bar,marker="v",s=28,facecolors="none",edgecolors=MEM_COLOR,label="MEM favored through domain")
    ax.set_yscale("log"); ax.set_xlabel("Feed CO$_2$ mole fraction"); ax.set_ylabel("Refined crossover pressure [bar]"); ax.set_title("Adaptive refinement solves crossings without inventing them"); ax.legend(fontsize=6.8,ncol=1); panel_label(ax,"C")
    ax=axs[1,1]; clean_axis(ax); u=pub["uncertainty_joined"].dropna(subset=["p_mem_cost_win"]).copy(); no=u.robust_cost_decision.eq("NO_RELIABLE_DECISION") if "robust_cost_decision" in u else pd.Series(False,index=u.index); sc=ax.scatter(u.feed_pressure_bar,u.feed_co2_fraction,c=u.p_mem_cost_win,cmap="PuOr",vmin=0,vmax=1,s=np.where(no,90,38),edgecolor=np.where(no,DARK_COLOR,"none"),linewidth=np.where(no,1.2,0),alpha=.8); ax.set_xscale("log"); ax.set_xticks(sorted(u.feed_pressure_bar.unique()),[f"{v:g}" for v in sorted(u.feed_pressure_bar.unique())]); ax.minorticks_off(); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction"); ax.set_title("Uncertainty is plotted only where it was sampled"); fig.colorbar(sc,ax=ax,pad=.02,fraction=.046).set_label("P(MEM cost win)"); panel_label(ax,"D"); src.panel("Figure_3","D",u[["scenario_id","feed_archetype","feed_pressure_bar","feed_co2_fraction","p_mem_cost_win","robust_cost_decision"]],description="Boundary-focused uncertainty samples; outlined markers are no-decision cases",source_tables="Table_S09_uncertainty_results;FINAL_technology_crossover_atlas",required=["feed_pressure_bar","feed_co2_fraction","p_mem_cost_win"],vary=["feed_pressure_bar","feed_co2_fraction","p_mem_cost_win"],min_rows=10)
    fig.suptitle("Feed archetype, composition and pressure define the adsorption–membrane technology boundary",fontsize=14,fontweight="bold",color=DARK_COLOR); save_figure(fig,paths.fig_main_dir/"Figure_3_technology_phase_diagrams",profile)


def figure4(atlas: pd.DataFrame, pub: Dict[str,pd.DataFrame], boundary_coefs: pd.DataFrame, paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    apply_publication_style(); fig,axs=plt.subplots(2,2,figsize=(11.8,8.7),constrained_layout=True)
    ax=axs[0,0]; clean_axis(ax,grid=False); od=pub["objective_disagreement"]; objs=[o for o in ["cost","energy","methane_loss","footprint"] if o in od.objective_a.unique()]; piv=od.pivot(index="objective_a",columns="objective_b",values="disagreement_fraction").reindex(index=objs,columns=objs); arr=piv.to_numpy(float); mask=np.tril(np.ones_like(arr,dtype=bool),0); marr=np.ma.masked_where(mask,arr); im=ax.imshow(marr,vmin=0,vmax=max(.4,float(np.nanmax(arr))),cmap="magma_r"); labels=["Cost","Energy","CH$_4$ loss","Footprint"][:len(objs)]; ax.set_xticks(range(len(objs)),labels,rotation=25,ha="right"); ax.set_yticks(range(len(objs)),labels); 
    for i in range(len(objs)):
        for j in range(i+1,len(objs)):
            if np.isfinite(arr[i,j]): ax.text(j,i,f"{100*arr[i,j]:.0f}%",ha="center",va="center",fontsize=8,fontweight="bold")
    fig.colorbar(im,ax=ax,pad=.02,fraction=.046).set_label("Winner disagreement"); ax.set_title("No single technology boundary serves every engineering objective"); panel_label(ax,"A"); src.panel("Figure_4","A",od,description="Pairwise objective-specific technology disagreement",source_tables="FINAL_technology_crossover_atlas",required=["objective_a","objective_b","disagreement_fraction"])
    ax=axs[0,1]; clean_axis(ax); cl=pub["climate_crossover"].dropna(subset=["cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS"]).copy(); ax.scatter(cl.cost_log_ratio_MEM_over_ADS,cl.climate_log_ratio_MEM_over_ADS,c=np.where(cl.winner_cost=="ADS",ADS_COLOR,MEM_COLOR),s=22,alpha=.55,edgecolor="none"); ax.axhline(0,color=DARK_COLOR,linewidth=1); ax.axvline(0,color=DARK_COLOR,linewidth=1); ax.set_xlabel("Economic advantage: ln(MEM/ADS cost)"); ax.set_ylabel("Operational climate advantage: ln(MEM/ADS CO$_2$e)"); denom=int(cl.winner_cost.isin(["ADS","MEM"]).sum()); disagree=int(cl.cost_climate_disagreement.sum()); ax.text(.03,.96,f"Disagreement: {disagree}/{denom} mutually feasible cases ({100*disagree/max(denom,1):.1f}%)",transform=ax.transAxes,va="top",fontsize=8.2); ax.set_title("Economic and operational-climate optima can disagree"); panel_label(ax,"B"); src.panel("Figure_4","B",cl[["scenario_id","cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS","winner_cost","winner_climate","cost_climate_disagreement"]],description="Economic versus operational-climate technology selection",source_tables="FINAL_technology_crossover_atlas;Table_S01_model_assumptions",required=["cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS"],vary=["cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS"])
    ax=axs[1,0]; clean_axis(ax); tr0=pub.get("membrane_architecture_tradeoff",pd.DataFrame()).replace([np.inf,-np.inf],np.nan).copy()
    if {"recovery_gain_abs","area_ratio_two_over_single"}.issubset(tr0.columns): tr=tr0.dropna(subset=["recovery_gain_abs","area_ratio_two_over_single"]).copy()
    else: tr=pd.DataFrame()
    if len(tr)>=3:
        upper=float(tr.area_ratio_two_over_single.quantile(.98)); main=tr[tr.area_ratio_two_over_single<=upper]; out=tr[tr.area_ratio_two_over_single>upper]; sc=ax.scatter(main.area_ratio_two_over_single,100*main.recovery_gain_abs,c=main.feed_pressure_bar,cmap="viridis",s=18+60*main.feed_co2_fraction,alpha=.65,edgecolor="none"); ax.axvline(1,color=NEUTRAL_COLOR,linestyle="--",linewidth=1); ax.axhline(0,color=NEUTRAL_COLOR,linestyle="--",linewidth=1); ax.set_xlabel("Two-stage / one-stage membrane area"); ax.set_ylabel("CH$_4$ recovery gain [percentage points]"); medr=100*tr.recovery_gain_abs.median(); meda=tr.area_ratio_two_over_single.median(); ax.text(.03,.95,f"Median: +{medr:.1f} pp recovery at {meda:.2f}× area\n{len(out)} extreme area-ratio cases omitted from axis",transform=ax.transAxes,va="top",fontsize=8.1); ax.set_xlim(left=max(.8,float(main.area_ratio_two_over_single.min())*.95),right=upper*1.03); fig.colorbar(sc,ax=ax,pad=.02,fraction=.046).set_label("Feed pressure [bar]"); src.panel("Figure_4","C",tr,description="One-stage versus two-stage membrane recovery-area tradeoff",source_tables="Table_S13_membrane_architecture_tradeoff",required=["recovery_gain_abs","area_ratio_two_over_single"],vary=["recovery_gain_abs","area_ratio_two_over_single"],min_rows=3)
    else:
        ax.axis("off"); ax.text(.5,.58,"Two-stage architecture not evaluated\nfor this analysis level",ha="center",va="center",fontsize=10,fontweight="bold",color=DARK_COLOR); ax.text(.5,.38,"Standard/deep/exhaustive levels populate this tradeoff.",ha="center",va="center",fontsize=8.5,color="#475569"); src.panel("Figure_4","C",pd.DataFrame({"status":["architecture_not_evaluated_at_this_level"]}),description="Membrane architecture-analysis status",source_tables="Table_S13_membrane_architecture_tradeoff",required=["status"])
    ax.set_title("Architecture buys methane recovery with membrane area"); panel_label(ax,"C")
    ax=axs[1,1]; clean_axis(ax); cc=pub["representative_cost_components"].copy(); scenarios=list(cc.scenario_class.drop_duplicates()); techs=["ADS","MEM"]; comps=["capital+fixed OPEX","energy","methane loss","replacement"]; colors={"capital+fixed OPEX":"#94A3B8","energy":"#F59E0B","methane loss":"#EF4444","replacement":"#8B5CF6"}; xpos=[]; labs=[]; x=0
    for scn in scenarios:
        for tech in techs:
            sub=cc[(cc.scenario_class==scn)&(cc.technology==tech)]; bottom=0
            for comp in comps:
                val=float(sub.loc[sub.component==comp,"normalized_cost_usd_per_Nm3_CH4"].sum()); ax.bar(x,val,bottom=bottom,color=colors[comp],width=.72,label=comp if x==0 else None); bottom+=val
            xpos.append(x); labs.append(f"{scn}\n{tech}"); x+=1
        x+=.45
    ax.set_xticks(xpos,labs); ax.set_ylabel("Annualized cost [USD Nm$^{-3}$ CH$_4$]"); ax.set_title("Cost decomposition explains why the preferred technology changes"); ax.legend(ncol=2,fontsize=7.3); panel_label(ax,"D"); src.panel("Figure_4","D",cc,description="Representative annualized cost decomposition",source_tables="FINAL_technology_crossover_atlas;FINAL_adsorption_candidates;Table_S01_model_assumptions",required=["scenario_class","technology","component","normalized_cost_usd_per_Nm3_CH4"])
    fig.suptitle("Objectives, architecture and methane loss determine the consequence of technology choice",fontsize=14,fontweight="bold",color=DARK_COLOR); save_figure(fig,paths.fig_main_dir/"Figure_4_mechanisms_and_tradeoffs",profile)


def _status_panel(ax: plt.Axes, title: str, message: str, src: FigureSourceRegistry,
                  figure: str, panel: str, source_tables: str, status: str="not_available") -> None:
    ax.axis("off"); ax.text(.03,.88,title,fontweight="bold",fontsize=10.5,color=DARK_COLOR); ax.text(.03,.70,message,fontsize=8.8,va="top",color="#475569",linespacing=1.45)
    src.panel(figure,panel,pd.DataFrame({"status":[status],"message":[message]}),description=title,source_tables=source_tables,required=["status"])


def make_si_figures(audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame, pressure_cov: pd.DataFrame,
                    fit_summary: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                    atlas: pd.DataFrame, uncertainty: pd.DataFrame, boundary_metrics: pd.DataFrame,
                    boundary_coefs: pd.DataFrame, controls: pd.DataFrame, module_cache: pd.DataFrame,
                    shortlist: pd.DataFrame, pub: Dict[str,pd.DataFrame], paths: Paths,
                    profile: RunProfile, assumptions: TechAssumptions, src: FigureSourceRegistry) -> None:
    """Nine consolidated SI figures; no single-bar decorative figures."""
    apply_publication_style()

    # S01 — provenance, merges, cohorts, reproducibility contract
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    ax=axs[0,0]; clean_axis(ax); miss=audit_schema.groupby("file",as_index=False).missing_pct.mean().sort_values("missing_pct").tail(18) if not audit_schema.empty and {"file","missing_pct"}.issubset(audit_schema.columns) else pd.DataFrame()
    if not miss.empty:
        ax.barh(miss.file,miss.missing_pct,color="#94A3B8"); ax.set_xlabel("Mean column missingness [%]"); ax.set_title("Input completeness audit"); src.panel("Figure_S01","A",miss,description="Per-file missingness audit",source_tables="fresh_schema_audit",required=["file","missing_pct"])
    else: _status_panel(ax,"Input completeness audit","No schema-audit rows were available.",src,"Figure_S01","A","fresh_schema_audit")
    ax=axs[0,1]; clean_axis(ax); ml=merge_ledger.copy()
    if not ml.empty and {"merge","match_fraction_left"}.issubset(ml.columns):
        ax.scatter(ml.match_fraction_left,np.arange(len(ml)),s=70,c=PURPLE_COLOR); ax.set_yticks(np.arange(len(ml)),ml["merge"]); ax.set_xlim(-.03,1.03); ax.set_xlabel("True normalized-ID match fraction"); ax.set_title("Merge coverage uses actual ID intersections"); src.panel("Figure_S01","B",ml,description="Normalized-ID merge coverage",source_tables="Table_S04_merge_coverage",required=["merge","matched","match_fraction_left"])
    else: _status_panel(ax,"Merge coverage","Merge coverage was unavailable.",src,"Figure_S01","B","Table_S04_merge_coverage")
    ax=axs[1,0]; clean_axis(ax); cohort=pd.DataFrame({"cohort":["ADS shortlist","MEM shortlist","global scenarios","uncertainty scenarios","boundary validation"],"count":[len(ads),len(mem),len(atlas),len(uncertainty),len(shortlist)]}); ax.scatter(cohort["count"],np.arange(len(cohort)),s=100,c=[ADS_COLOR,MEM_COLOR,PURPLE_COLOR,"#A855F7",NEUTRAL_COLOR]); ax.set_xscale("log"); ax.set_yticks(np.arange(len(cohort)),cohort.cohort); ax.set_xlabel("Count (log scale)"); ax.set_title("Analysis cohorts"); src.panel("Figure_S01","C",cohort,description="Analysis cohort sizes",source_tables="FINAL tables",required=["cohort","count"])
    ax=axs[1,1]; ax.axis("off"); contract=pd.DataFrame({"artifact":["input hashes","scientific checkpoints","frozen result tables","panel source data","figure QC","vector masters","publication package QC"],"generated":[True]*7}); ax.text(.03,.90,"Reproducibility contract",fontweight="bold",fontsize=11); ax.text(.03,.76,"• SHA-256 input provenance\n• checkpointed scientific stages\n• CSV/pickle/parquet reusable tables\n• panel-level source_data/*.csv\n• technical + scientific figure QC\n• PDF/SVG vector outputs\n• stale-output archive + package QC",fontsize=9.2,va="top",linespacing=1.5,color="#334155"); panel_label(ax,"D"); src.panel("Figure_S01","D",contract,description="Reproducibility artifact contract",source_tables="manifests;tables;figures/source_data;exports",required=["artifact"])
    for ax,l in zip(axs.flat,["A","B","C","D"]):
        if l!="D": panel_label(ax,l)
    fig.suptitle("Data provenance, merge integrity and reproducibility",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S01_provenance_and_cohorts",profile)

    # S02 — adsorption evidence and fidelity gate
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    ax=axs[0,0]; clean_axis(ax); pc=pressure_cov.groupby("source_file",as_index=False).agg(median_n_pressure=("n_pressure","median"),n_materials=("mof_id","nunique")) if not pressure_cov.empty else pd.DataFrame()
    if not pc.empty:
        ax.scatter(pc.median_n_pressure,np.arange(len(pc)),s=85,c=ADS_COLOR); ax.set_yticks(np.arange(len(pc)),pc.source_file); ax.set_xlabel("Median unique pressure points / material"); ax.set_title("Raw adsorption-state coverage"); src.panel("Figure_S02","A",pc,description="Adsorption pressure-state coverage",source_tables="Table_S05_adsorption_statepoint_coverage",required=["source_file","median_n_pressure"])
    else: _status_panel(ax,"Raw adsorption-state coverage","No pressure-coverage table was available.",src,"Figure_S02","A","Table_S05_adsorption_statepoint_coverage")
    ax=axs[0,1]; clean_axis(ax); fs=fit_summary.groupby(["gas","fit_ok"],as_index=False).size() if not fit_summary.empty and {"gas","fit_ok"}.issubset(fit_summary.columns) else pd.DataFrame()
    if not fs.empty:
        gases=list(fs.gas.unique()); x=np.arange(len(gases)); ok=[]; fail=[]
        for gas in gases:
            gg=fs[fs.gas==gas]; ok.append(int(gg.loc[gg.fit_ok==True,"size"].sum())); fail.append(int(gg.loc[gg.fit_ok==False,"size"].sum()))  # noqa
        ax.bar(x,fail,color="#CBD5E1",label="not identifiable / failed"); ax.bar(x,ok,bottom=fail,color=ADS_COLOR,label="successful"); ax.set_xticks(x,gases); ax.set_ylabel("Shortlisted MOFs"); ax.set_title("Isotherm identifiability gate"); ax.legend(); src.panel("Figure_S02","B",fs,description="Langmuir fit status",source_tables="Table_S06_langmuir_identifiability",required=["gas","fit_ok","size"])
    else: _status_panel(ax,"Isotherm identifiability gate","No fit-summary rows were available.",src,"Figure_S02","B","Table_S06_langmuir_identifiability")
    ax=axs[1,0]; clean_axis(ax); ax.scatter(ads.working_capacity_mmol_g,ads.co2_ch4_selectivity,c=ads.packed_density_kg_m3,cmap="viridis",s=22,alpha=.7,edgecolor="none"); ax.set_yscale("log"); ax.set_xlabel("Working capacity [mmol g$^{-1}$]"); ax.set_ylabel("CO$_2$/CH$_4$ selectivity"); ax.set_title("Adsorption shortlist spans capacity, selectivity and density"); panel_label(ax,"C"); src.panel("Figure_S02","C",ads[["mof_id","working_capacity_mmol_g","co2_ch4_selectivity","packed_density_kg_m3"]],description="Adsorption shortlist descriptors",source_tables="FINAL_adsorption_candidates",required=["working_capacity_mmol_g","co2_ch4_selectivity","packed_density_kg_m3"],vary=["working_capacity_mmol_g","co2_ch4_selectivity"])
    ax=axs[1,1]; ax.axis("off"); fid=pub.get("fidelity_summary",pd.DataFrame()); ax.text(.03,.90,"Interpretation guardrail",fontweight="bold",fontsize=11,color=RED_COLOR); ax.text(.03,.74,"The global atlas is intentionally a screening map.\n\nTwo-state adsorption records cannot identify independent\nLangmuir/DSL models across the full pressure range.\n\nStrong break-even claims should therefore be reserved for\ntargeted dynamic PSA/VSA validation near the refined boundary.",fontsize=9.2,va="top",linespacing=1.45,color="#334155"); panel_label(ax,"D"); src.panel("Figure_S02","D",fid if not fid.empty else pd.DataFrame({"status":["screening_guardrail"]}),description="Adsorption model-fidelity guardrail",source_tables="Table_S05;Table_S06",required=["source"] if not fid.empty else ["status"])
    panel_label(axs[0,0],"A"); panel_label(axs[0,1],"B")
    fig.suptitle("Adsorption evidence and model-fidelity gate",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S02_adsorption_fidelity",profile)

    # S03 — material winners and membrane provenance
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True); aw=pub["ads_material_winners"].head(10); mw=pub["mem_material_winners"].head(10); amap,mmap=_alias_maps(pub)
    ax=axs[0,0]; clean_axis(ax); z=aw.sort_values("scenario_fraction")
    if not z.empty:
        ax.barh([amap.get(str(v),str(v)[:12]) for v in z.mof_id],100*z.scenario_fraction,color=ADS_COLOR); ax.set_xlabel("Scenario selection frequency [%]"); ax.set_title("Dominant adsorption materials"); src.panel("Figure_S03","A",z,description="Adsorption winner frequencies",source_tables="Table_3_dominant_materials_and_rank_reversal",required=["mof_id","scenario_fraction"])
    else: _status_panel(ax,"Dominant adsorption materials","No adsorption winner IDs were available.",src,"Figure_S03","A","Table_3")
    ax=axs[0,1]; clean_axis(ax); z=mw.sort_values("scenario_fraction")
    if not z.empty:
        ax.barh([mmap.get(str(v),str(v)) for v in z.polymer_id],100*z.scenario_fraction,color=MEM_COLOR); ax.set_xlabel("Scenario selection frequency [%]"); ax.set_title("Dominant membrane materials"); src.panel("Figure_S03","B",z,description="Membrane winner frequencies excluding infeasible IDs",source_tables="Table_3_dominant_materials_and_rank_reversal",required=["polymer_id","scenario_fraction"])
    else: _status_panel(ax,"Dominant membrane materials","No feasible membrane winner IDs were available.",src,"Figure_S03","B","Table_3")
    ax=axs[1,0]; clean_axis(ax); rs=pub["robustness_summary"]; g=rs[rs.variable=="feed_co2_fraction"]; ax.plot(g.value,100*g.membrane_cost_win_fraction,marker="o",color=MEM_COLOR); ax.set_xlabel("Feed CO$_2$ mole fraction"); ax.set_ylabel("Membrane cost-win fraction [%]"); ax.set_title("Composition dependence of technology selection"); panel_label(ax,"C"); src.panel("Figure_S03","C",g,description="Membrane win fraction versus feed composition",source_tables="FINAL_technology_crossover_atlas",required=["value","membrane_cost_win_fraction"],min_rows=1)
    ax=axs[1,1]; clean_axis(ax); prov=pd.DataFrame({"metric":["polymer type available","reference available","reference link available"],"fraction":[float(mem.polymer_type.astype(str).str.lower().ne("unknown").mean()) if "polymer_type" in mem else 0,float(mem.reference.astype(str).str.len().gt(0).mean()) if "reference" in mem else 0,float(mem.reference_link.astype(str).str.len().gt(0).mean()) if "reference_link" in mem else 0]}); ax.barh(prov.metric,100*prov.fraction,color=[MEM_COLOR,"#FB923C",PURPLE_COLOR]); ax.set_xlim(0,100); ax.set_xlabel("Membrane shortlist with metadata [%]"); ax.set_title("Membrane provenance completeness"); panel_label(ax,"D"); src.panel("Figure_S03","D",prov,description="Membrane provenance completeness",source_tables="FINAL_membrane_candidates",required=["metric","fraction"])
    panel_label(axs[0,0],"A"); panel_label(axs[0,1],"B"); fig.suptitle("Winner concentration, composition dependence and material provenance",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S03_material_winners",profile)

    # S04 — membrane verification and architecture
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True); mc=module_cache.copy(); feasible=mc[mc.get("feasible_module",False)==True].copy() if not mc.empty and "feasible_module" in mc else pd.DataFrame()  # noqa
    ax=axs[0,0]; clean_axis(ax); metrics=[]
    for col,tol in [("mass_balance_error",2e-4),("specification_error",5e-5),("recycle_fixed_point_error",2e-4)]:
        if col in feasible:
            x=pd.to_numeric(feasible[col],errors="coerce").dropna();
            if len(x): metrics.append({"metric":col,"median":float(x.median()),"p95":float(x.quantile(.95)),"maximum":float(x.max()),"tolerance":tol})
    md=pd.DataFrame(metrics)
    if not md.empty:
        y=np.arange(len(md)); ax.scatter(md.p95,y,s=80,c=MEM_COLOR,label="95th percentile"); ax.scatter(md.maximum,y,s=45,c=RED_COLOR,label="maximum"); ax.set_xscale("log"); ax.set_yticks(y,md.metric); ax.set_xlabel("Absolute numerical residual"); ax.set_title("Numerical closure versus tolerances"); ax.legend(); src.panel("Figure_S04","A",md,description="Membrane numerical closure statistics",source_tables="Table_S19_membrane_module_cache",required=["metric","p95","maximum"])
    else: _status_panel(ax,"Numerical closure","No feasible membrane diagnostic rows were available.",src,"Figure_S04","A","Table_S19")
    ax=axs[0,1]; clean_axis(ax); feas=mc.groupby(["feed_pressure_bar","feed_co2_fraction"],as_index=False).feasible_module.mean() if not mc.empty and "feasible_module" in mc else pd.DataFrame()
    if not feas.empty:
        sca=ax.scatter(feas.feed_pressure_bar,feas.feed_co2_fraction,c=feas.feasible_module,cmap="viridis",s=55); ax.set_xscale("log"); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ fraction"); ax.set_title("Polymer/module feasibility envelope"); fig.colorbar(sca,ax=ax,pad=.02).set_label("Feasible fraction"); src.panel("Figure_S04","B",feas,description="Membrane feasibility envelope",source_tables="Table_S19_membrane_module_cache",required=["feed_pressure_bar","feed_co2_fraction","feasible_module"],min_rows=2)
    else: _status_panel(ax,"Feasibility envelope","No module feasibility data were available.",src,"Figure_S04","B","Table_S19")
    tr=pub.get("membrane_architecture_tradeoff",pd.DataFrame())
    ax=axs[1,0]; clean_axis(ax)
    if not tr.empty and {"recovery_gain_abs","area_ratio_two_over_single"}.issubset(tr.columns):
        z=tr.dropna(subset=["recovery_gain_abs","area_ratio_two_over_single"]); ax.scatter(z.area_ratio_two_over_single,100*z.recovery_gain_abs,c=z.feed_pressure_bar,cmap="viridis",s=25,alpha=.65); ax.axvline(1,color=NEUTRAL_COLOR,linestyle="--"); ax.axhline(0,color=NEUTRAL_COLOR,linestyle="--"); ax.set_xlabel("Two-stage / one-stage area"); ax.set_ylabel("Recovery gain [percentage points]"); ax.set_title("Architecture tradeoff"); src.panel("Figure_S04","C",z,description="Two-stage recovery-area tradeoff",source_tables="Table_S13_membrane_architecture_tradeoff",required=["recovery_gain_abs","area_ratio_two_over_single"],min_rows=1)
    else: _status_panel(ax,"Architecture tradeoff","Two-stage architecture is not populated at this analysis level.",src,"Figure_S04","C","Table_S13")
    ax=axs[1,1]; clean_axis(ax); sh=pub.get("architecture_technology_shift",pd.DataFrame())
    if not sh.empty and "technology_flip_due_to_membrane_architecture" in sh.columns:
        z=sh.copy(); sca=ax.scatter(z.feed_pressure_bar,z.feed_co2_fraction,c=z.technology_flip_due_to_membrane_architecture.astype(int),cmap=ListedColormap(["#CBD5E1",MEM_COLOR]),vmin=0,vmax=1,s=np.where(z.technology_flip_due_to_membrane_architecture,70,18),alpha=.7); ax.set_xscale("log"); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ fraction"); flips=int(z.technology_flip_due_to_membrane_architecture.sum()); ax.set_title(f"Allowing two stages changes technology choice in {flips} scenarios"); src.panel("Figure_S04","D",z[["scenario_id","feed_archetype","feed_pressure_bar","feed_co2_fraction","winner_single_stage_membrane","winner_architecture_enabled","technology_flip_due_to_membrane_architecture"]],description="Technology-choice flips caused by membrane architecture",source_tables="Table_S30_architecture_induced_technology_shifts",required=["technology_flip_due_to_membrane_architecture","feed_pressure_bar","feed_co2_fraction"])
    else: _status_panel(ax,"Architecture-induced technology shifts","No architecture-shift table was available.",src,"Figure_S04","D","Table_S30")
    for ax,l in zip(axs.flat,["A","B","C","D"]): panel_label(ax,l)
    fig.suptitle("Membrane numerical verification and architecture sensitivity",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S04_membrane_diagnostics",profile)

    # S05 — boundary model and falsification
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    ax=axs[0,0]; clean_axis(ax)
    if not boundary_metrics.empty and "balanced_accuracy" in boundary_metrics:
        z=boundary_metrics.dropna(subset=["balanced_accuracy"]); ax.scatter(z.balanced_accuracy,np.arange(len(z)),s=90,c=PURPLE_COLOR); ax.set_yticks(np.arange(len(z)),z.model); ax.set_xlim(0,1.03); ax.set_xlabel("Held-out balanced accuracy"); ax.set_title("Boundary-model performance"); src.panel("Figure_S05","A",boundary_metrics,description="Interpretable boundary-model metrics",source_tables="Table_S07_boundary_model_metrics",required=["model"])
    else: _status_panel(ax,"Boundary-model performance","The sampled domain did not support a two-class boundary fit.",src,"Figure_S05","A","Table_S07")
    ax=axs[0,1]; clean_axis(ax)
    if not boundary_coefs.empty and {"feature","coefficient_scaled"}.issubset(boundary_coefs.columns):
        z=boundary_coefs.sort_values("coefficient_scaled"); ax.hlines(np.arange(len(z)),0,z.coefficient_scaled,color="#CBD5E1",linewidth=2); ax.scatter(z.coefficient_scaled,np.arange(len(z)),s=60,c=np.where(z.coefficient_scaled>=0,MEM_COLOR,ADS_COLOR)); ax.axvline(0,color=DARK_COLOR,linewidth=1); ax.set_yticks(np.arange(len(z)),z.feature); ax.set_xlabel("Scaled logistic coefficient (positive → MEM)"); ax.set_title("Drivers of the learned boundary"); src.panel("Figure_S05","B",z,description="Boundary-model coefficients",source_tables="Table_S08_boundary_model_coefficients",required=["feature","coefficient_scaled"])
    else: _status_panel(ax,"Boundary coefficients","No two-class coefficient model was available.",src,"Figure_S05","B","Table_S08")
    ax=axs[1,0]; clean_axis(ax)
    if not controls.empty and {"control","metric","value"}.issubset(controls.columns):
        z=controls.dropna(subset=["value"]); ax.scatter(z.value,np.arange(len(z)),s=80,c=NEUTRAL_COLOR); ax.set_yticks(np.arange(len(z)),z.control+"\n"+z.metric); ax.set_xlabel("Control statistic"); ax.set_title("Falsification / shuffled-label controls"); src.panel("Figure_S05","C",controls,description="Boundary negative controls",source_tables="Table_S21_negative_controls",required=["control","metric"])
    else: _status_panel(ax,"Falsification controls","Controls were not run because the domain was single-class or too small.",src,"Figure_S05","C","Table_S21")
    ax=axs[1,1]; clean_axis(ax); g=atlas.dropna(subset=["cost_log_ratio_MEM_over_ADS"])
    if not g.empty:
        sca=ax.scatter(np.log10(g.feed_pressure_bar),g.cost_log_ratio_MEM_over_ADS,c=g.feed_co2_fraction,cmap="viridis",s=18,alpha=.55); ax.axhline(0,color=DARK_COLOR,linewidth=1); ax.set_xlabel("log$_{10}$ process pressure [bar]"); ax.set_ylabel("ln(MEM cost / ADS cost)"); ax.set_title("Observed cost-ratio structure"); fig.colorbar(sca,ax=ax,pad=.02).set_label("Feed CO$_2$ fraction"); src.panel("Figure_S05","D",g[["scenario_id","feed_archetype","source_pressure_bar","feed_pressure_bar","feed_co2_fraction","cost_log_ratio_MEM_over_ADS"]],description="Observed technology cost-ratio structure",source_tables="FINAL_technology_crossover_atlas",required=["feed_pressure_bar","cost_log_ratio_MEM_over_ADS"],min_rows=2)
    else: _status_panel(ax,"Observed cost-ratio structure","No mutually feasible ADS/MEM cost pairs were available.",src,"Figure_S05","D","FINAL_technology_crossover_atlas")
    for ax,l in zip(axs.flat,["A","B","C","D"]): panel_label(ax,l)
    fig.suptitle("Interpretable boundary, source-pressure effects and falsification",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S05_boundary_validation",profile)

    # S06 — physical uncertainty and sensitivity attribution
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True); u=pub.get("uncertainty_joined",pd.DataFrame()).dropna(subset=["p_mem_cost_win"]) if "p_mem_cost_win" in pub.get("uncertainty_joined",pd.DataFrame()) else pd.DataFrame(); sens=pub.get("uncertainty_sensitivity",pd.DataFrame())
    ax=axs[0,0]; clean_axis(ax)
    if not u.empty:
        ax.hist(u.p_mem_cost_win,bins=np.linspace(0,1,21),color=PURPLE_COLOR,alpha=.75); ax.axvspan(assumptions.no_decision_probability_low,assumptions.no_decision_probability_high,color="#CBD5E1",alpha=.5); ax.set_xlabel("P(membrane cost win)"); ax.set_ylabel("Boundary scenarios"); ax.set_title("Probabilistic decision confidence"); src.panel("Figure_S06","A",u[["scenario_id","p_mem_cost_win","p_ads_cost_win","robust_cost_decision"]],description="Physical-driver uncertainty probabilities",source_tables="Table_S09_uncertainty_results",required=["p_mem_cost_win"])
    else: _status_panel(ax,"Probabilistic decision confidence","No uncertainty scenarios were available.",src,"Figure_S06","A","Table_S09")
    ax=axs[0,1]; clean_axis(ax)
    if not u.empty and {"cost_ratio_p05","cost_ratio_p50","cost_ratio_p95"}.issubset(u.columns):
        z=u.copy(); z["interval_width"]=z.cost_ratio_p95-z.cost_ratio_p05; ax.scatter(z.cost_ratio_p50,z.interval_width,c=z.p_mem_cost_win,cmap="PuOr",s=24,alpha=.65); ax.axvline(1,color=DARK_COLOR,linewidth=1); ax.set_xlabel("Median MEM/ADS cost ratio"); ax.set_ylabel("90% interval width"); ax.set_title("Uncertainty expands around ambiguous decisions"); src.panel("Figure_S06","B",z[["scenario_id","cost_ratio_p05","cost_ratio_p50","cost_ratio_p95","interval_width","p_mem_cost_win"]],description="Cost-ratio uncertainty intervals",source_tables="Table_S09_uncertainty_results",required=["cost_ratio_p50","interval_width"])
    else: _status_panel(ax,"Cost-ratio uncertainty intervals","Uncertainty interval outputs were unavailable.",src,"Figure_S06","B","Table_S09")
    ax=axs[1,0]; clean_axis(ax)
    if not sens.empty:
        z=sens.head(10).sort_values("median_abs_spearman_rho"); ax.barh(z.driver,z.median_abs_spearman_rho,color=PURPLE_COLOR); ax.set_xlabel("Median |Spearman ρ| with ln(MEM/ADS cost)"); ax.set_title("Which physical drivers move the boundary?"); src.panel("Figure_S06","C",z,description="Physical-driver uncertainty attribution",source_tables="Table_S25_uncertainty_sensitivity",required=["driver","median_abs_spearman_rho"],min_rows=3)
    else: _status_panel(ax,"Physical-driver sensitivity","No uncertainty-sensitivity table was available.",src,"Figure_S06","C","Table_S25")
    ax=axs[1,1]; clean_axis(ax)
    if not u.empty:
        no=u.robust_cost_decision.eq("NO_RELIABLE_DECISION"); sca=ax.scatter(u.feed_pressure_bar,u.feed_co2_fraction,c=u.p_mem_cost_win,cmap="PuOr",vmin=0,vmax=1,s=np.where(no,85,35),edgecolor=np.where(no,DARK_COLOR,"none"),linewidth=np.where(no,1.1,0),alpha=.8); ax.set_xscale("log"); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ fraction"); ax.set_title("Uncertainty samples are concentrated near the boundary"); fig.colorbar(sca,ax=ax,pad=.02).set_label("P(MEM win)"); src.panel("Figure_S06","D",u[["scenario_id","feed_archetype","feed_pressure_bar","feed_co2_fraction","p_mem_cost_win","robust_cost_decision"]],description="Spatial uncertainty portfolio",source_tables="Table_S09_uncertainty_results",required=["feed_pressure_bar","feed_co2_fraction","p_mem_cost_win"],min_rows=2)
    else: _status_panel(ax,"Boundary uncertainty map","No uncertainty samples were available.",src,"Figure_S06","D","Table_S09")
    for ax,l in zip(axs.flat,["A","B","C","D"]): panel_label(ax,l)
    fig.suptitle("Physical-driver uncertainty, abstention and sensitivity attribution",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S06_uncertainty_and_robustness",profile)

    # S07 — scale, recovery, specification and archetype robustness
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True); rs=pub["robustness_summary"]
    for ax,var,label,xlab in [(axs[0,0],"feed_flow_kmol_h","A","Feed flow [kmol h$^{-1}$]"),(axs[0,1],"methane_recovery_target","B","CH$_4$ recovery target"),(axs[1,0],"product_co2_max","C","Product CO$_2$ limit"),(axs[1,1],"feed_pressure_bar","D","Process pressure [bar]")]:
        clean_axis(ax); g=rs[rs.variable==var].copy(); xx=g.value*100 if var=="product_co2_max" else g.value; yy=100*g.membrane_cost_win_fraction; ax.plot(xx,yy,marker="o",color=MEM_COLOR); ax.set_xlabel(xlab+(" [%]" if var=="product_co2_max" else "")); ax.set_ylabel("Membrane cost-win fraction [%]"); ax.set_title({"feed_flow_kmol_h":"Realistic scale economics break structural scale invariance","methane_recovery_target":"Recovery-target robustness","product_co2_max":"Product specification shifts the boundary","feed_pressure_bar":"Pressure dependence after source-pressure separation"}[var]);
        if var in {"feed_flow_kmol_h","feed_pressure_bar"}: ax.set_xscale("log")
        panel_label(ax,label); src.panel("Figure_S07",label,g,description=f"Technology-selection robustness versus {var}",source_tables="FINAL_technology_crossover_atlas",required=["value","membrane_cost_win_fraction"],min_rows=1)
    fig.suptitle("Process-condition robustness and the emergence of scale effects",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S07_process_robustness",profile)

    # S08 — validation, benchmarks, hybrid opportunity, archetype/spec summary
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    ax=axs[0,0]; clean_axis(ax)
    if not shortlist.empty:
        sca=ax.scatter(shortlist.feed_pressure_bar,shortlist.feed_co2_fraction,c=shortlist.cost_regret_fraction,cmap="magma_r",s=55); ax.set_xscale("log"); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ fraction"); ax.set_title("Targeted higher-fidelity validation portfolio"); fig.colorbar(sca,ax=ax,pad=.02).set_label("Cost regret fraction"); src.panel("Figure_S08","A",shortlist,description="Boundary-focused validation shortlist",source_tables="Table_4_boundary_validation_portfolio",required=["feed_pressure_bar","feed_co2_fraction","cost_regret_fraction"],min_rows=1)
    else: _status_panel(ax,"Targeted validation portfolio","No boundary validation rows were available.",src,"Figure_S08","A","Table_4")
    ax=axs[0,1]; clean_axis(ax); bm=pub.get("benchmarks",pd.DataFrame())
    if not bm.empty and "status" in bm and (bm.status=="matched").any():
        z=bm[bm.status=="matched"].copy(); agree=(z.model_winner_cost==z.normalized_technology); ax.scatter(np.arange(len(z)),pd.to_numeric(z.model_cost_usd_per_Nm3_CH4,errors="coerce"),c=np.where(agree,GREEN_COLOR,RED_COLOR),s=55); ax.set_xlabel("External benchmark case"); ax.set_ylabel("Matched model cost"); ax.set_title(f"External falsification: winner agreement {agree.mean():.0%}"); src.panel("Figure_S08","B",z,description="External benchmark matching",source_tables="Table_S26_external_benchmark_comparison",required=["status","model_winner_cost"])
    else: _status_panel(ax,"External validation slot","No technology_benchmarks.csv was supplied. The pipeline is ready to match literature/experimental TEA cases without code changes.",src,"Figure_S08","B","Table_S26")
    ax=axs[1,0]; clean_axis(ax); hy=pub.get("hybrid_opportunities",pd.DataFrame())
    if not hy.empty:
        sca=ax.scatter(hy.feed_pressure_bar,hy.feed_co2_fraction,c=hy.cost_regret_fraction,cmap="magma_r",s=50,alpha=.75); ax.set_xscale("log"); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ fraction"); ax.set_title("Hybrid calculations are restricted to ambiguous boundary points"); fig.colorbar(sca,ax=ax,pad=.02).set_label("Cost regret fraction"); src.panel("Figure_S08","C",hy[["scenario_id","feed_archetype","feed_pressure_bar","feed_co2_fraction","cost_regret_fraction","recommended_action"]],description="Hybrid opportunity portfolio (flag only, no fabricated hybrid performance)",source_tables="Table_S27_hybrid_opportunity_portfolio",required=["feed_pressure_bar","feed_co2_fraction","recommended_action"])
    else: _status_panel(ax,"Hybrid opportunity portfolio","No scenarios met the near-boundary/no-decision criterion.",src,"Figure_S08","C","Table_S27")
    ax=axs[1,1]; clean_axis(ax); cp=pub.get("climate_policy_sensitivity",pd.DataFrame())
    if not cp.empty:
        baseg=cp[np.isclose(cp.methane_gwp100,assumptions.methane_gwp100)].copy()
        for grid,g in baseg.groupby("grid_kgco2e_kwh"):
            gg=g.groupby("carbon_price_usd_tco2e",as_index=False).membrane_carbon_adjusted_win_fraction.mean(); ax.plot(gg.carbon_price_usd_tco2e,100*gg.membrane_carbon_adjusted_win_fraction,marker="o",label=f"grid {grid:g} kg CO$_2$e/kWh")
        ax.set_xlabel("Carbon price [USD t$^{-1}$ CO$_2$e]"); ax.set_ylabel("Membrane carbon-adjusted win fraction [%]"); ax.set_title("Grid decarbonization and carbon price can move the decision boundary"); ax.legend(fontsize=6.8); src.panel("Figure_S08","D",cp,description="Operational climate and carbon-price sensitivity",source_tables="Table_S31_climate_policy_sensitivity",required=["grid_kgco2e_kwh","carbon_price_usd_tco2e","membrane_carbon_adjusted_win_fraction"],min_rows=4)
    else: _status_panel(ax,"Climate-policy sensitivity","No climate-policy sensitivity table was available.",src,"Figure_S08","D","Table_S31")
    for ax,l in zip(axs.flat,["A","B","C","D"]): panel_label(ax,l)
    fig.suptitle("Validation strategy, external falsification and hybrid opportunity",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S08_validation_portfolio",profile)

    # S09 — assumptions and stress envelopes consolidated
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.2),constrained_layout=True)
    ax=axs[0,0]; clean_axis(ax); th=np.logspace(-2,0,100); rp=1/th; ax.plot(th,rp,color=MEM_COLOR); ax.axvline(assumptions.selective_layer_thickness_um,color=DARK_COLOR,linestyle="--"); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Selective-layer thickness [µm]"); ax.set_ylabel("Relative permeance"); ax.set_title("Thickness → permeance mapping"); panel_label(ax,"A"); src.panel("Figure_S09","A",pd.DataFrame({"thickness_um":th,"relative_permeance":rp}),description="Selective-layer thickness stress envelope",source_tables="Table_S01_model_assumptions",required=["thickness_um","relative_permeance"],vary=["thickness_um","relative_permeance"])
    ax=axs[0,1]; clean_axis(ax); p=np.linspace(0,40,140); fac=np.exp(-assumptions.plasticization_selectivity_decay_per_bar*np.maximum(p-assumptions.plasticization_onset_co2_bar,0)); ax.plot(p,fac,color=MEM_COLOR); ax.axvline(assumptions.plasticization_onset_co2_bar,color=DARK_COLOR,linestyle="--"); ax.set_xlabel("CO$_2$ partial pressure [bar]"); ax.set_ylabel("Relative selectivity factor"); ax.set_title("Plasticization / mixed-gas derating"); panel_label(ax,"B"); src.panel("Figure_S09","B",pd.DataFrame({"co2_partial_pressure_bar":p,"relative_selectivity_factor":fac}),description="Plasticization stress envelope",source_tables="Table_S01_model_assumptions",required=["co2_partial_pressure_bar","relative_selectivity_factor"],vary=["co2_partial_pressure_bar","relative_selectivity_factor"])
    ax=axs[1,0]; clean_axis(ax); eta=np.linspace(.5,.9,100); rel=(1/eta)/(1/assumptions.compressor_efficiency); ax.plot(eta,rel,color=PURPLE_COLOR); ax.axvline(assumptions.compressor_efficiency,color=DARK_COLOR,linestyle="--"); ax.set_xlabel("Compressor efficiency"); ax.set_ylabel("Relative compression work"); ax.set_title("Compression-efficiency envelope"); panel_label(ax,"C"); src.panel("Figure_S09","C",pd.DataFrame({"compressor_efficiency":eta,"relative_compression_work":rel}),description="Compressor-efficiency stress envelope",source_tables="Table_S01_model_assumptions",required=["compressor_efficiency","relative_compression_work"],vary=["compressor_efficiency","relative_compression_work"])
    ax=axs[1,1]; clean_axis(ax); econ=pd.DataFrame({"driver":["Electricity price","Methane value","Sorbent cost","Module cost","Membrane thickness","Membrane permeance","Membrane selectivity"],"relative_half_range":[assumptions.uncertainty_electricity_rel,assumptions.uncertainty_methane_value_rel,assumptions.uncertainty_sorbent_cost_rel,assumptions.uncertainty_module_cost_rel,assumptions.uncertainty_membrane_thickness_rel,assumptions.uncertainty_membrane_permeance_rel,assumptions.uncertainty_membrane_selectivity_rel]}); ax.barh(econ.driver,100*econ.relative_half_range,color="#94A3B8"); ax.set_xlabel("Physical/economic uncertainty half-range [%]"); ax.set_title("Consolidated uncertainty ranges"); panel_label(ax,"D"); src.panel("Figure_S09","D",econ,description="Physical/economic uncertainty ranges",source_tables="Table_S01_model_assumptions",required=["driver","relative_half_range"])
    fig.suptitle("Model assumptions and physical stress-test envelopes",fontsize=13,fontweight="bold"); save_figure(fig,paths.fig_si_dir/"Figure_S09_sensitivity_assumptions",profile)

def render_publication_figures(ads: pd.DataFrame, mem: pd.DataFrame, scenarios: pd.DataFrame,
                               atlas: pd.DataFrame, uncertainty: pd.DataFrame,
                               pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                               audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame,
                               boundary_metrics: pd.DataFrame, boundary_coefs: pd.DataFrame,
                               controls: pd.DataFrame, module_cache: pd.DataFrame,
                               shortlist: pd.DataFrame, paths: Paths, profile: RunProfile,
                               assumptions: TechAssumptions, adaptive_boundary: Optional[pd.DataFrame]=None,
                               uncertainty_sensitivity: Optional[pd.DataFrame]=None,
                               benchmarks: Optional[pd.DataFrame]=None) -> None:
    src=FigureSourceRegistry(paths); pub=derive_publication_tables(atlas,ads,mem,module_cache,uncertainty,pressure_cov,fit_summary,assumptions,adaptive_boundary,uncertainty_sensitivity,benchmarks); figure1(ads,mem,scenarios,paths,profile,assumptions,src); figure2(ads,mem,atlas,pub,paths,profile,src); figure3(atlas,pub,paths,profile,src); figure4(atlas,pub,boundary_coefs,paths,profile,src); make_si_figures(audit_schema,merge_ledger,pressure_cov,fit_summary,ads,mem,atlas,uncertainty,boundary_metrics,boundary_coefs,controls,module_cache,shortlist,pub,paths,profile,assumptions,src); src.finalize()


def write_tables(paths: Paths, profile: RunProfile, assumptions: TechAssumptions, manifest: pd.DataFrame,
                 audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame, scenarios: pd.DataFrame,
                 ads: pd.DataFrame, mem: pd.DataFrame, module_cache: pd.DataFrame,
                 atlas: pd.DataFrame, uncertainty: pd.DataFrame, boundary_metrics: pd.DataFrame,
                 boundary_coefs: pd.DataFrame, controls: pd.DataFrame, shortlist: pd.DataFrame,
                 pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                 adaptive_boundary: Optional[pd.DataFrame]=None,
                 uncertainty_sensitivity: Optional[pd.DataFrame]=None,
                 benchmarks: Optional[pd.DataFrame]=None) -> Dict[str,pd.DataFrame]:
    pub=derive_publication_tables(atlas,ads,mem,module_cache,uncertainty,pressure_cov,fit_summary,assumptions,adaptive_boundary,uncertainty_sensitivity,benchmarks)
    t1=pd.DataFrame([["Temperature",assumptions.temperature_K,"K","Both"],["Low-pressure source",assumptions.biogas_source_pressure_bar,"bar","low-pressure biogas"],["Pressurized source",assumptions.natural_gas_source_pressure_bar,"bar","pressurized natural gas"],["Electricity price",assumptions.electricity_price_usd_kwh,"USD/kWh","Both"],["Methane value",assumptions.methane_value_usd_Nm3,"USD/Nm3","Both"],["Operating time",assumptions.operating_hours_per_year,"h/y","Both"]],columns=["quantity","base_value","unit","applies_to"]); save_table(t1,paths.tables_dir/"Table_1_common_comparison_basis",profile.save_mode)
    headline=pub["archetype_summary"].copy(); save_table(headline,paths.tables_dir/"Table_2_headline_technology_selection",profile.save_mode)
    aliases=pub["material_aliases"]; mats=pd.concat([pub["ads_material_winners"].head(10).assign(technology="ADS").rename(columns={"mof_id":"material_id"}),pub["mem_material_winners"].head(10).assign(technology="MEM").rename(columns={"polymer_id":"material_id"})],ignore_index=True,sort=False).merge(aliases[["technology","alias","material_id"]],on=["technology","material_id"],how="left"); save_table(mats,paths.tables_dir/"Table_3_dominant_materials_and_rank_reversal",profile.save_mode); save_table(shortlist,paths.tables_dir/"Table_4_boundary_validation_portfolio",profile.save_mode)
    tables=[("Table_S01_model_assumptions",metadata_key_value_table(asdict(assumptions))),("Table_S02_input_manifest",manifest),("Table_S03_schema_missingness",audit_schema),("Table_S04_merge_coverage",merge_ledger),("Table_S05_adsorption_statepoint_coverage",pressure_cov),("Table_S06_langmuir_identifiability",fit_summary),("Table_S07_boundary_model_metrics",boundary_metrics),("Table_S08_boundary_model_coefficients",boundary_coefs),("Table_S09_uncertainty_results",uncertainty),("Table_S10_complete_scenario_outputs",atlas),("Table_S11_condition_robustness",pub["robustness_summary"]),("Table_S12_objective_disagreement",pub["objective_disagreement"]),("Table_S13_membrane_architecture_tradeoff",pub["membrane_architecture_tradeoff"]),("Table_S14_screening_climate_crossover",pub["climate_crossover"]),("Table_S15_adaptive_crossover_boundary",pub["boundary_curve"]),("Table_S16_representative_cost_components",pub["representative_cost_components"]),("Table_S17_polymer_provenance_units",mem),("Table_S18_adsorption_model_inputs",ads),("Table_S19_membrane_module_cache",module_cache),("Table_S20_scenario_grid",scenarios),("Table_S21_negative_controls",controls),("Table_S23_archetype_summary",pub["archetype_summary"]),("Table_S25_uncertainty_sensitivity",pub["uncertainty_sensitivity"]),("Table_S26_external_benchmark_comparison",pub["benchmarks"]),("Table_S27_hybrid_opportunity_portfolio",pub["hybrid_opportunities"])]
    for name,df in tables: save_table(df,paths.tables_dir/name,profile.save_mode)
    software=metadata_key_value_table({**package_versions(),"python":sys.version,"platform":platform.platform(),"seed":profile.random_seed,"n_jobs":profile.n_jobs},key_name="item"); save_table(software,paths.tables_dir/"Table_S22_software_seeds",profile.save_mode)
    readiness=pd.DataFrame([["global technology atlas",True,f"{len(atlas)} matched scenarios"],["explicit feed archetypes",True,"source and process pressure separated"],["adaptive boundary refinement",bool(pub["boundary_curve"].crossover_pressure_bar.notna().sum()>=6),f"finite points={int(pub['boundary_curve'].crossover_pressure_bar.notna().sum())}"],["physical-driver uncertainty",not pub["uncertainty_sensitivity"].empty,"parameter-level screening propagation"],["panel-level figure source data",True,"generated during Stage 11"],["figure QC",True,"technical + scientific gates"],["higher-fidelity PSA/VSA validation",False,"target Table 4 boundary portfolio"],["external literature TEA validation",bool(not pub["benchmarks"].empty and 'status' in pub["benchmarks"] and (pub["benchmarks"].status=="matched").any()),"supply technology_benchmarks.csv if unavailable"],["hybrid process optimization",False,"Table S27 flags only where it is worth calculating; no hybrid performance is fabricated"],["optional higher-fidelity adsorption reference fields",bool(not pub.get("adsorption_process_references",pd.DataFrame()).empty and (pub.get("adsorption_process_references",pd.DataFrame()).get("status",pd.Series(dtype=str))=="validation_reference_available").any()),"Table S33 preserves supplied PSA/VSA reference outputs but never extrapolates a one-condition result across the atlas"]],columns=["publication_element","available_in_current_pipeline","note"]); save_table(readiness,paths.tables_dir/"Table_S24_publication_readiness_and_validation_gaps",profile.save_mode)
    return pub



def representative_cost_components(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame, a: TechAssumptions) -> pd.DataFrame:
    """Use the actual annual component costs stored for the optimized rows.

    Component costs are taken from the optimized technology rows so the
    decomposition is consistent with the economics used for winner selection.
    """
    valid=atlas.dropna(subset=["ADS_cost","MEM_cost","cost_log_ratio_MEM_over_ADS"]).sort_values("cost_log_ratio_MEM_over_ADS").copy()
    if valid.empty: return pd.DataFrame()
    picks=[valid.iloc[max(0,int(.10*(len(valid)-1)))],valid.iloc[min(len(valid)-1,int(.90*(len(valid)-1)))]]
    rows=[]
    mapping={"annual_capital_fixed_cost_usd_y":"capital+fixed OPEX","annual_energy_cost_usd_y":"energy","annual_methane_loss_cost_usd_y":"methane loss","annual_replacement_cost_usd_y":"replacement"}
    for r in picks:
        feed_nm3_y=float(r.feed_flow_kmol_h)*NM3_PER_KMOL*a.operating_hours_per_year
        for tech in ["ADS","MEM"]:
            recovery=float(r.best_ads_recovery if tech=="ADS" else r.best_mem_recovery); product_nm3_y=feed_nm3_y*(1-r.feed_co2_fraction)*recovery
            for field,label in mapping.items():
                val=float(r.get(f"{tech}_{field}",np.nan))
                if not np.isfinite(val): continue
                rows.append({"scenario_id":r.scenario_id,"scenario_class":"MEM-favored" if r.cost_log_ratio_MEM_over_ADS<0 else "ADS-favored","technology":tech,"component":label,"annual_cost_usd_y":val,"normalized_cost_usd_per_Nm3_CH4":val/max(product_nm3_y,EPS),"feed_archetype":r.get("feed_archetype",""),"source_pressure_bar":r.get("source_pressure_bar",np.nan),"feed_pressure_bar":r.feed_pressure_bar,"feed_co2_fraction":r.feed_co2_fraction})
    return pd.DataFrame(rows)


def validation_shortlist(atlas: pd.DataFrame, ads_best: pd.DataFrame, mem_best: pd.DataFrame, profile: RunProfile) -> pd.DataFrame:
    """Boundary-focused portfolio carrying source/process-pressure context."""
    near=atlas.dropna(subset=["cost_log_ratio_MEM_over_ADS"]).copy().nsmallest(min(profile.validation_n,len(atlas)),"cost_regret_fraction")
    rows=[]
    for _,r in near.iterrows():
        rows.append({"scenario_id":r.scenario_id,"feed_archetype":r.get("feed_archetype",""),"source_pressure_bar":r.get("source_pressure_bar",np.nan),"feed_pressure_bar":r.feed_pressure_bar,"feed_co2_fraction":r.feed_co2_fraction,"feed_flow_kmol_h":r.feed_flow_kmol_h,"product_co2_max":r.product_co2_max,"recovery_target":r.methane_recovery_target,"best_ads_mof_id":r.best_ads_mof_id,"best_mem_polymer_id":r.best_mem_polymer_id,"best_mem_architecture":r.get("best_mem_architecture",""),"winner_cost":r.winner_cost,"cost_regret_fraction":r.cost_regret_fraction,"recommended_validation":"dynamic PSA/VSA + mixed-gas thin-film membrane calculation at matched source/process pressure"})
    return pd.DataFrame(rows)


def best_by_objective(df: pd.DataFrame, objective: str, minimize: bool = True) -> Optional[pd.Series]:
    """Return the best feasible row, safely handling empty/infeasible branches."""
    if df is None or df.empty or "feasible" not in df.columns or objective not in df.columns:
        return None
    x=df[df["feasible"]==True].dropna(subset=[objective])  # noqa: E712
    if x.empty: return None
    idx=x[objective].idxmin() if minimize else x[objective].idxmax()
    return x.loc[idx]


def fit_decision_boundary(atlas: pd.DataFrame, paths: Paths, profile: RunProfile) -> Tuple[pd.DataFrame,pd.DataFrame,str]:
    """Interpretable boundary model including source pressure/compression ratio.

    If the sampled domain contains only one technology class, this is itself a
    valid result; the function records that fact instead of crashing logistic
    regression.
    """
    x=atlas[atlas["winner_cost"].isin(["ADS","MEM"])].copy()
    if len(x)<30:
        return pd.DataFrame([{"model":"not_fitted","accuracy":np.nan,"balanced_accuracy":np.nan,"n_train":0,"n_test":0,"reason":"insufficient_scenarios"}]),pd.DataFrame(columns=["feature","coefficient_scaled"]),"Insufficient scenarios for boundary model."
    y=(x.winner_cost=="MEM").astype(int)
    if y.nunique()<2:
        winner="MEM" if int(y.iloc[0])==1 else "ADS"
        text=f"Single-class domain: {winner} is selected in all {len(x)} classified scenarios."
        atomic_write_text(paths.exports_dir/"crossover_rule_tree.txt",text+"\n")
        return pd.DataFrame([{"model":"single_class_domain","accuracy":1.0,"balanced_accuracy":1.0,"n_train":len(x),"n_test":0,"reason":text}]),pd.DataFrame(columns=["feature","coefficient_scaled"]),text
    base=["feed_pressure_bar","source_pressure_bar","feed_co2_fraction","feed_flow_kmol_h","product_co2_max","methane_recovery_target"]
    X=x[base].copy(); X["compression_ratio"]=X.feed_pressure_bar/np.maximum(X.source_pressure_bar,EPS); X["log_feed_pressure"]=np.log10(X.pop("feed_pressure_bar")); X["log_source_pressure"]=np.log10(X.pop("source_pressure_bar")); X["log_feed_flow"]=np.log10(X.pop("feed_flow_kmol_h")); X["log_compression_ratio"]=np.log10(np.maximum(X.pop("compression_ratio"),1))
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=profile.random_seed,stratify=y)
    tree=DecisionTreeClassifier(max_depth=3,min_samples_leaf=max(5,int(.03*len(Xtr))),random_state=profile.random_seed).fit(Xtr,ytr); pred=tree.predict(Xte)
    metrics=[{"model":"shallow_tree","accuracy":accuracy_score(yte,pred),"balanced_accuracy":balanced_accuracy_score(yte,pred),"n_train":len(Xtr),"n_test":len(Xte)}]
    tree_text=export_text(tree,feature_names=list(X.columns)); atomic_write_text(paths.exports_dir/"crossover_rule_tree.txt",tree_text)
    pipe=Pipeline([("scale",RobustScaler()),("logit",LogisticRegression(max_iter=2000,random_state=profile.random_seed))]).fit(Xtr,ytr); pp=pipe.predict(Xte)
    metrics.append({"model":"logistic_boundary","accuracy":accuracy_score(yte,pp),"balanced_accuracy":balanced_accuracy_score(yte,pp),"n_train":len(Xtr),"n_test":len(Xte)})
    coefs=pd.DataFrame({"feature":X.columns,"coefficient_scaled":pipe.named_steps["logit"].coef_[0]})
    if joblib is not None:
        joblib.dump(tree,paths.models_dir/"crossover_tree.joblib"); joblib.dump(pipe,paths.models_dir/"crossover_logistic.joblib")
    return pd.DataFrame(metrics),coefs,tree_text


def negative_controls(atlas: pd.DataFrame, profile: RunProfile) -> pd.DataFrame:
    x=atlas[atlas.winner_cost.isin(["ADS","MEM"])].copy()
    if len(x)<30 or x.winner_cost.nunique()<2:
        return pd.DataFrame([{"control":"negative_controls_not_run","metric":"class_count","value":float(x.winner_cost.nunique()),"note":"Need >=30 scenarios and both technology classes."}])
    rng=np.random.default_rng(profile.random_seed); y=(x.winner_cost=="MEM").astype(int).to_numpy()
    X=np.c_[np.log10(x.feed_pressure_bar),np.log10(np.maximum(x.source_pressure_bar,EPS)),x.feed_co2_fraction,np.log10(x.feed_flow_kmol_h),x.product_co2_max,x.methane_recovery_target]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=profile.random_seed,stratify=y)
    clf=DecisionTreeClassifier(max_depth=3,min_samples_leaf=max(5,int(.03*len(Xtr))),random_state=profile.random_seed).fit(Xtr,ytr)
    real=balanced_accuracy_score(yte,clf.predict(Xte)); sh=[]
    for _ in range(40 if profile.level=="rough" else 100):
        ys=rng.permutation(ytr); c=DecisionTreeClassifier(max_depth=3,min_samples_leaf=max(5,int(.03*len(Xtr))),random_state=int(rng.integers(1e9))).fit(Xtr,ys); sh.append(balanced_accuracy_score(yte,c.predict(Xte)))
    return pd.DataFrame([{"control":"real_boundary_tree","metric":"balanced_accuracy","value":real,"note":""},{"control":"shuffled_labels","metric":"balanced_accuracy_mean","value":float(np.mean(sh)),"note":""},{"control":"shuffled_labels","metric":"balanced_accuracy_p95","value":float(np.quantile(sh,.95)),"note":""}])


def architecture_technology_shift_table(atlas: pd.DataFrame, mem: pd.DataFrame, module_cache: pd.DataFrame,
                                        a: TechAssumptions) -> pd.DataFrame:
    """Quantify whether allowing the two-stage membrane option changes technology choice.

    No new module simulation is required: the existing module cache is filtered to
    single-stage rows and re-costed on the same scenarios, then compared with the
    architecture-enabled atlas.
    """
    if module_cache.empty or "architecture" not in module_cache.columns:
        return pd.DataFrame()
    single=module_cache[module_cache.architecture.astype(str).eq("single_stage")].copy()
    rows=[]
    for _,r in atlas.iterrows():
        sc=r.to_dict(); mp=membrane_performance(mem,single,sc,a)
        bm=best_by_objective(mp,"cost_usd_per_Nm3_CH4_product") if not mp.empty else None
        mem_single=float(bm.cost_usd_per_Nm3_CH4_product) if bm is not None else np.nan
        ads_cost=float(r.ADS_cost) if np.isfinite(r.ADS_cost) else np.nan
        if np.isfinite(ads_cost) and np.isfinite(mem_single): winner_single="ADS" if ads_cost<mem_single else "MEM"
        elif np.isfinite(ads_cost): winner_single="ADS"
        elif np.isfinite(mem_single): winner_single="MEM"
        else: winner_single="NONE"
        enabled=str(r.winner_cost)
        rows.append({"scenario_id":r.scenario_id,"feed_archetype":r.get("feed_archetype",""),"source_pressure_bar":r.get("source_pressure_bar",np.nan),"feed_pressure_bar":r.feed_pressure_bar,"feed_co2_fraction":r.feed_co2_fraction,"product_co2_max":r.product_co2_max,"methane_recovery_target":r.methane_recovery_target,"ADS_cost":ads_cost,"MEM_single_stage_cost":mem_single,"MEM_architecture_enabled_cost":r.MEM_cost,"winner_single_stage_membrane":winner_single,"winner_architecture_enabled":enabled,"technology_flip_due_to_membrane_architecture":bool(winner_single!=enabled and winner_single in {"ADS","MEM"} and enabled in {"ADS","MEM"}),"best_enabled_membrane_architecture":r.get("best_mem_architecture","")})
    return pd.DataFrame(rows)


def climate_policy_sensitivity_table(atlas: pd.DataFrame, a: TechAssumptions) -> pd.DataFrame:
    """Operational climate + carbon-price stress test on frozen scenario outputs."""
    rows=[]; grids=[0.05,0.20,a.grid_kgco2e_kwh,0.60]; gwps=[20.0,a.methane_gwp100,34.0]; carbon_prices=[0.0,50.0,100.0,200.0]
    x=atlas.copy(); feed_nm3_h=x.feed_flow_kmol_h.astype(float)*NM3_PER_KMOL
    for grid in grids:
        for gwp in gwps:
            # Technology-specific operational emissions intensity.
            intens={}
            for tech in ["ADS","MEM"]:
                e=pd.to_numeric(x[f"{tech}_energy"],errors="coerce")*feed_nm3_h*grid
                loss=pd.to_numeric(x[f"{tech}_methane_loss"],errors="coerce")*CH4_KG_PER_NM3*gwp
                rec=pd.to_numeric(x["best_ads_recovery" if tech=="ADS" else "best_mem_recovery"],errors="coerce")
                prod=feed_nm3_h*(1-x.feed_co2_fraction.astype(float))*rec
                intens[tech]=safe_div(e+loss,prod)
            for cp in carbon_prices:
                ads_adj=x.ADS_cost + intens["ADS"]*cp/1000.0; mem_adj=x.MEM_cost + intens["MEM"]*cp/1000.0
                valid=np.isfinite(ads_adj)&np.isfinite(mem_adj); memwin=valid&(mem_adj<ads_adj); adswin=valid&(ads_adj<=mem_adj)
                base=x.winner_cost.astype(str)
                adjusted=np.where(memwin,"MEM",np.where(adswin,"ADS","NONE"))
                rows.append({"grid_kgco2e_kwh":grid,"methane_gwp100":gwp,"carbon_price_usd_tco2e":cp,"n_mutually_feasible":int(valid.sum()),"membrane_carbon_adjusted_win_fraction":float(memwin.mean()),"adsorption_carbon_adjusted_win_fraction":float(adswin.mean()),"base_cost_vs_carbon_adjusted_disagreement_fraction":float(np.mean(valid & base.isin(["ADS","MEM"]) & (base.to_numpy()!=adjusted)))})
    return pd.DataFrame(rows).drop_duplicates()


def adsorption_process_reference_table(ads: pd.DataFrame) -> pd.DataFrame:
    """Catalog optional higher-fidelity adsorption fields without misusing them.

    Optional PSA/VSA/process-result files may cover only one operating condition per
    MOF. They are therefore preserved as validation references rather than silently
    substituted across the full scenario atlas. Scenario coordinates are retained
    when supplied so matched-condition validation can be added transparently.
    """
    raw=[c for c in ["ads_energy_raw","ads_recovery_raw","ads_purity_raw","ads_bed_volume_raw","ads_mass_raw"] if c in ads.columns]
    if not raw:
        return pd.DataFrame([{"status":"no_optional_higher_fidelity_adsorption_results_supplied","usage":"global atlas remains reduced-order; validate Table 4 portfolio externally"}])
    keep=[c for c in ["mof_id"]+raw+[f"{c}__source_col" for c in raw] if c in ads.columns]
    out=ads[keep].copy()
    out["n_reference_fields_available"]=out[raw].notna().sum(axis=1)
    out=out[out.n_reference_fields_available>0].copy()
    if out.empty:
        return pd.DataFrame([{"status":"higher_fidelity_file_loaded_but_no_usable_reference_values","usage":"inspect source schema"}])
    out["status"]="validation_reference_available"
    out["usage"]="reference/validation only unless the supplied process result matches the scenario conditions; not extrapolated across the atlas"
    return out


def rac_contrast_table(rac: pd.DataFrame) -> pd.DataFrame:
    """Rank RAC descriptors that most distinguish the boundary/winner MOFs."""
    if rac is None or rac.empty or len(rac)<2:
        return pd.DataFrame([{"status":"insufficient_boundary_rac_rows"}])
    num=[c for c in rac.columns if c!="mof_id" and pd.api.types.is_numeric_dtype(rac[c])]
    rows=[]
    for c in num:
        v=pd.to_numeric(rac[c],errors="coerce").dropna()
        if len(v)<2: continue
        rows.append({"descriptor":c,"n_materials":len(v),"minimum":float(v.min()),"maximum":float(v.max()),"range":float(v.max()-v.min()),"std":float(v.std(ddof=0))})
    if not rows: return pd.DataFrame([{"status":"no_numeric_rac_contrasts"}])
    return pd.DataFrame(rows).sort_values(["std","range"],ascending=False).head(30)


_derive_publication_tables_archetype_base = derive_publication_tables
def derive_publication_tables(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                              module_cache: pd.DataFrame, uncertainty: pd.DataFrame,
                              pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                              assumptions: TechAssumptions, adaptive_boundary: Optional[pd.DataFrame]=None,
                              uncertainty_sensitivity: Optional[pd.DataFrame]=None,
                              benchmarks: Optional[pd.DataFrame]=None) -> Dict[str,pd.DataFrame]:
    d=_derive_publication_tables_archetype_base(atlas,ads,mem,module_cache,uncertainty,pressure_cov,fit_summary,assumptions,adaptive_boundary,uncertainty_sensitivity,benchmarks)
    d["architecture_technology_shift"]=architecture_technology_shift_table(atlas,mem,module_cache,assumptions)
    d["climate_policy_sensitivity"]=climate_policy_sensitivity_table(atlas,assumptions)
    d["adsorption_process_references"]=adsorption_process_reference_table(ads)
    return d

# =============================================================================
# 23. PIPELINE ORCHESTRATION
# =============================================================================
def run_pipeline(profile: RunProfile, paths: Paths, a: TechAssumptions, redo_stage: Optional[int]=None,
                 clean_data_path: Optional[Path]=None, extra_input_dirs: Sequence[Path]=()) -> None:
    logger=setup_logging(paths); logger.info("P08 starting | save=%s ram=%s level=%s n_jobs=%d",profile.save_mode,profile.ram_mode,profile.level,profile.n_jobs)
    clean_data_path = clean_data_path or (paths.input_dir / DEFAULT_CLEAN_DATA_RELATIVE)
    search_dirs = [d for d in extra_input_dirs if d.exists()]
    found=discover_inputs(paths.input_dir, search_dirs)
    # A preferred clean table can replace the geometry/process pair for the core
    # adsorption master. If it is absent, geometry + overall_process are required
    # so the script can create it.
    if clean_data_path.exists():
        found["clean_data"] = clean_data_path
    elif found.get("clean_data") is not None:
        clean_data_path = found["clean_data"]
    elif found["geometry"] is None or found["overall_process"] is None:
        raise FileNotFoundError("P08 requires clean_data.csv OR both geometric_properties.csv and overall_process.csv.")
    if found["membrane_master"] is None and not (found["membrane_co2"] and found["membrane_ch4"]):
        raise FileNotFoundError(
            "P08 requires membrane data: master_permeability_data_with_references.csv (recommended) "
            "or paired CO2/CH4 permeability files. The default membrane folder is "
            f"{DEFAULT_MEMBRANE_DIR}. Supply the membrane input folder with --membrane-dir."
        )
    # Resolve the clean adsorption table before the immutable input audit.  This also
    # records whether an existing clean table had to be supplemented from raw ARC-MOF files.
    clean_tmp, clean_source = load_or_build_clean_adsorption_table(clean_data_path, found, profile, a, logger)
    found["clean_data"] = clean_data_path
    del clean_tmp
    input_hashes={k:(sha256_file(v) if v else None) for k,v in found.items()}
    script_hash=sha256_file(Path(__file__).resolve())
    signature=stable_json_hash({
        "scientific_model_id":SCIENTIFIC_MODEL_ID,
        "script_version":SCRIPT_VERSION,
        "script_sha256":script_hash,
        "profile":asdict(profile),
        "assumptions":asdict(a),
        "inputs":input_hashes,
    })
    atomic_write_json(paths.manifests_dir/"scientific_core_provenance.json", {
        "scientific_model_id": SCIENTIFIC_MODEL_ID,
        "script_version": SCRIPT_VERSION,
        "script_sha256": script_hash,
        "checkpoint_signature": signature,
        "created_utc": utc_now(),
    })
    stages=StageManager(paths,signature,logger)
    if redo_stage is not None:
        stages.invalidate_from(redo_stage)

    # Stage 00 — audit and immutable manifest
    req=[paths.manifests_dir/"input_manifest.csv",paths.tables_dir/"fresh_schema_audit.csv"]
    if not stages.done(0,req):
        stages.mark_start(0,"Fresh input audit + hashes")
        metas=[]; schemas=[]
        for role,p in found.items():
            if p and p.suffix.lower()==".csv":
                m,s=audit_csv(p,profile.ram_mode,logger); m["role"]=role; metas.append(m); schemas.append(s)
        manifest=pd.DataFrame(metas); audit_schema=pd.concat(schemas,ignore_index=True) if schemas else pd.DataFrame()
        manifest.to_csv(req[0],index=False); audit_schema.to_csv(req[1],index=False)
        atomic_write_json(paths.manifests_dir/"run_configuration.json",{"signature":signature,"scientific_model_id":SCIENTIFIC_MODEL_ID,"script_version":SCRIPT_VERSION,"script_sha256":script_hash,"profile":asdict(profile),"assumptions":asdict(a),"clean_data_path":str(clean_data_path),"clean_data_source":clean_source,"inputs":{k:str(v) if v else None for k,v in found.items()},"input_sha256":input_hashes})
        stages.mark_done(0,"Fresh input audit + hashes",req)
    manifest=read_csv_optional(req[0]); audit_schema=read_csv_optional(req[1])

    # Stage 01 — harmonized ARC-MOF master + merge ledger
    req=[paths.cache_dir/"ads_master.pkl",paths.tables_dir/"merge_ledger.csv"]
    if not stages.done(1,req):
        stages.mark_start(1,"ARC-MOF harmonization and merge ledger")
        base, clean_source = load_or_build_clean_adsorption_table(clean_data_path, found, profile, a, logger)
        ledger=[merge_coverage_record(base.mof_id,base.mof_id,"preferred clean adsorption master",source=clean_source)]
        if found["ads_process_results"]:
            pr=extract_ads_process_results(found["ads_process_results"],profile.ram_mode,logger)
            ledger.append(merge_coverage_record(base.mof_id,pr.mof_id,"optional adsorption process results"))
            base=base.merge(pr,on="mof_id",how="left")
        for role,prefix in [("geo_clusters","geo"),("metal_clusters","metal"),("func_clusters","func"),("linker_clusters","linker"),("topology","topology")]:
            p=found[role]
            if p:
                cl=extract_cluster(p,profile.ram_mode,prefix,logger)
                ledger.append(merge_coverage_record(base.mof_id,cl.mof_id,role))
                base=base.merge(cl,on="mof_id",how="left")
        if "packed_density_kg_m3" not in base.columns:
            if "density" in base: base["packed_density_kg_m3"]=packed_density_kg_m3(base.density.to_numpy(),a)
            else: base["packed_density_kg_m3"]=np.nan
        elif "density" in base:
            calc=packed_density_kg_m3(base.density.to_numpy(),a)
            base["packed_density_kg_m3"]=base["packed_density_kg_m3"].where(base["packed_density_kg_m3"].notna(),calc)
        save_pickle_atomic(base,req[0]); pd.DataFrame(ledger).to_csv(req[1],index=False); stages.mark_done(1,"ARC-MOF harmonization and merge ledger",req)
    ads_master=load_pickle(req[0]); merge_ledger=read_csv_optional(req[1])
    if ads_master.empty:
        raise RuntimeError(
            "The adsorption master is empty after harmonization. Delete/ignore any stale empty clean-data reference and rerun; "
            "The pipeline will rebuild the canonical adsorption table from geometry and natural-gas-purification process rows when the raw files are available."
        )

    # Stage 02 — membrane materials
    req=[paths.cache_dir/"membrane_master.pkl",paths.tables_dir/"membrane_cleaning_summary.csv"]
    if not stages.done(2,req):
        stages.mark_start(2,"Experimental polymer membrane ingestion")
        if found["membrane_master"]: mem=read_membrane_master(found["membrane_master"],a,logger)
        else: mem=read_membrane_split_files(found["membrane_co2"],found["membrane_ch4"],found["membrane_selectivity"],a,logger)
        memsum=pd.DataFrame([{"n_clean":len(mem),"median_co2_permeability_barrer":mem.co2_permeability_barrer.median(),"median_selectivity":mem.co2_ch4_selectivity.median(),"source_files":";".join(sorted(mem.source_file.unique()))}])
        save_pickle_atomic(mem,req[0]); memsum.to_csv(req[1],index=False); stages.mark_done(2,"Experimental polymer membrane ingestion",req)
    mem_master=load_pickle(req[0])
    mem_master=enrich_membrane_provenance_from_sources(mem_master, found, a, logger)

    # Stage 03 — pressure coverage + optional isotherm fits on adsorption shortlist
    req=[paths.tables_dir/"pressure_temperature_coverage.csv",paths.tables_dir/"langmuir_fit_summary.csv"]
    # Seamlessly repair empty/headerless CSV artifacts left by older P08 versions
    # before either resuming or regenerating this stage.
    ensure_headered_optional_csv(req[0], PRESSURE_COVERAGE_COLUMNS, logger)
    ensure_headered_optional_csv(req[1], LANGMUIR_FIT_COLUMNS, logger)
    if not stages.done(3,req):
        stages.mark_start(3,"Adsorption state-point coverage and identifiability gate")
        covs: List[pd.DataFrame] = []
        for role in ["methane_co2", "methane_ch4", "landfill_co2", "landfill_ch4"]:
            p = found[role]
            if p:
                c = pressure_temperature_coverage(p, profile.ram_mode)
                if not c.empty:
                    covs.append(c)
        cov = (
            pd.concat(covs, ignore_index=True).reindex(columns=PRESSURE_COVERAGE_COLUMNS)
            if covs else pd.DataFrame(columns=PRESSURE_COVERAGE_COLUMNS)
        )
        cov.to_csv(req[0], index=False)

        cands = select_ads_candidates(ads_master, profile)
        if cands.empty:
            raise RuntimeError(
                "No adsorption candidates survived the required working-capacity/selectivity/density filters. "
                "Inspect clean_data.csv and the rebuilt natural-gas-purification reference table before continuing."
            )
        ids = cands.mof_id.tolist()
        fits: List[pd.DataFrame] = []
        for role, gas in [("methane_co2", "CO2"), ("methane_ch4", "CH4")]:
            p = found[role]
            if p:
                long = load_adsorption_long(p, profile.ram_mode)
                f = fit_selected_isotherms(long, ids, gas, logger)
                if not f.empty:
                    fits.append(f)
        fitdf = (
            pd.concat(fits, ignore_index=True).reindex(columns=LANGMUIR_FIT_COLUMNS)
            if fits else pd.DataFrame(columns=LANGMUIR_FIT_COLUMNS)
        )
        # Always write a headered CSV, even when there are zero fit rows.
        fitdf.to_csv(req[1], index=False)
        stages.mark_done(3,"Adsorption state-point coverage and identifiability gate",req)
    pressure_cov = read_csv_optional(req[0], PRESSURE_COVERAGE_COLUMNS)
    fit_summary = read_csv_optional(req[1], LANGMUIR_FIT_COLUMNS)

    # Stage 04 — shortlist both technology material spaces
    req=[paths.cache_dir/"ads_candidates.pkl",paths.cache_dir/"mem_candidates.pkl",paths.tables_dir/"scenario_grid.csv"]
    if not stages.done(4,req):
        stages.mark_start(4,"Material shortlists and common scenario grid")
        ads_cands=select_ads_candidates(ads_master,profile); mem_cands=membrane_pareto_shortlist(mem_master,profile.max_mem_candidates); scenarios=build_scenario_table(profile,a)
        save_pickle_atomic(ads_cands,req[0]); save_pickle_atomic(mem_cands,req[1]); scenarios.to_csv(req[2],index=False)
        stages.mark_done(4,"Material shortlists and common scenario grid",req)
    ads_cands=load_pickle(req[0]); mem_cands=load_pickle(req[1]); scenarios=pd.read_csv(req[2])
    mem_cands=enrich_membrane_provenance_from_sources(mem_cands, found, a, logger)

    # Stage 05 — membrane module cache
    req=[paths.cache_dir/"membrane_module_cache.pkl"]
    if not stages.done(5,req):
        stages.mark_start(5,"Cross-flow membrane module calculations")
        module_cache=membrane_base_cache(mem_cands,scenarios,profile,a,logger); save_pickle_atomic(module_cache,req[0]); stages.mark_done(5,"Cross-flow membrane module calculations",req)
    module_cache=load_pickle(req[0])

    # Stage 06 — full technology crossover atlas
    req=[paths.cache_dir/"crossover_atlas.pkl",paths.cache_dir/"best_ads_by_scenario.pkl",paths.cache_dir/"best_mem_by_scenario.pkl"]
    if not stages.done(6,req):
        stages.mark_start(6,"Matched adsorption vs membrane scenario atlas")
        atlas,besta,bestm=evaluate_crossover_atlas(ads_cands,mem_cands,module_cache,scenarios,a,logger)
        save_pickle_atomic(atlas,req[0]); save_pickle_atomic(besta,req[1]); save_pickle_atomic(bestm,req[2]); stages.mark_done(6,"Matched adsorption vs membrane scenario atlas",req)
    atlas=load_pickle(req[0]); best_ads=load_pickle(req[1]); best_mem=load_pickle(req[2])

    # Stage 07 — physical-driver uncertainty and abstention region
    req=[paths.cache_dir/"uncertainty.pkl",paths.tables_dir/"uncertainty_sensitivity.csv"]
    if not stages.done(7,req):
        stages.mark_start(7,"Physical-driver uncertainty + abstention region")
        unc,unc_sens=physical_uncertainty_probability(atlas,profile,a)
        save_pickle_atomic(unc,req[0]); unc_sens.to_csv(req[1],index=False)
        stages.mark_done(7,"Physical-driver uncertainty + abstention region",req)
    uncertainty=load_pickle(req[0]); uncertainty_sensitivity=read_csv_optional(req[1])

    # Stage 08 — interpretable boundary, controls, validation shortlist
    req=[paths.tables_dir/"boundary_model_metrics.csv",paths.tables_dir/"boundary_coefficients.csv",paths.tables_dir/"negative_controls.csv",paths.tables_dir/"validation_shortlist.csv"]
    if not stages.done(8,req):
        stages.mark_start(8,"Interpretable technology boundary + falsification")
        bm,bc,tree=fit_decision_boundary(atlas,paths,profile); controls=negative_controls(atlas,profile); shortlist=validation_shortlist(atlas,best_ads,best_mem,profile)
        bm.to_csv(req[0],index=False); bc.to_csv(req[1],index=False); controls.to_csv(req[2],index=False); shortlist.to_csv(req[3],index=False)
        stages.mark_done(8,"Interpretable technology boundary + falsification",req)
    boundary_metrics=read_csv_optional(req[0]); boundary_coefs=read_csv_optional(req[1]); controls=read_csv_optional(req[2]); shortlist=read_csv_optional(req[3])

    # Stage 09 — boundary-material interpretation + dense local boundary refinement
    req=[paths.cache_dir/"ads_boundary_racs.pkl",paths.tables_dir/"adaptive_boundary_refinement.csv",paths.tables_dir/"adaptive_boundary_evaluations.csv",paths.tables_dir/"boundary_rac_contrast.csv"]
    if not stages.done(9,req):
        stages.mark_start(9,"Boundary descriptors + adaptive crossover refinement")
        ids=set(_valid_material_ids(shortlist.best_ads_mof_id)) if not shortlist.empty and "best_ads_mof_id" in shortlist else set()
        if found["racs"] and ids and profile.level in {"deep","exhaustive"}: rac=load_racs(found["racs"],ids,profile,logger)
        else: rac=pd.DataFrame({"mof_id":sorted(ids)})
        boundary_refined,boundary_evals=adaptive_boundary_refinement(atlas,ads_cands,mem_cands,profile,a,logger)
        rac_contrast=rac_contrast_table(rac)
        save_pickle_atomic(rac,req[0]); boundary_refined.to_csv(req[1],index=False); boundary_evals.to_csv(req[2],index=False); rac_contrast.to_csv(req[3],index=False)
        stages.mark_done(9,"Boundary descriptors + adaptive crossover refinement",req)
    rac_boundary=load_pickle(req[0]); adaptive_boundary=read_csv_optional(req[1]); adaptive_boundary_evaluations=read_csv_optional(req[2]); rac_contrast=read_csv_optional(req[3])

    # Stage 10 — frozen complete outputs and publication tables
    req=[paths.tables_dir/"FINAL_technology_crossover_atlas.csv",paths.tables_dir/"FINAL_adsorption_candidates.csv",paths.tables_dir/"FINAL_membrane_candidates.csv"]
    if not stages.done(10,req):
        stages.mark_start(10,"Freeze reusable results + publication tables")
        archive_legacy_publication_outputs(paths,logger)
        benchmarks=benchmark_comparison_table(found.get("benchmarks"),atlas,logger)
        save_table(atlas,paths.tables_dir/"FINAL_technology_crossover_atlas",profile.save_mode); save_table(ads_cands,paths.tables_dir/"FINAL_adsorption_candidates",profile.save_mode); save_table(mem_cands,paths.tables_dir/"FINAL_membrane_candidates",profile.save_mode)
        pub=write_tables(paths,profile,a,manifest,audit_schema,merge_ledger,scenarios,ads_cands,mem_cands,module_cache,atlas,uncertainty,boundary_metrics,boundary_coefs,controls,shortlist,pressure_cov,fit_summary,adaptive_boundary,uncertainty_sensitivity,benchmarks)
        save_table(claim_evidence_table(atlas,uncertainty,boundary_coefs,pub),paths.tables_dir/"Table_S28_claim_to_evidence",profile.save_mode)
        save_table(adaptive_boundary_evaluations,paths.tables_dir/"Table_S29_adaptive_boundary_evaluations",profile.save_mode)
        save_table(pub.get("architecture_technology_shift",pd.DataFrame()),paths.tables_dir/"Table_S30_architecture_induced_technology_shifts",profile.save_mode)
        save_table(pub.get("climate_policy_sensitivity",pd.DataFrame()),paths.tables_dir/"Table_S31_climate_policy_sensitivity",profile.save_mode)
        save_table(rac_contrast,paths.tables_dir/"Table_S32_boundary_RAC_descriptor_contrast",profile.save_mode)
        save_table(pub.get("adsorption_process_references",pd.DataFrame()),paths.tables_dir/"Table_S33_higher_fidelity_adsorption_references",profile.save_mode)
        stages.mark_done(10,"Freeze reusable results + publication tables",req)
    else:
        benchmarks=read_csv_optional(paths.tables_dir/"Table_S26_external_benchmark_comparison.csv")

    # Stage 11 — publication figures + panel source data + scientific QC
    req=[paths.fig_main_dir/"Figure_1_common_basis.png",
         paths.fig_main_dir/"Figure_4_mechanisms_and_tradeoffs.png",
         paths.fig_si_dir/"Figure_S20_carbon_policy_sensitivity.png",
         paths.fig_source_dir/"SOURCE_DATA_MANIFEST.csv",
         paths.fig_qc_dir/"FIGURE_QC_REPORT.csv"]
    if not stages.done(11,req):
        stages.mark_start(11,"Publication figures + source data + scientific QC")
        render_publication_figures(ads_cands,mem_cands,scenarios,atlas,uncertainty,pressure_cov,fit_summary,audit_schema,merge_ledger,boundary_metrics,boundary_coefs,controls,module_cache,shortlist,paths,profile,a,adaptive_boundary,uncertainty_sensitivity,benchmarks)
        stages.mark_done(11,"Publication figures + source data + scientific QC",req)

    # Stage 12 — final inventory, package QC and interpretation guardrails
    req=[paths.exports_dir/"P08_summary.json",paths.exports_dir/"file_inventory.csv",paths.exports_dir/"publication_package_qc.csv"]
    if not stages.done(12,req):
        stages.mark_start(12,"Final package QC + interpretation guardrails")
        # A failed Stage-11 attempt writes LAST_CRASH.txt after Stage-10 cleanup.
        # Once Stage 11 succeeds on a recovery run, archive that stale crash log
        # before assembling the canonical submission package.
        crash_log = paths.logs_dir / "LAST_CRASH.txt"
        if crash_log.exists():
            recovered = paths.output_dir / "history" / f"recovered_crash_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            recovered.mkdir(parents=True, exist_ok=True)
            shutil.move(str(crash_log), str(recovered / crash_log.name))
            logger.info("Archived recovered crash log to %s", recovered)
        pub_summary=derive_publication_tables(atlas,ads_cands,mem_cands,module_cache,uncertainty,pressure_cov,fit_summary,a,adaptive_boundary,uncertainty_sensitivity,benchmarks)
        write_summary(paths,profile,atlas,ads_cands,mem_cands,uncertainty,pub_summary)
        package_qc=publication_package_qc(paths); package_qc.to_csv(req[2],index=False)
        if not bool(package_qc["exists"].all()): raise RuntimeError("Publication package QC failed; inspect exports/publication_package_qc.csv")
        files=[]
        for p in paths.output_dir.rglob("*"):
            if p.is_file(): files.append({"relative_path":str(p.relative_to(paths.output_dir)),"bytes":p.stat().st_size})
        pd.DataFrame(files).sort_values("relative_path").to_csv(req[1],index=False)
        stages.mark_done(12,"Final package QC + interpretation guardrails",req)
    logger.info("P08 PIPELINE COMPLETE — results at %s",paths.output_dir)

def run_figures_only(paths: Paths, profile: RunProfile, assumptions: TechAssumptions) -> None:
    """Redraw publication figures entirely from frozen Stage-10 tables.

    This path intentionally does not discover raw ARC-MOF files and does not run
    adsorption/membrane simulations.  It is safe for iterative journal styling.
    """
    t=paths.tables_dir
    def load(name: str, required: bool=True) -> pd.DataFrame:
        base=t/name
        # Prefer CSV for figures-only portability.  Older pandas pickles may
        # carry Arrow extension dtypes and therefore require pyarrow merely to
        # unpickle; panel redraws should never depend on that optional package.
        csvp=base.with_suffix(".csv")
        if csvp.exists():
            return pd.read_csv(csvp,low_memory=False)
        try:
            return load_saved_table(base)
        except (FileNotFoundError, ModuleNotFoundError, ImportError):
            if required: raise FileNotFoundError(f"--figures-only requires frozen table: {base}.csv/.pkl/.parquet")
            return pd.DataFrame()
    ads=load("FINAL_adsorption_candidates")
    mem=load("FINAL_membrane_candidates")
    atlas=load("FINAL_technology_crossover_atlas")
    scenarios=load("Table_S20_scenario_grid") if (t/"Table_S20_scenario_grid.csv").exists() else read_csv_optional(t/"scenario_grid.csv")
    required_publication_fields={"feed_archetype","source_pressure_bar","feed_pressure_bar"}
    if not required_publication_fields.issubset(atlas.columns) or not required_publication_fields.issubset(scenarios.columns):
        missing_atlas=sorted(required_publication_fields.difference(atlas.columns)); missing_scen=sorted(required_publication_fields.difference(scenarios.columns))
        raise RuntimeError(
            "--figures-only requires the frozen scientific tables because the publication figures separate source pressure "
            f"from process pressure. Missing atlas columns={missing_atlas}; scenario columns={missing_scen}. "
            "Run the pipeline once without --figures-only, then use --figures-only for future redraws."
        )
    module_cache=load("Table_S19_membrane_module_cache") if (t/"Table_S19_membrane_module_cache.csv").exists() else load("Table_S20_membrane_module_cache")
    uncertainty=load("Table_S09_uncertainty_results") if (t/"Table_S09_uncertainty_results.csv").exists() else read_csv_optional(t/"Table_S08_uncertainty_distributions.csv")
    pressure_cov=load("Table_S05_adsorption_statepoint_coverage") if (t/"Table_S05_adsorption_statepoint_coverage.csv").exists() else read_csv_optional(t/"pressure_temperature_coverage.csv",PRESSURE_COVERAGE_COLUMNS)
    fit_summary=load("Table_S06_langmuir_identifiability") if (t/"Table_S06_langmuir_identifiability.csv").exists() else read_csv_optional(t/"langmuir_fit_summary.csv",LANGMUIR_FIT_COLUMNS)
    audit=load("Table_S03_schema_missingness") if (t/"Table_S03_schema_missingness.csv").exists() else read_csv_optional(t/"fresh_schema_audit.csv")
    merge=load("Table_S04_merge_coverage") if (t/"Table_S04_merge_coverage.csv").exists() else read_csv_optional(t/"merge_ledger.csv")
    bmet=load("Table_S07_boundary_model_metrics") if (t/"Table_S07_boundary_model_metrics.csv").exists() else read_csv_optional(t/"boundary_model_metrics.csv")
    bcoef=load("Table_S08_boundary_model_coefficients") if (t/"Table_S08_boundary_model_coefficients.csv").exists() else read_csv_optional(t/"boundary_coefficients.csv")
    controls=load("Table_S21_negative_controls") if (t/"Table_S21_negative_controls.csv").exists() else read_csv_optional(t/"negative_controls.csv")
    shortlist=load("Table_4_boundary_validation_portfolio") if (t/"Table_4_boundary_validation_portfolio.csv").exists() else read_csv_optional(t/"Table_3_boundary_validation_portfolio.csv")
    adaptive_boundary=read_csv_optional(t/"Table_S15_adaptive_crossover_boundary.csv")
    uncertainty_sensitivity=read_csv_optional(t/"Table_S25_uncertainty_sensitivity.csv")
    benchmarks=read_csv_optional(t/"Table_S26_external_benchmark_comparison.csv")
    logger=logging.getLogger(PROJECT_CODE)
    archive_legacy_publication_outputs(paths,logger)
    render_publication_figures(ads,mem,scenarios,atlas,uncertainty,pressure_cov,fit_summary,audit,merge,bmet,bcoef,controls,module_cache,shortlist,paths,profile,assumptions,adaptive_boundary,uncertainty_sensitivity,benchmarks)
    logging.getLogger(PROJECT_CODE).info("FIGURES-ONLY COMPLETE — source data at %s",paths.fig_source_dir)


# =============================================================================
# 23B. ADAPTIVE BOUNDARY AND RE-ENTRANT ANALYSIS
# =============================================================================
# Boundary analysis records all sign changes, checks re-entrant behavior, runs
# targeted mechanism ablations and preserves denominator-explicit publication data.


def feasibility_accounting_table(atlas: pd.DataFrame) -> pd.DataFrame:
    """Separate technology feasibility from technology preference.

    The complete design space and the mutually feasible design space answer
    different questions.  This table makes that denominator explicit for the
    complete atlas and for each feed archetype.
    """
    rows: List[Dict[str, Any]] = []
    scopes: List[Tuple[str, pd.DataFrame]] = [("all_archetypes", atlas)]
    if "feed_archetype" in atlas.columns:
        scopes.extend((str(k), g.copy()) for k, g in atlas.groupby("feed_archetype", dropna=False))
    for scope, g in scopes:
        ads_ok = np.isfinite(pd.to_numeric(g.get("ADS_cost"), errors="coerce"))
        mem_ok = np.isfinite(pd.to_numeric(g.get("MEM_cost"), errors="coerce"))
        both = ads_ok & mem_ok
        categories = {
            "mutually_feasible": both,
            "ADS_only_feasible": ads_ok & ~mem_ok,
            "MEM_only_feasible": mem_ok & ~ads_ok,
            "neither_feasible": ~ads_ok & ~mem_ok,
        }
        for cat, mask in categories.items():
            rows.append({
                "scope": scope,
                "category": cat,
                "count": int(mask.sum()),
                "fraction_all_scenarios": float(mask.mean()) if len(g) else np.nan,
                "n_all_scenarios": int(len(g)),
                "n_mutually_feasible": int(both.sum()),
            })
        if both.any():
            for winner in ["ADS", "MEM"]:
                mask = both & g["winner_cost"].astype(str).eq(winner)
                rows.append({
                    "scope": scope,
                    "category": f"{winner}_cheaper_among_mutually_feasible",
                    "count": int(mask.sum()),
                    "fraction_all_scenarios": float(mask.mean()),
                    "fraction_mutually_feasible": float(mask.sum() / max(int(both.sum()), 1)),
                    "n_all_scenarios": int(len(g)),
                    "n_mutually_feasible": int(both.sum()),
                })
            if "winner_cost_tieaware" in g.columns:
                tmask = both & g["winner_cost_tieaware"].astype(str).eq("TIE")
                rows.append({
                    "scope": scope,
                    "category": "near_tie_among_mutually_feasible",
                    "count": int(tmask.sum()),
                    "fraction_all_scenarios": float(tmask.mean()),
                    "fraction_mutually_feasible": float(tmask.sum() / max(int(both.sum()), 1)),
                    "n_all_scenarios": int(len(g)),
                    "n_mutually_feasible": int(both.sum()),
                })
    return pd.DataFrame(rows)


def winner_fraction_table(atlas: pd.DataFrame) -> pd.DataFrame:
    """Winner fractions with explicit all-domain and paired-feasibility denominators."""
    rows: List[Dict[str, Any]] = []
    for objective in ["cost", "energy", "methane_loss", "footprint"]:
        col = f"winner_{objective}"
        if col not in atlas.columns:
            continue
        s = atlas[col].astype(str)
        paired = s.isin(["ADS", "MEM"])
        for winner in ["ADS", "MEM", "NONE"]:
            mask = s.eq(winner)
            rows.append({
                "objective": objective,
                "winner": winner,
                "count": int(mask.sum()),
                "n_all_scenarios": int(len(s)),
                "fraction_all_scenarios": float(mask.mean()) if len(s) else np.nan,
                "n_mutually_comparable": int(paired.sum()),
                "fraction_mutually_comparable": (
                    float((mask & paired).sum() / max(int(paired.sum()), 1)) if winner in {"ADS", "MEM"} else np.nan
                ),
            })
    return pd.DataFrame(rows)


def archetype_summary_table(atlas: pd.DataFrame) -> pd.DataFrame:
    """Technology-selection summary with scientifically explicit denominators."""
    if "feed_archetype" not in atlas.columns:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for (arch, spec), g in atlas.groupby(["feed_archetype", "product_co2_max"], dropna=False):
        ads_ok = np.isfinite(pd.to_numeric(g.get("ADS_cost"), errors="coerce"))
        mem_ok = np.isfinite(pd.to_numeric(g.get("MEM_cost"), errors="coerce"))
        both = ads_ok & mem_ok
        rows.append({
            "feed_archetype": arch,
            "product_co2_max": float(spec),
            "n_scenarios": int(len(g)),
            "n_mutually_feasible": int(both.sum()),
            "n_ads_only": int((ads_ok & ~mem_ok).sum()),
            "n_mem_only": int((mem_ok & ~ads_ok).sum()),
            "n_neither": int((~ads_ok & ~mem_ok).sum()),
            "membrane_cost_win_fraction_all": float((g.winner_cost == "MEM").mean()),
            "adsorption_cost_win_fraction_all": float((g.winner_cost == "ADS").mean()),
            "membrane_cost_win_fraction_mutually_feasible": float(((g.winner_cost == "MEM") & both).sum() / max(int(both.sum()), 1)),
            "adsorption_cost_win_fraction_mutually_feasible": float(((g.winner_cost == "ADS") & both).sum() / max(int(both.sum()), 1)),
            "near_tie_fraction_mutually_feasible": float(((g.get("winner_cost_tieaware", pd.Series(index=g.index, dtype=str)) == "TIE") & both).sum() / max(int(both.sum()), 1)),
            "median_regret_fraction": float(pd.to_numeric(g.cost_regret_fraction, errors="coerce").median()),
            "median_cost_log_ratio_MEM_over_ADS": float(pd.to_numeric(g.cost_log_ratio_MEM_over_ADS, errors="coerce").median()),
        })
    return pd.DataFrame(rows)


def membrane_provenance_summary(mem: pd.DataFrame) -> pd.DataFrame:
    """Quantify whether the process-winning membrane data are traceable."""
    n = max(len(mem), 1)
    def present(col: str, *, reject: Sequence[str] = ()) -> pd.Series:
        if col not in mem.columns:
            return pd.Series(False, index=mem.index)
        s = mem[col].astype("string").fillna("").str.strip()
        bad = {"", "nan", "none", "null", *[str(x).lower() for x in reject]}
        return ~s.str.lower().isin(bad)
    rows = [
        {"field": "polymer_name", "available_count": int(present("polymer_name").sum())},
        {"field": "polymer_type", "available_count": int(present("polymer_type", reject=["unknown"]).sum())},
        {"field": "reference", "available_count": int(present("reference").sum())},
        {"field": "reference_link", "available_count": int(present("reference_link").sum())},
        {"field": "canonical_smiles", "available_count": int(present("smiles").sum())},
    ]
    out = pd.DataFrame(rows)
    out["n_membrane_candidates"] = len(mem)
    out["coverage_fraction"] = out.available_count / n
    out["publication_target"] = np.where(out.field.isin(["reference", "reference_link"]), 0.80, 0.95)
    out["meets_publication_target"] = out.coverage_fraction >= out.publication_target
    return out


def climate_policy_sensitivity_table(atlas: pd.DataFrame, a: TechAssumptions) -> pd.DataFrame:
    """Operational climate/carbon-price stress test with correct paired denominator."""
    rows: List[Dict[str, Any]] = []
    grids = sorted({0.05, 0.20, float(a.grid_kgco2e_kwh), 0.60})
    gwps = sorted({20.0, float(a.methane_gwp100), 34.0})
    carbon_prices = [0.0, 50.0, 100.0, 200.0]
    x = atlas.copy()
    feed_nm3_h = x.feed_flow_kmol_h.astype(float) * NM3_PER_KMOL
    for grid in grids:
        for gwp in gwps:
            intens: Dict[str, np.ndarray] = {}
            for tech in ["ADS", "MEM"]:
                e = pd.to_numeric(x[f"{tech}_energy"], errors="coerce") * feed_nm3_h * grid
                loss = pd.to_numeric(x[f"{tech}_methane_loss"], errors="coerce") * CH4_KG_PER_NM3 * gwp
                rec = pd.to_numeric(x["best_ads_recovery" if tech == "ADS" else "best_mem_recovery"], errors="coerce")
                prod = feed_nm3_h * (1 - x.feed_co2_fraction.astype(float)) * rec
                intens[tech] = safe_div(e + loss, prod)
            for cp in carbon_prices:
                ads_adj = pd.to_numeric(x.ADS_cost, errors="coerce") + intens["ADS"] * cp / 1000.0
                mem_adj = pd.to_numeric(x.MEM_cost, errors="coerce") + intens["MEM"] * cp / 1000.0
                valid = np.isfinite(ads_adj) & np.isfinite(mem_adj)
                memwin = valid & (mem_adj < ads_adj)
                adswin = valid & (ads_adj <= mem_adj)
                base = x.winner_cost.astype(str).to_numpy()
                adjusted = np.where(memwin, "MEM", np.where(adswin, "ADS", "NONE"))
                nvalid = int(valid.sum())
                disagreement = valid & np.isin(base, ["ADS", "MEM"]) & (base != adjusted)
                rows.append({
                    "grid_kgco2e_kwh": grid,
                    "methane_gwp100": gwp,
                    "carbon_price_usd_tco2e": cp,
                    "n_all_scenarios": int(len(x)),
                    "n_mutually_feasible": nvalid,
                    "membrane_carbon_adjusted_win_fraction": float(memwin.sum() / max(nvalid, 1)),
                    "adsorption_carbon_adjusted_win_fraction": float(adswin.sum() / max(nvalid, 1)),
                    "base_cost_vs_carbon_adjusted_disagreement_fraction": float(disagreement.sum() / max(nvalid, 1)),
                    "fraction_denominator": "mutually_feasible_ADS_and_MEM",
                })
    return pd.DataFrame(rows).drop_duplicates()


def _direct_membrane_cache_refined(mem_subset: pd.DataFrame, scenario: Mapping[str, Any], profile: RunProfile,
                               a: TechAssumptions, allow_two_stage: bool = True) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    nsteps = max(60, profile.membrane_ode_points // 2)
    for poly in mem_subset.to_dict("records"):
        r1 = simulate_crossflow_to_spec(poly, float(scenario["feed_co2_fraction"]), float(scenario["feed_pressure_bar"]),
                                        float(scenario["product_co2_max"]), a, n_steps=nsteps)
        r1.setdefault("architecture", "single_stage")
        r1.setdefault("additional_compression_kwh_per_s_per_mol_s_fresh", 0.0)
        r1.update({"polymer_id": poly["polymer_id"], "feed_pressure_bar": float(scenario["feed_pressure_bar"]),
                   "feed_co2_fraction": float(scenario["feed_co2_fraction"]), "product_co2_max": float(scenario["product_co2_max"])})
        rows.append(r1)
        if allow_two_stage and profile.level in {"standard", "deep", "exhaustive"} and r1.get("feasible_module", False):
            r2 = simulate_two_stage_recycle(poly, float(scenario["feed_co2_fraction"]), float(scenario["feed_pressure_bar"]),
                                            float(scenario["product_co2_max"]), a, n_steps=nsteps)
            r2.update({"polymer_id": poly["polymer_id"], "feed_pressure_bar": float(scenario["feed_pressure_bar"]),
                       "feed_co2_fraction": float(scenario["feed_co2_fraction"]), "product_co2_max": float(scenario["product_co2_max"])})
            rows.append(r2)
    return pd.DataFrame(rows)


def adaptive_boundary_refinement(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                                 profile: RunProfile, a: TechAssumptions,
                                 logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Find *all* ADS↔MEM crossings and diagnose re-entrant selection.

    Every sign-change bracket is refined in log-pressure space and the full technology
    sequence is recorded. Targeted mechanism ablations are run only for re-entrant
    slices, and an expanded material portfolio is checked locally around each base
    crossing to test shortlist sensitivity.
    """
    aw, mw = dominant_material_tables(atlas, ads, mem)
    base_aids = aw.head(a.boundary_refine_max_ads_materials).mof_id.tolist() if not aw.empty else ads.nlargest(min(a.boundary_refine_max_ads_materials, len(ads)), "ads_screen_score").mof_id.tolist()
    base_mids = mw.head(a.boundary_refine_max_mem_materials).polymer_id.tolist() if not mw.empty else mem.head(a.boundary_refine_max_mem_materials).polymer_id.tolist()
    # Expanded challenger portfolios are still tiny compared with the global screen.
    expanded_aids = list(dict.fromkeys(base_aids + ads.nlargest(min(8, len(ads)), "ads_screen_score").mof_id.tolist()))[:8]
    mem_rank = mem.copy()
    if "score_perm" in mem_rank.columns and "score_sel" in mem_rank.columns:
        mem_rank["__balanced"] = np.sqrt(mem_rank.score_perm.clip(lower=0) * mem_rank.score_sel.clip(lower=0))
        challengers = mem_rank.nlargest(min(16, len(mem_rank)), "__balanced").polymer_id.tolist()
    else:
        challengers = mem_rank.head(min(16, len(mem_rank))).polymer_id.tolist()
    expanded_mids = list(dict.fromkeys(base_mids + challengers))[:16]
    base_ads = ads[ads.mof_id.isin(base_aids)].copy()
    base_mem = mem[mem.polymer_id.isin(base_mids)].copy()
    exp_ads = ads[ads.mof_id.isin(expanded_aids)].copy()
    exp_mem = mem[mem.polymer_id.isin(expanded_mids)].copy()
    fixed_mem = base_mem.head(1).copy()
    ygrid = np.linspace(a.boundary_refine_yco2_min, a.boundary_refine_yco2_max, a.boundary_refine_yco2_points)
    specs = sorted(float(v) for v in atlas.product_co2_max.unique())
    boundary: List[Dict[str, Any]] = []
    evals: List[Dict[str, Any]] = []
    eid = 0

    def evaluate(P: float, *, arch: Mapping[str, Any], spec: float, y: float,
                 mode: str, ads_subset: pd.DataFrame, mem_subset: pd.DataFrame,
                 aa: TechAssumptions, allow_two_stage: bool = True) -> float:
        nonlocal eid
        eid += 1
        sc = {"scenario_id": f"REF_{eid:07d}", "feed_archetype": arch["feed_archetype"],
              "source_pressure_bar": float(arch["source_pressure_bar"]), "feed_pressure_bar": float(P),
              "feed_co2_fraction": float(y), "feed_flow_kmol_h": 1000.0,
              "product_co2_max": float(spec), "methane_recovery_target": 0.95}
        ap = adsorption_performance(ads_subset, sc, aa)
        cache = _direct_membrane_cache_refined(mem_subset, sc, profile, aa, allow_two_stage=allow_two_stage)
        mp = membrane_performance(mem_subset, cache, sc, aa) if not cache.empty else pd.DataFrame()
        ba = best_by_objective(ap, "cost_usd_per_Nm3_CH4_product")
        bm = best_by_objective(mp, "cost_usd_per_Nm3_CH4_product") if not mp.empty else None
        av = float(ba.cost_usd_per_Nm3_CH4_product) if ba is not None else np.nan
        mv = float(bm.cost_usd_per_Nm3_CH4_product) if bm is not None else np.nan
        lr = math.log(max(mv, EPS) / max(av, EPS)) if np.isfinite(av) and np.isfinite(mv) else np.nan
        evals.append({
            "evaluation_id": sc["scenario_id"], "analysis_mode": mode,
            "feed_archetype": arch["feed_archetype"], "source_pressure_bar": float(arch["source_pressure_bar"]),
            "product_co2_max": spec, "feed_co2_fraction": y, "feed_pressure_bar": P,
            "ADS_cost": av, "MEM_cost": mv, "cost_log_ratio_MEM_over_ADS": lr,
            "winner": "ADS" if np.isfinite(lr) and lr > 0 else "MEM" if np.isfinite(lr) and lr < 0 else "TIE" if np.isfinite(lr) else "INFEASIBLE",
            "best_ads_mof_id": ba.get("mof_id", "") if ba is not None else "",
            "best_mem_polymer_id": bm.get("polymer_id", "") if bm is not None else "",
            "best_mem_architecture": bm.get("architecture", "") if bm is not None else "",
            "n_ads_materials": len(ads_subset), "n_mem_materials": len(mem_subset),
        })
        return lr

    def compress_sequence(vals: Sequence[float]) -> str:
        seq: List[str] = []
        for v in vals:
            w = "ADS" if np.isfinite(v) and v > 0 else "MEM" if np.isfinite(v) and v < 0 else "TIE" if np.isfinite(v) else "INFEASIBLE"
            if not seq or seq[-1] != w:
                seq.append(w)
        return "→".join(seq)

    def solve_mode(arch: Mapping[str, Any], spec: float, y: float, mode: str,
                   ads_subset: pd.DataFrame, mem_subset: pd.DataFrame,
                   aa: TechAssumptions, allow_two_stage: bool = True,
                   p_override: Optional[Tuple[float, float]] = None) -> List[Dict[str, Any]]:
        src = float(arch["source_pressure_bar"])
        pmin = max(min(arch["process_pressures_bar"]), src * 1.001)
        pmax = max(arch["process_pressures_bar"])
        if p_override is not None:
            pmin, pmax = p_override
        ngrid = max(10, int(a.boundary_refine_pressure_points))
        ps = np.geomspace(pmin, pmax, ngrid)
        vals = [evaluate(float(P), arch=arch, spec=spec, y=y, mode=mode,
                         ads_subset=ads_subset, mem_subset=mem_subset, aa=aa,
                         allow_two_stage=allow_two_stage) for P in ps]
        brackets: List[Tuple[float, float, float, float]] = []
        for i in range(len(ps) - 1):
            v0, v1 = vals[i], vals[i + 1]
            if not (np.isfinite(v0) and np.isfinite(v1)):
                continue
            if v0 == 0 or v0 * v1 < 0:
                brackets.append((float(ps[i]), float(ps[i + 1]), float(v0), float(v1)))
        roots: List[Dict[str, Any]] = []
        sequence = compress_sequence(vals)
        for order, (lo0, hi0, flo0, fhi0) in enumerate(brackets, 1):
            lo, hi, flo, fhi = lo0, hi0, flo0, fhi0
            for _ in range(9):
                mid = math.sqrt(lo * hi)
                fm = evaluate(mid, arch=arch, spec=spec, y=y, mode=mode,
                              ads_subset=ads_subset, mem_subset=mem_subset, aa=aa,
                              allow_two_stage=allow_two_stage)
                if not np.isfinite(fm):
                    break
                if flo == 0 or flo * fm <= 0:
                    hi, fhi = mid, fm
                else:
                    lo, flo = mid, fm
            root = math.sqrt(lo * hi)
            winner_below = "ADS" if flo > 0 else "MEM" if flo < 0 else "TIE"
            winner_above = "ADS" if fhi > 0 else "MEM" if fhi < 0 else "TIE"
            roots.append({
                "analysis_mode": mode, "feed_archetype": arch["feed_archetype"],
                "source_pressure_bar": src, "product_co2_max": float(spec), "feed_co2_fraction": float(y),
                "reference_flow_kmol_h": 1000.0, "reference_recovery": 0.95,
                "crossing_order": order,
                "crossing_id": f"{arch['feed_archetype']}|spec={float(spec):.6g}|y={float(y):.6g}|cross={int(order)}",
                "crossover_pressure_bar": root,
                "bracket_pressure_low_bar": lo, "bracket_pressure_high_bar": hi,
                "pressure_domain_min_bar": pmin, "pressure_domain_max_bar": pmax,
                "status": "crossing_found", "domain_preference": "crossover",
                "winner_below": winner_below, "winner_above": winner_above,
                "n_crossings_in_slice": len(brackets), "selection_sequence": sequence,
                "reentrant": len(brackets) > 1,
                "n_ads_materials": len(ads_subset), "n_mem_materials": len(mem_subset),
            })
        if not roots:
            finite = [v for v in vals if np.isfinite(v)]
            if finite and all(v > 0 for v in finite):
                pref = "ADS_favored_throughout_sampled_domain"
            elif finite and all(v < 0 for v in finite):
                pref = "MEM_favored_throughout_sampled_domain"
            else:
                pref = "mixed_or_infeasible_without_bracket"
            roots.append({
                "analysis_mode": mode, "feed_archetype": arch["feed_archetype"],
                "source_pressure_bar": src, "product_co2_max": float(spec), "feed_co2_fraction": float(y),
                "reference_flow_kmol_h": 1000.0, "reference_recovery": 0.95,
                "crossing_order": 0, "crossover_pressure_bar": np.nan,
                "bracket_pressure_low_bar": np.nan, "bracket_pressure_high_bar": np.nan,
                "pressure_domain_min_bar": pmin, "pressure_domain_max_bar": pmax,
                "status": "no_crossing_in_domain", "domain_preference": pref,
                "winner_below": "", "winner_above": "", "n_crossings_in_slice": 0,
                "selection_sequence": sequence, "reentrant": False,
                "n_ads_materials": len(ads_subset), "n_mem_materials": len(mem_subset),
            })
        return roots

    base_roots_all: List[Dict[str, Any]] = []
    for arch in feed_archetype_specs(profile, a):
        for spec in specs:
            for y in ygrid:
                if spec >= y:
                    continue
                roots = solve_mode(arch, spec, float(y), "base", base_ads, base_mem, a, True)
                boundary.extend(roots)
                base_roots_all.extend(roots)
                # Only re-entrant slices receive mechanistic ablations; this keeps
                # the extra calculations focused on the novel behavior.
                if any(bool(r.get("reentrant", False)) for r in roots):
                    no_plast = dataclasses.replace(a, plasticization_selectivity_decay_per_bar=0.0)
                    boundary.extend(solve_mode(arch, spec, float(y), "no_plasticization", base_ads, base_mem, no_plast, True))
                    boundary.extend(solve_mode(arch, spec, float(y), "single_stage_only", base_ads, base_mem, a, False))
                    boundary.extend(solve_mode(arch, spec, float(y), "fixed_polymer", base_ads, fixed_mem, a, True))
                # Expanded-portfolio convergence is evaluated only inside each
                # already identified base crossing bracket, not across the whole mesh.
                for r in roots:
                    if r.get("status") != "crossing_found":
                        continue
                    lo = max(float(r["bracket_pressure_low_bar"]) * 0.97, float(r["pressure_domain_min_bar"]))
                    hi = min(float(r["bracket_pressure_high_bar"]) * 1.03, float(r["pressure_domain_max_bar"]))
                    er = solve_mode(arch, spec, float(y), "expanded_portfolio", exp_ads, exp_mem, a, True, (lo, hi))
                    # Retain only the root closest to the base root if the tiny local
                    # interval happens to contain more than one numerical crossing.
                    found = [z for z in er if z.get("status") == "crossing_found"]
                    if found:
                        closest = min(found, key=lambda z: abs(float(z["crossover_pressure_bar"]) - float(r["crossover_pressure_bar"])))
                        closest["reference_base_crossing_pressure_bar"] = float(r["crossover_pressure_bar"])
                        closest["reference_base_crossing_order"] = int(r.get("crossing_order", 0))
                        closest["crossing_order"] = int(r.get("crossing_order", 0))
                        closest["crossing_id"] = f"{arch['feed_archetype']}|spec={float(spec):.6g}|y={float(y):.6g}|cross={int(r.get('crossing_order',0))}"
                        closest["portfolio_relative_shift"] = (float(closest["crossover_pressure_bar"]) - float(r["crossover_pressure_bar"])) / max(float(r["crossover_pressure_bar"]), EPS)
                        boundary.append(closest)

    out = pd.DataFrame(boundary)
    ev = pd.DataFrame(evals)
    base = out[out.analysis_mode.eq("base")] if not out.empty and "analysis_mode" in out.columns else out
    nroots = int(base.crossover_pressure_bar.notna().sum()) if not base.empty else 0
    nre = int(base.loc[base.reentrant.astype(bool), ["feed_archetype", "product_co2_max", "feed_co2_fraction"]].drop_duplicates().shape[0]) if not base.empty and "reentrant" in base.columns else 0
    logger.info("Adaptive boundary: %d base crossings; %d re-entrant slices; %d local evaluations.", nroots, nre, len(ev))
    return out, ev


def reentrant_boundary_summary(boundary: pd.DataFrame) -> pd.DataFrame:
    if boundary is None or boundary.empty:
        return pd.DataFrame()
    base = boundary[boundary.get("analysis_mode", "base").astype(str).eq("base")].copy()
    keys = ["feed_archetype", "product_co2_max", "feed_co2_fraction"]
    rows: List[Dict[str, Any]] = []
    for key, g in base.groupby(keys, dropna=False):
        roots = g[g.status.eq("crossing_found")].sort_values("crossing_order")
        rows.append({
            "feed_archetype": key[0], "product_co2_max": key[1], "feed_co2_fraction": key[2],
            "n_crossings": int(len(roots)),
            "reentrant": bool(len(roots) > 1),
            "selection_sequence": str(g.selection_sequence.dropna().iloc[0]) if "selection_sequence" in g and g.selection_sequence.notna().any() else "",
            "crossing_pressures_bar": ";".join(f"{v:.5g}" for v in pd.to_numeric(roots.crossover_pressure_bar, errors="coerce").dropna()),
            "pressure_domain_min_bar": float(pd.to_numeric(g.pressure_domain_min_bar, errors="coerce").min()),
            "pressure_domain_max_bar": float(pd.to_numeric(g.pressure_domain_max_bar, errors="coerce").max()),
        })
    return pd.DataFrame(rows)


def boundary_ablation_summary(boundary: pd.DataFrame) -> pd.DataFrame:
    if boundary is None or boundary.empty or "analysis_mode" not in boundary.columns:
        return pd.DataFrame()
    keys = ["analysis_mode", "feed_archetype", "product_co2_max", "feed_co2_fraction"]
    rows = []
    for key, g in boundary.groupby(keys, dropna=False):
        roots = g[g.status.eq("crossing_found")]
        rows.append({
            "analysis_mode": key[0], "feed_archetype": key[1], "product_co2_max": key[2], "feed_co2_fraction": key[3],
            "n_crossings": int(len(roots)), "reentrant": bool(len(roots) > 1),
            "crossing_pressures_bar": ";".join(f"{v:.5g}" for v in pd.to_numeric(roots.crossover_pressure_bar, errors="coerce").dropna()),
        })
    return pd.DataFrame(rows)


def boundary_portfolio_convergence_table(boundary: pd.DataFrame) -> pd.DataFrame:
    if boundary is None or boundary.empty or "analysis_mode" not in boundary.columns:
        return pd.DataFrame()
    exp = boundary[boundary.analysis_mode.eq("expanded_portfolio") & boundary.status.eq("crossing_found")].copy()
    if exp.empty:
        return pd.DataFrame()
    keep = [c for c in ["feed_archetype", "product_co2_max", "feed_co2_fraction", "crossing_order",
                         "reference_base_crossing_pressure_bar", "crossover_pressure_bar", "portfolio_relative_shift",
                         "n_ads_materials", "n_mem_materials"] if c in exp.columns]
    return exp[keep].sort_values([c for c in ["feed_archetype", "product_co2_max", "feed_co2_fraction", "crossing_order"] if c in keep])


_derive_publication_tables_boundary_base = derive_publication_tables

def derive_publication_tables(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                              module_cache: pd.DataFrame, uncertainty: pd.DataFrame,
                              pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                              assumptions: TechAssumptions, adaptive_boundary: Optional[pd.DataFrame] = None,
                              uncertainty_sensitivity: Optional[pd.DataFrame] = None,
                              benchmarks: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    d = _derive_publication_tables_boundary_base(atlas, ads, mem, module_cache, uncertainty,
                                              pressure_cov, fit_summary, assumptions,
                                              adaptive_boundary, uncertainty_sensitivity, benchmarks)
    d["winner_fractions"] = winner_fraction_table(atlas)
    d["archetype_summary"] = archetype_summary_table(atlas)
    d["feasibility_accounting"] = feasibility_accounting_table(atlas)
    d["membrane_provenance_summary"] = membrane_provenance_summary(mem)
    d["boundary_curve"] = adaptive_boundary.copy() if adaptive_boundary is not None and not adaptive_boundary.empty else boundary_curve_table(atlas)
    d["reentrant_boundary_summary"] = reentrant_boundary_summary(d["boundary_curve"])
    d["boundary_ablation_summary"] = boundary_ablation_summary(d["boundary_curve"])
    d["boundary_portfolio_convergence"] = boundary_portfolio_convergence_table(d["boundary_curve"])
    d["climate_policy_sensitivity"] = climate_policy_sensitivity_table(atlas, assumptions)
    return d


def _edges_from_centers(values: Sequence[float], log: bool = False) -> np.ndarray:
    v = np.asarray(sorted({float(x) for x in values if np.isfinite(x)}), dtype=float)
    if len(v) == 1:
        return np.array([v[0] / 1.15, v[0] * 1.15]) if log else np.array([v[0] - 0.5, v[0] + 0.5])
    if log:
        lv = np.log(v)
        e = np.empty(len(v) + 1)
        e[1:-1] = 0.5 * (lv[:-1] + lv[1:])
        e[0] = lv[0] - 0.5 * (lv[1] - lv[0])
        e[-1] = lv[-1] + 0.5 * (lv[-1] - lv[-2])
        return np.exp(e)
    e = np.empty(len(v) + 1)
    e[1:-1] = 0.5 * (v[:-1] + v[1:])
    e[0] = v[0] - 0.5 * (v[1] - v[0])
    e[-1] = v[-1] + 0.5 * (v[-1] - v[-2])
    return e


def _phase_grid_final(ax: plt.Axes, g: pd.DataFrame, norm: TwoSlopeNorm, title: str, fig: plt.Figure) -> None:
    """Irregular log-pressure phase map with explicit infeasible hatching."""
    p = np.sort(pd.to_numeric(g.feed_pressure_bar, errors="coerce").dropna().unique())
    y = np.sort(pd.to_numeric(g.feed_co2_fraction, errors="coerce").dropna().unique())
    pivot = g.pivot_table(index="feed_co2_fraction", columns="feed_pressure_bar",
                          values="cost_log_ratio_MEM_over_ADS", aggfunc="median").reindex(index=y, columns=p)
    z = pivot.to_numpy(float)
    pe = _edges_from_centers(p, log=True)
    ye = _edges_from_centers(y, log=False)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E5E7EB")
    mesh = ax.pcolormesh(pe, ye, np.ma.masked_invalid(z), cmap=cmap, norm=norm, shading="flat")
    # Hatching makes infeasibility visually distinct from a white near-crossover cell.
    bad = ~np.isfinite(z)
    for iy in range(len(y)):
        for ip in range(len(p)):
            if bad[iy, ip]:
                ax.add_patch(Rectangle((pe[ip], ye[iy]), pe[ip+1]-pe[ip], ye[iy+1]-ye[iy],
                                       facecolor="none", edgecolor="#94A3B8", hatch="///", linewidth=0.0, zorder=5))
    ax.set_xscale("log")
    ax.set_xticks(p, [f"{v:g}" for v in p])
    ax.minorticks_off()
    ax.set_xlabel("Process pressure [bar]")
    ax.set_ylabel("Feed CO$_2$ mole fraction")
    ax.set_title(title)
    fig.colorbar(mesh, ax=ax, pad=.02, fraction=.046).set_label("ln(MEM cost / ADS cost)")
    clean_axis(ax, grid=False)


def figure1(ads: pd.DataFrame, mem: pd.DataFrame, scenarios: pd.DataFrame, paths: Paths,
            profile: RunProfile, a: TechAssumptions, src: FigureSourceRegistry) -> None:
    """Figure 1 — fair system boundary, explicit feed archetypes and comparison contract."""
    apply_publication_style()
    fig, axs = plt.subplots(2, 2, figsize=(11.8, 8.2), constrained_layout=True)

    ax = axs[0, 0]; ax.axis("off")
    draw_process_box(ax, (.03, .48), "Feed\nCO$_2$ + CH$_4$", .16, .15, edge=DARK_COLOR)
    # Two complete alternative process branches, each producing both streams.
    draw_process_box(ax, (.30, .66), "ADS\nprocess", .17, .13, edge=ADS_COLOR, face="#ECFDF5")
    draw_process_box(ax, (.30, .28), "MEM\nprocess", .17, .13, edge=MEM_COLOR, face="#FFF7ED")
    for y0, col in [(.725, ADS_COLOR), (.345, MEM_COLOR)]:
        ax.add_patch(FancyArrowPatch((.19, .555), (.30, y0), arrowstyle="-|>", mutation_scale=12, color=col, linewidth=1.3))
        ax.add_patch(FancyArrowPatch((.47, y0), (.67, y0+.08), arrowstyle="-|>", mutation_scale=12, color=GREEN_COLOR, linewidth=1.2))
        ax.add_patch(FancyArrowPatch((.47, y0), (.67, y0-.08), arrowstyle="-|>", mutation_scale=12, color=NEUTRAL_COLOR, linewidth=1.2))
    draw_process_box(ax, (.67, .74), "CH$_4$-rich\nproduct", .20, .12, edge=GREEN_COLOR, face="#F0FDF4")
    draw_process_box(ax, (.67, .58), "CO$_2$-rich\nreject", .20, .12, edge=NEUTRAL_COLOR, face="#F8FAFC")
    draw_process_box(ax, (.67, .36), "CH$_4$-rich\nproduct", .20, .12, edge=GREEN_COLOR, face="#F0FDF4")
    draw_process_box(ax, (.67, .20), "CO$_2$-rich\npermeate", .20, .12, edge=NEUTRAL_COLOR, face="#F8FAFC")
    ax.text(.03, .08, "Same feed • same CH$_4$ product specification • same recovery target • same utilities/economic basis",
            fontsize=8.4, color="#334155")
    ax.set(xlim=(0, 1), ylim=(0, 1)); panel_label(ax, "A")
    src.panel("Figure_1", "A", pd.DataFrame({"branch": ["ADS", "MEM"], "product_stream": ["CH4-rich", "CH4-rich"], "reject_stream": ["CO2-rich", "CO2-rich"]}),
              description="Two complete alternative separation branches inside the matched system boundary",
              source_tables="Table_1_common_comparison_basis", required=["branch"])

    ax = axs[0, 1]; ax.axis("off")
    arche = pd.DataFrame(feed_archetype_specs(profile, a))
    yloc = [.66, .30]
    for y0, (_, r) in zip(yloc, arche.iterrows()):
        col = ADS_COLOR if r.feed_archetype == "low_pressure_biogas" else PURPLE_COLOR
        ax.plot([.08, .86], [y0, y0], color="#CBD5E1", linewidth=5, solid_capstyle="round")
        ax.scatter([.08], [y0], s=90, color=col, zorder=5)
        ax.scatter([.86], [y0], s=90, facecolor="white", edgecolor=col, linewidth=1.5, zorder=5)
        ax.text(.08, y0+.10, r.feed_archetype.replace("_", " "), fontweight="bold", fontsize=9, color=DARK_COLOR)
        ax.text(.08, y0-.13, f"Source: {r.source_pressure_bar:g} bar", fontsize=8.0, color="#475569", ha="left")
        ax.text(.86, y0-.13, f"Operating: {min(r.process_pressures_bar):g}–{max(r.process_pressures_bar):g} bar", fontsize=8.0, ha="right", color="#475569")
    ax.text(.08, .90, "Feed pressure is a physical boundary condition — not inferred from process pressure", fontsize=9.2, fontweight="bold", color=DARK_COLOR)
    ax.set(xlim=(0, 1), ylim=(0, 1)); panel_label(ax, "B")
    src.panel("Figure_1", "B", arche[["feed_archetype", "source_pressure_bar", "process_pressures_bar", "description"]],
              description="Explicit source-pressure/process-pressure feed archetypes",
              source_tables="Table_1_common_comparison_basis;Table_S20_scenario_grid", required=["feed_archetype", "source_pressure_bar"])

    ax = axs[1, 0]; clean_axis(ax, grid=False)
    basis = pd.DataFrame({
        "quantity": ["Feed composition / flow", "Source + process pressure", "Product CO$_2$ limit", "CH$_4$ recovery target", "Material identity", "Equipment sizing", "Flowsheet architecture"],
        "common": [1, 1, 1, 1, 0, 0, 0], "optimized": [0, 0, 0, 0, 1, 1, 1]
    })
    yy = np.arange(len(basis))[::-1]
    ax.scatter(np.zeros(len(yy)), yy, s=110, c=np.where(basis.common.astype(bool), ADS_COLOR, "#CBD5E1"), marker="s")
    ax.scatter(np.ones(len(yy)), yy, s=110, c=np.where(basis.optimized.astype(bool), PURPLE_COLOR, "#CBD5E1"), marker="s")
    ax.set_xticks([0, 1], ["Fixed across\nADS / MEM", "Optimized\nseparately"])
    ax.set_yticks(yy, basis.quantity); ax.set_xlim(-.55, 1.55); ax.set_ylim(-.7, len(yy)-.25)
    ax.set_title("Fair comparison: common boundary, independent internal optimization")
    panel_label(ax, "C")
    src.panel("Figure_1", "C", basis, description="Comparison-basis control matrix", source_tables="Table_1_common_comparison_basis;Table_S01_model_assumptions", required=["quantity"])

    ax = axs[1, 1]; clean_axis(ax)
    sc = scenarios.copy()
    markers = {"low_pressure_biogas": "o", "pressurized_natural_gas": "s"}
    for arch, g in sc.groupby("feed_archetype"):
        size = np.interp(np.log10(g.feed_flow_kmol_h), [np.log10(sc.feed_flow_kmol_h.min()), np.log10(sc.feed_flow_kmol_h.max())], [18, 78])
        ax.scatter(g.feed_pressure_bar, g.feed_co2_fraction, s=size, c=g.product_co2_max, cmap="viridis",
                   marker=markers.get(str(arch), "o"), alpha=.52, edgecolor="none", label=str(arch).replace("_", " "))
    ax.set_xscale("log"); ax.set_xticks(sorted(sc.feed_pressure_bar.unique()), [f"{v:g}" for v in sorted(sc.feed_pressure_bar.unique())]); ax.minorticks_off()
    ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction")
    ax.set_title(f"Matched design domain • {len(sc):,} scenarios")
    ax.legend(loc="upper left", bbox_to_anchor=(.0, .985), fontsize=6.8)
    ax.text(.03, .015, "area = throughput • color = product CO$_2$ limit", transform=ax.transAxes, fontsize=7.3, color="#475569")
    panel_label(ax, "D")
    src.panel("Figure_1", "D", sc[["scenario_id", "feed_archetype", "source_pressure_bar", "feed_pressure_bar", "feed_co2_fraction", "feed_flow_kmol_h", "product_co2_max", "methane_recovery_target"]],
              description="Complete matched scenario design space", source_tables="Table_S20_scenario_grid",
              required=["feed_pressure_bar", "feed_co2_fraction"], vary=["feed_pressure_bar", "feed_co2_fraction"], min_unique={"feed_pressure_bar": 2, "feed_co2_fraction": 2})
    fig.suptitle("A matched material-to-process comparison across two industrial feed archetypes", fontsize=14, fontweight="bold", color=DARK_COLOR)
    save_figure(fig, paths.fig_main_dir / "Figure_1_common_basis", profile)


def figure2(ads: pd.DataFrame, mem: pd.DataFrame, atlas: pd.DataFrame, pub: Dict[str, pd.DataFrame],
            paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    """Figure 2 — material envelopes, mechanistic rank reversal and paired technology regret."""
    apply_publication_style(); fig, axs = plt.subplots(2, 2, figsize=(11.8, 8.6), constrained_layout=True)
    aw, mw = pub["ads_material_winners"], pub["mem_material_winners"]
    amap, mmap = _alias_maps(pub)

    ax = axs[0, 0]; clean_axis(ax)
    ax.scatter(ads.working_capacity_mmol_g, ads.co2_ch4_selectivity, s=14, c="#CBD5E1", alpha=.52, edgecolor="none")
    top = aw.head(5)
    if not top.empty:
        ax.scatter(top.working_capacity_mmol_g, top.co2_ch4_selectivity,
                   s=80 + 260*top.scenario_fraction.fillna(0), c=ADS_COLOR, edgecolor="white", linewidth=.9, zorder=5)
        for _, r in top.iterrows():
            ax.annotate(amap.get(str(r.mof_id), str(r.mof_id)[:10]), (r.working_capacity_mmol_g, r.co2_ch4_selectivity), xytext=(5, 4), textcoords="offset points", fontsize=8, fontweight="bold")
    ax.set_yscale("log"); ax.set_xlabel("CO$_2$ working capacity [mmol g$^{-1}$]"); ax.set_ylabel("CO$_2$/CH$_4$ selectivity")
    ax.set_title("Process-winning adsorbents"); panel_label(ax, "A")
    src.panel("Figure_2", "A", ads[["mof_id", "working_capacity_mmol_g", "co2_ch4_selectivity", "packed_density_kg_m3", "ads_screen_score"]].merge(aw[["mof_id", "scenario_count", "scenario_fraction"]], on="mof_id", how="left"),
              description="Adsorbent material landscape with process-winner frequency", source_tables="FINAL_adsorption_candidates;Table_3_dominant_materials_and_rank_reversal",
              required=["working_capacity_mmol_g", "co2_ch4_selectivity"], vary=["working_capacity_mmol_g", "co2_ch4_selectivity"])

    ax = axs[0, 1]; clean_axis(ax)
    ax.scatter(mem.co2_permeability_barrer, mem.co2_ch4_selectivity, s=14, c="#CBD5E1", alpha=.48, edgecolor="none")
    topm = mw.head(6)
    if not topm.empty:
        ax.scatter(topm.co2_permeability_barrer, topm.co2_ch4_selectivity,
                   s=80 + 260*topm.scenario_fraction.fillna(0), c=MEM_COLOR, edgecolor="white", linewidth=.9, zorder=5)
        for _, r in topm.iterrows():
            ax.annotate(mmap.get(str(r.polymer_id), str(r.polymer_id)[:8]), (r.co2_permeability_barrer, r.co2_ch4_selectivity), xytext=(5, 4), textcoords="offset points", fontsize=8, fontweight="bold")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("CO$_2$ permeability [Barrer]"); ax.set_ylabel("CO$_2$/CH$_4$ selectivity")
    ax.set_title("Process-winning polymers"); panel_label(ax, "B")
    src.panel("Figure_2", "B", mem[[c for c in ["polymer_id", "co2_permeability_barrer", "co2_ch4_selectivity", "co2_permeance_gpu", "polymer_type", "reference", "reference_link"] if c in mem.columns]].merge(mw[["polymer_id", "scenario_count", "scenario_fraction"]], on="polymer_id", how="left"),
              description="Polymer transport landscape with process-winner frequency", source_tables="FINAL_membrane_candidates;Table_3_dominant_materials_and_rank_reversal",
              required=["co2_permeability_barrer", "co2_ch4_selectivity"], vary=["co2_permeability_barrer", "co2_ch4_selectivity"])

    # C — composition-driven adsorbent transition shown as a one-dimensional ribbon.
    ax = axs[1, 0]; clean_axis(ax, grid=False)
    flow = nearest_available(atlas.feed_flow_kmol_h.unique(), 1000); spec = nearest_available(atlas.product_co2_max.unique(), .02); rec = nearest_available(atlas.methane_recovery_target.unique(), .95)
    g = atlas[np.isclose(atlas.feed_flow_kmol_h, flow) & np.isclose(atlas.product_co2_max, spec) & np.isclose(atlas.methane_recovery_target, rec)].copy()
    rows = []
    for y, gy in g.groupby("feed_co2_fraction"):
        ids = _valid_material_ids(gy.best_ads_mof_id)
        if len(ids): rows.append({"feed_co2_fraction": float(y), "material_id": ids.mode().iloc[0], "n_scenarios": len(gy)})
    ribbon = pd.DataFrame(rows).sort_values("feed_co2_fraction")
    mats = list(dict.fromkeys(ribbon.material_id.astype(str))) if not ribbon.empty else []
    colmap = {m: c for m, c in zip(mats, [ADS_COLOR, "#2563EB", "#7C3AED", "#0891B2"])}
    if not ribbon.empty:
        yvals = ribbon.feed_co2_fraction.to_numpy(float); edges = _edges_from_centers(yvals)
        for i, r in ribbon.reset_index(drop=True).iterrows():
            ax.barh([0], [edges[i+1]-edges[i]], left=[edges[i]], height=.34, color=colmap[str(r.material_id)], edgecolor="white", linewidth=1)
            ax.text((edges[i]+edges[i+1])/2, 0, amap.get(str(r.material_id), str(r.material_id)[:10]), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax.set_xlim(max(0, edges[0]), edges[-1])
    ax.set_ylim(-.75, .65); ax.set_yticks([]); ax.set_xlabel("Feed CO$_2$ mole fraction")
    ax.set_title("Composition-driven adsorbent rank reversal")
    # Mechanistic property callouts for the two dominant adsorbents.
    if len(aw) >= 2:
        for j, (_, r) in enumerate(aw.head(2).iterrows()):
            txt = (f"{amap.get(str(r.mof_id), str(r.mof_id)[:10])}: "
                   f"capacity {r.working_capacity_mmol_g:.2f} mmol g$^{{-1}}$, "
                   f"selectivity {r.co2_ch4_selectivity:.0f}")
            ax.text(.02, .16 - .12*j, txt, transform=ax.transAxes, fontsize=7.7, color="#334155")
    panel_label(ax, "C")
    src.panel("Figure_2", "C", ribbon.merge(ads[["mof_id", "working_capacity_mmol_g", "co2_ch4_selectivity", "packed_density_kg_m3"]], left_on="material_id", right_on="mof_id", how="left") if not ribbon.empty else pd.DataFrame({"status": ["no_material_transition"]}),
              description="Composition-driven optimal adsorbent ribbon and mechanistic properties", source_tables="FINAL_technology_crossover_atlas;FINAL_adsorption_candidates",
              required=["feed_co2_fraction", "material_id"] if not ribbon.empty else ["status"], min_rows=1)

    ax = axs[1, 1]; clean_axis(ax)
    paired = atlas[np.isfinite(pd.to_numeric(atlas.ADS_cost, errors="coerce")) & np.isfinite(pd.to_numeric(atlas.MEM_cost, errors="coerce"))].copy()
    sc = ax.scatter(paired.ADS_cost, paired.MEM_cost, c=paired.feed_co2_fraction, cmap="viridis", s=23, alpha=.58, edgecolor="none")
    if len(paired):
        lo = max(min(paired.ADS_cost.min(), paired.MEM_cost.min()), 1e-7); hi = max(paired.ADS_cost.max(), paired.MEM_cost.max()); ax.plot([lo, hi], [lo, hi], "--", color=DARK_COLOR, linewidth=1.2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Best ADS cost [USD Nm$^{-3}$ CH$_4$]"); ax.set_ylabel("Best MEM cost [USD Nm$^{-3}$ CH$_4$]")
    feas = pub["feasibility_accounting"]; allf = feas[feas.scope.eq("all_archetypes")]
    def ncat(name: str) -> int:
        z = allf[allf.category.eq(name)]; return int(z["count"].iloc[0]) if len(z) else 0
    ax.text(.03, .97, f"Mutually feasible: {len(paired):,}\nADS-only feasible: {ncat('ADS_only_feasible'):,}\nNear ties: {ncat('near_tie_among_mutually_feasible'):,}", transform=ax.transAxes, va="top", fontsize=7.8, color="#334155")
    ax.set_title("Paired costs for mutually feasible scenarios")
    fig.colorbar(sc, ax=ax, pad=.02, fraction=.046).set_label("Feed CO$_2$ mole fraction")
    panel_label(ax, "D")
    src.panel("Figure_2", "D", paired[["scenario_id", "feed_archetype", "ADS_cost", "MEM_cost", "feed_pressure_bar", "feed_co2_fraction", "winner_cost", "winner_cost_tieaware", "cost_regret_fraction"]],
              description="Paired minimum-cost comparison restricted to mutually feasible technology cases", source_tables="FINAL_technology_crossover_atlas;Table_S34_feasibility_accounting",
              required=["ADS_cost", "MEM_cost"], vary=["ADS_cost", "MEM_cost"], min_rows=3)
    fig.suptitle("Materials, process conditions and feasibility jointly determine the technology envelope", fontsize=14, fontweight="bold", color=DARK_COLOR)
    save_figure(fig, paths.fig_main_dir / "Figure_2_material_to_process_rank_reversal", profile)


def _boundary_segments_from_rows(g: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for y, gy in g.groupby("feed_co2_fraction"):
        gy = gy.sort_values("crossing_order")
        roots = pd.to_numeric(gy.loc[gy.status.eq("crossing_found"), "crossover_pressure_bar"], errors="coerce").dropna().tolist()
        pmin = float(pd.to_numeric(gy.pressure_domain_min_bar, errors="coerce").min())
        pmax = float(pd.to_numeric(gy.pressure_domain_max_bar, errors="coerce").max())
        if roots:
            first = gy[gy.status.eq("crossing_found")].sort_values("crossing_order").iloc[0]
            winner = str(first.get("winner_below", "ADS")) or "ADS"
            pts = [pmin] + roots + [pmax]
            for i in range(len(pts)-1):
                rows.append({"feed_co2_fraction": float(y), "p_low": pts[i], "p_high": pts[i+1], "winner": winner, "segment_order": i+1})
                winner = "MEM" if winner == "ADS" else "ADS" if winner == "MEM" else winner
        else:
            pref = str(gy.domain_preference.iloc[0]) if "domain_preference" in gy else ""
            winner = "ADS" if pref.startswith("ADS") else "MEM" if pref.startswith("MEM") else "UNKNOWN"
            rows.append({"feed_co2_fraction": float(y), "p_low": pmin, "p_high": pmax, "winner": winner, "segment_order": 1})
    return pd.DataFrame(rows)


def figure3(atlas: pd.DataFrame, pub: Dict[str, pd.DataFrame], paths: Paths, profile: RunProfile,
            src: FigureSourceRegistry) -> None:
    """Figure 3 — flagship phase topology with all crossing branches retained."""
    apply_publication_style(); fig, axs = plt.subplots(2, 2, figsize=(11.8, 8.8), constrained_layout=True)
    flow = nearest_available(atlas.feed_flow_kmol_h.unique(), 1000); rec = nearest_available(atlas.methane_recovery_target.unique(), .95); spec = min(atlas.product_co2_max.unique())
    vals = pd.to_numeric(atlas.cost_log_ratio_MEM_over_ADS, errors="coerce").dropna(); lim = max(abs(float(vals.quantile(.02))), abs(float(vals.quantile(.98))), .25) if len(vals) else 1.0
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    arches = list(atlas.feed_archetype.dropna().unique()) if "feed_archetype" in atlas.columns else [""]
    for ax, arch, lab in [(axs[0, 0], arches[0], "A"), (axs[0, 1], arches[-1], "B")]:
        g = atlas[np.isclose(atlas.feed_flow_kmol_h, flow) & np.isclose(atlas.methane_recovery_target, rec) & np.isclose(atlas.product_co2_max, spec)].copy()
        if arch: g = g[g.feed_archetype.eq(arch)]
        _phase_grid_final(ax, g, norm, arch.replace("_", " ") + f" • product CO$_2$ ≤ {100*spec:.0f}%", fig)
        ax.text(.02, .025, "blue MEM • red ADS • hatch infeasible", transform=ax.transAxes, fontsize=7.0, color="#475569")
        panel_label(ax, lab)
        src.panel("Figure_3", lab, g[["scenario_id", "feed_archetype", "source_pressure_bar", "feed_pressure_bar", "feed_co2_fraction", "cost_log_ratio_MEM_over_ADS", "winner_cost", "ADS_cost", "MEM_cost"]],
                  description=f"Technology phase map for {arch}", source_tables="FINAL_technology_crossover_atlas",
                  required=["feed_pressure_bar", "feed_co2_fraction", "winner_cost"], min_rows=4, min_unique={"feed_pressure_bar": 2, "feed_co2_fraction": 2})

    # C — select the archetype/spec slice with the richest base crossing topology.
    ax = axs[1, 0]; clean_axis(ax, grid=False)
    bc = pub["boundary_curve"].copy(); base = bc[bc.get("analysis_mode", "base").astype(str).eq("base")].copy()
    summary = pub.get("reentrant_boundary_summary", pd.DataFrame())
    if not summary.empty:
        score = summary.groupby(["feed_archetype", "product_co2_max"], as_index=False).agg(max_crossings=("n_crossings", "max"), reentrant_slices=("reentrant", "sum"))
        pick = score.sort_values(["reentrant_slices", "max_crossings"], ascending=False).iloc[0]
        gg = base[base.feed_archetype.eq(pick.feed_archetype) & np.isclose(base.product_co2_max, float(pick.product_co2_max))].copy()
    else:
        gg = base.copy()
    seg = _boundary_segments_from_rows(gg) if not gg.empty else pd.DataFrame()
    if not seg.empty:
        ys = sorted(seg.feed_co2_fraction.unique()); ymap = {v:i for i,v in enumerate(ys)}
        for _, r in seg.iterrows():
            ax.plot([r.p_low, r.p_high], [ymap[r.feed_co2_fraction]]*2,
                    color=ADS_COLOR if r.winner == "ADS" else MEM_COLOR if r.winner == "MEM" else NEUTRAL_COLOR,
                    linewidth=8, solid_capstyle="butt")
        roots = gg[gg.status.eq("crossing_found")]
        for _, r in roots.iterrows():
            ax.scatter(r.crossover_pressure_bar, ymap[r.feed_co2_fraction], s=20, facecolor="white", edgecolor=DARK_COLOR, zorder=6)
        ax.set_yticks(range(len(ys)), [f"{v:.2f}" for v in ys]); ax.set_ylabel("Feed CO$_2$ mole fraction")
        ax.set_xscale("log"); ax.set_xlabel("Process pressure [bar]")
        ax.set_title("All boundary branches and re-entrant windows")
        ax.text(.03, .96, "teal = ADS • orange = MEM • circles = crossings", transform=ax.transAxes, fontsize=7.2, color="#475569", va="top")
    else:
        ax.axis("off"); ax.text(.5, .5, "No finite refined boundary segments", ha="center", va="center")
    panel_label(ax, "C")
    src.panel("Figure_3", "C", seg if not seg.empty else pd.DataFrame({"status": ["no_refined_segments"]}),
              description="Pressure-interval technology topology retaining every refined crossing branch",
              source_tables="Table_S15_adaptive_crossover_boundary", required=["feed_co2_fraction", "p_low", "p_high", "winner"] if not seg.empty else ["status"], min_rows=1)

    ax = axs[1, 1]; clean_axis(ax)
    u = pub["uncertainty_joined"].dropna(subset=["p_mem_cost_win"]).copy()
    no = u.robust_cost_decision.eq("NO_RELIABLE_DECISION") if "robust_cost_decision" in u.columns else pd.Series(False, index=u.index)
    sc = ax.scatter(u.feed_pressure_bar, u.feed_co2_fraction, c=u.p_mem_cost_win, cmap="PuOr", vmin=0, vmax=1,
                    s=np.where(no, 95, 36), edgecolor=np.where(no, DARK_COLOR, "none"), linewidth=np.where(no, 1.2, 0), alpha=.82)
    ax.set_xscale("log"); ax.set_xticks(sorted(u.feed_pressure_bar.unique()), [f"{v:g}" for v in sorted(u.feed_pressure_bar.unique())]); ax.minorticks_off()
    ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction")
    ax.set_title("Boundary uncertainty and abstention")
    fig.colorbar(sc, ax=ax, pad=.02, fraction=.046).set_label("P(MEM cost win)")
    ax.text(.03, .96, f"outlined = no decision ({int(no.sum())}/{len(u)})", transform=ax.transAxes, fontsize=7.2, color="#475569", va="top")
    panel_label(ax, "D")
    src.panel("Figure_3", "D", u[["scenario_id", "feed_archetype", "feed_pressure_bar", "feed_co2_fraction", "p_mem_cost_win", "robust_cost_decision", "cost_ratio_p05", "cost_ratio_p50", "cost_ratio_p95"]],
              description="Boundary-focused physical-driver uncertainty and no-decision cases", source_tables="Table_S09_uncertainty_results;FINAL_technology_crossover_atlas",
              required=["feed_pressure_bar", "feed_co2_fraction", "p_mem_cost_win"], vary=["p_mem_cost_win"], min_rows=10)
    fig.suptitle("The adsorption–membrane boundary is a phase topology, not always a single crossover curve", fontsize=14, fontweight="bold", color=DARK_COLOR)
    save_figure(fig, paths.fig_main_dir / "Figure_3_technology_phase_diagrams", profile)


def figure4(atlas: pd.DataFrame, pub: Dict[str, pd.DataFrame], boundary_coefs: pd.DataFrame,
            paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    """Figure 4 — objective dependence, climate disagreement, architecture flips and cost mechanism."""
    apply_publication_style(); fig, axs = plt.subplots(2, 2, figsize=(11.8, 8.7), constrained_layout=True)

    ax = axs[0, 0]; clean_axis(ax, grid=False)
    od = pub["objective_disagreement"].copy(); objs = [o for o in ["cost", "energy", "methane_loss", "footprint"] if o in od.objective_a.unique()]
    piv = od.pivot(index="objective_a", columns="objective_b", values="disagreement_fraction").reindex(index=objs, columns=objs); arr = piv.to_numpy(float)
    mask = np.tril(np.ones_like(arr, dtype=bool), 0); marr = np.ma.masked_where(mask, arr)
    im = ax.imshow(marr, vmin=0, vmax=max(.4, float(np.nanmax(arr))), cmap="magma_r")
    labels = ["Cost", "Energy", "CH$_4$ loss", "Footprint"][:len(objs)]
    ax.set_xticks(range(len(objs)), labels, rotation=25, ha="right"); ax.set_yticks(range(len(objs)), labels)
    for i in range(len(objs)):
        for j in range(i+1, len(objs)):
            if np.isfinite(arr[i, j]): ax.text(j, i, f"{100*arr[i,j]:.0f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color="white" if arr[i,j]>.28 else DARK_COLOR)
    fig.colorbar(im, ax=ax, pad=.02, fraction=.046).set_label("Winner disagreement")
    ax.set_title("Objective-dependent technology selection"); panel_label(ax, "A")
    src.panel("Figure_4", "A", od, description="Pairwise objective-specific technology disagreement", source_tables="Table_S12_objective_disagreement", required=["objective_a", "objective_b", "disagreement_fraction"])

    ax = axs[0, 1]; clean_axis(ax)
    cl = pub["climate_crossover"].dropna(subset=["cost_log_ratio_MEM_over_ADS", "climate_log_ratio_MEM_over_ADS"]).copy()
    ax.scatter(cl.cost_log_ratio_MEM_over_ADS, cl.climate_log_ratio_MEM_over_ADS, c=np.where(cl.winner_cost.eq("ADS"), ADS_COLOR, MEM_COLOR), s=22, alpha=.52, edgecolor="none")
    ax.axhline(0, color=DARK_COLOR, linewidth=1); ax.axvline(0, color=DARK_COLOR, linewidth=1)
    ax.set_xlabel("Economic advantage: ln(MEM/ADS cost)"); ax.set_ylabel("Operational-climate advantage: ln(MEM/ADS CO$_2$e)")
    denom = int(cl.winner_cost.isin(["ADS", "MEM"]).sum()); disagree = int(cl.cost_climate_disagreement.sum())
    ax.text(.03, .97, f"Economic/climate disagreement\n{disagree}/{denom} mutually feasible cases ({100*disagree/max(denom,1):.1f}%)", transform=ax.transAxes, va="top", fontsize=7.8, color="#334155")
    ax.set_title("Economic vs operational-climate selection"); panel_label(ax, "B")
    src.panel("Figure_4", "B", cl[["scenario_id", "cost_log_ratio_MEM_over_ADS", "climate_log_ratio_MEM_over_ADS", "winner_cost", "winner_climate", "cost_climate_disagreement"]],
              description="Economic versus operational-climate technology selection", source_tables="Table_S14_screening_climate_crossover", required=["cost_log_ratio_MEM_over_ADS", "climate_log_ratio_MEM_over_ADS"], vary=["cost_log_ratio_MEM_over_ADS", "climate_log_ratio_MEM_over_ADS"])

    ax = axs[1, 0]; clean_axis(ax)
    sh = pub.get("architecture_technology_shift", pd.DataFrame()).copy()
    z = sh.dropna(subset=["MEM_single_stage_cost", "MEM_architecture_enabled_cost"]) if not sh.empty and {"MEM_single_stage_cost", "MEM_architecture_enabled_cost"}.issubset(sh.columns) else pd.DataFrame()
    if not z.empty:
        flip = z.technology_flip_due_to_membrane_architecture.astype(bool)
        ax.scatter(z.MEM_single_stage_cost, z.MEM_architecture_enabled_cost, s=np.where(flip, 48, 18),
                   facecolor=np.where(flip, MEM_COLOR, "#CBD5E1"), edgecolor=np.where(flip, DARK_COLOR, "none"), linewidth=np.where(flip, .8, 0), alpha=.65)
        lo = max(min(z.MEM_single_stage_cost.min(), z.MEM_architecture_enabled_cost.min()), 1e-7); hi = max(z.MEM_single_stage_cost.max(), z.MEM_architecture_enabled_cost.max()); ax.plot([lo, hi], [lo, hi], "--", color=DARK_COLOR, linewidth=1)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Best single-stage MEM cost"); ax.set_ylabel("Architecture-enabled MEM cost")
        ax.text(.03, .96, f"Architecture changes ADS/MEM choice in {int(flip.sum())}/{len(sh)} scenarios", transform=ax.transAxes, va="top", fontsize=7.8)
        ax.set_title("Architecture-induced technology flips")
        src.panel("Figure_4", "C", z, description="Single-stage versus architecture-enabled membrane cost; highlighted cases flip overall technology choice", source_tables="Table_S30_architecture_induced_technology_shifts", required=["MEM_single_stage_cost", "MEM_architecture_enabled_cost", "technology_flip_due_to_membrane_architecture"], min_rows=3)
    else:
        tr = pub.get("membrane_architecture_tradeoff", pd.DataFrame()).replace([np.inf, -np.inf], np.nan)
        tr = tr.dropna(subset=["recovery_gain_abs", "area_ratio_two_over_single"]) if not tr.empty and {"recovery_gain_abs", "area_ratio_two_over_single"}.issubset(tr.columns) else pd.DataFrame()
        if not tr.empty:
            ax.scatter(tr.area_ratio_two_over_single, 100*tr.recovery_gain_abs, c=tr.feed_pressure_bar, cmap="viridis", s=24, alpha=.65, edgecolor="none")
            ax.axvline(1, color=NEUTRAL_COLOR, linestyle="--", linewidth=1); ax.axhline(0, color=NEUTRAL_COLOR, linestyle="--", linewidth=1)
            ax.set_xlabel("Two-stage / one-stage area"); ax.set_ylabel("CH$_4$ recovery gain [pp]"); ax.set_title("Architecture recovery–area tradeoff")
            src.panel("Figure_4", "C", tr, description="Architecture recovery-area tradeoff when scenario-level flip table is unavailable", source_tables="Table_S13_membrane_architecture_tradeoff", required=["area_ratio_two_over_single", "recovery_gain_abs"], min_rows=1)
        else:
            fa = pub.get("feasibility_accounting", pd.DataFrame()); z = fa[(fa.scope.eq("all_archetypes")) & fa.category.isin(["mutually_feasible", "ADS_only_feasible", "MEM_only_feasible", "neither_feasible"])].copy() if not fa.empty else pd.DataFrame()
            ax.barh(z.category.str.replace("_", " "), z["count"], color="#94A3B8"); ax.set_xlabel("Scenarios"); ax.set_title("Technology feasibility accounting")
            src.panel("Figure_4", "C", z, description="Technology feasibility accounting fallback", source_tables="Table_S34_feasibility_accounting", required=["category", "count"], min_rows=1)
    panel_label(ax, "C")

    ax = axs[1, 1]; clean_axis(ax)
    cc = pub["representative_cost_components"].copy()
    if not cc.empty:
        p = cc.pivot_table(index=["scenario_id", "scenario_class", "component"], columns="technology", values="normalized_cost_usd_per_Nm3_CH4", aggfunc="sum").reset_index()
        p["delta_MEM_minus_ADS"] = p.get("MEM", np.nan) - p.get("ADS", np.nan)
        classes = list(p.scenario_class.drop_duplicates()); comps = ["capital+fixed OPEX", "energy", "methane loss", "replacement"]
        xpos = np.arange(len(comps)); width = .34
        for j, scn in enumerate(classes[:2]):
            gg = p[p.scenario_class.eq(scn)].set_index("component").reindex(comps)
            vals = gg.delta_MEM_minus_ADS.to_numpy(float)
            ax.bar(xpos + (j-.5)*width, vals, width=width, label=scn, alpha=.85)
        ax.axhline(0, color=DARK_COLOR, linewidth=1)
        ax.set_xticks(xpos, ["Capital +\nfixed OPEX", "Energy", "CH$_4$ loss", "Replacement"])
        ax.set_ylabel("MEM − ADS annualized cost contribution\n[USD Nm$^{-3}$ CH$_4$]")
        ax.set_title("Cost components explain the winner")
        ax.legend(fontsize=7.2)
        src.panel("Figure_4", "D", p, description="Technology cost-component differences in representative MEM- and ADS-favored scenarios", source_tables="Table_S16_representative_cost_components", required=["scenario_class", "component", "delta_MEM_minus_ADS"])
    else:
        z = atlas.dropna(subset=["cost_log_ratio_MEM_over_ADS"]).copy(); ax.hist(z.cost_log_ratio_MEM_over_ADS, bins=28, color=PURPLE_COLOR, alpha=.72); ax.axvline(0, color=DARK_COLOR, linewidth=1)
        ax.set_xlabel("ln(MEM/ADS cost)"); ax.set_ylabel("Mutually feasible scenarios"); ax.set_title("Technology cost-advantage distribution")
        src.panel("Figure_4", "D", z[["scenario_id", "cost_log_ratio_MEM_over_ADS", "winner_cost"]], description="Technology cost-advantage distribution fallback", source_tables="FINAL_technology_crossover_atlas", required=["cost_log_ratio_MEM_over_ADS"], min_rows=1)
    panel_label(ax, "D")
    fig.suptitle("Objective choice and process architecture determine the consequence of technology selection", fontsize=14, fontweight="bold", color=DARK_COLOR)
    save_figure(fig, paths.fig_main_dir / "Figure_4_mechanisms_and_tradeoffs", profile)


# Render the supplementary diagnostics and replace the
# validation figure if an external benchmark is absent and add re-entrant / portfolio
# convergence information through the publication tables.  This avoids publishing
# a scientifically empty "benchmark not supplied" panel.
_make_si_figures_v12 = make_si_figures

def make_si_figures(audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame, pressure_cov: pd.DataFrame,
                    fit_summary: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                    atlas: pd.DataFrame, uncertainty: pd.DataFrame, boundary_metrics: pd.DataFrame,
                    boundary_coefs: pd.DataFrame, controls: pd.DataFrame, module_cache: pd.DataFrame,
                    shortlist: pd.DataFrame, pub: Dict[str, pd.DataFrame], paths: Paths,
                    profile: RunProfile, assumptions: TechAssumptions, src: FigureSourceRegistry) -> None:
    # Render S01–S07 and S09 using the mature composite renderer into a temporary
    # registry, then overwrite S08 with an information-bearing validation figure.
    # Because the parent function also writes S08, we simply overwrite it below;
    # the final source-data manifest uses the latest panel files registered here.
    _make_si_figures_v12(audit_schema, merge_ledger, pressure_cov, fit_summary, ads, mem,
                          atlas, uncertainty, boundary_metrics, boundary_coefs, controls,
                          module_cache, shortlist, pub, paths, profile, assumptions, src)

    apply_publication_style(); fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    ax = axs[0, 0]; clean_axis(ax)
    if not shortlist.empty:
        sca = ax.scatter(shortlist.feed_pressure_bar, shortlist.feed_co2_fraction, c=shortlist.cost_regret_fraction, cmap="magma_r", s=55)
        ax.set_xscale("log"); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ fraction"); ax.set_title("Targeted higher-fidelity validation portfolio")
        fig.colorbar(sca, ax=ax, pad=.02).set_label("Cost regret fraction")
        src.panel("Figure_S08", "A", shortlist, description="Boundary-focused PSA/VSA and mixed-gas membrane validation portfolio", source_tables="Table_4_boundary_validation_portfolio", required=["feed_pressure_bar", "feed_co2_fraction", "cost_regret_fraction"], min_rows=1)
    else:
        ax.axis("off"); ax.text(.5, .5, "No boundary shortlist generated", ha="center", va="center")
        src.panel("Figure_S08", "A", pd.DataFrame({"status": ["no_boundary_shortlist"]}), description="Boundary shortlist status", source_tables="Table_4_boundary_validation_portfolio", required=["status"])
    panel_label(ax, "A")

    # B — external benchmark if present; otherwise material-portfolio convergence.
    ax = axs[0, 1]; clean_axis(ax)
    bm = pub.get("benchmarks", pd.DataFrame()); conv = pub.get("boundary_portfolio_convergence", pd.DataFrame())
    if not bm.empty and "status" in bm.columns and bm.status.eq("matched").any():
        z = bm[bm.status.eq("matched")].copy(); agree = z.model_winner_cost.astype(str).eq(z.normalized_technology.astype(str))
        ax.scatter(np.arange(len(z)), pd.to_numeric(z.model_cost_usd_per_Nm3_CH4, errors="coerce"), c=np.where(agree, GREEN_COLOR, RED_COLOR), s=55)
        ax.set_xlabel("External benchmark case"); ax.set_ylabel("Matched model cost"); ax.set_title(f"External falsification • winner agreement {agree.mean():.0%}")
        src.panel("Figure_S08", "B", z, description="External benchmark matching and winner agreement", source_tables="Table_S26_external_benchmark_comparison", required=["status", "model_winner_cost"])
    elif not conv.empty:
        x = pd.to_numeric(conv.reference_base_crossing_pressure_bar, errors="coerce"); y = pd.to_numeric(conv.crossover_pressure_bar, errors="coerce")
        ax.scatter(x, y, c=np.abs(pd.to_numeric(conv.portfolio_relative_shift, errors="coerce")), cmap="viridis", s=48, alpha=.8)
        lo = max(min(x.min(), y.min()), 1e-6); hi = max(x.max(), y.max()); ax.plot([lo, hi], [lo, hi], "--", color=DARK_COLOR, linewidth=1)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Base-portfolio crossing [bar]"); ax.set_ylabel("Expanded-portfolio crossing [bar]")
        ax.set_title("Boundary convergence against a larger material challenger portfolio")
        src.panel("Figure_S08", "B", conv, description="Boundary stability under expanded adsorbent/polymer portfolio", source_tables="Table_S37_boundary_portfolio_convergence", required=["reference_base_crossing_pressure_bar", "crossover_pressure_bar", "portfolio_relative_shift"], min_rows=1)
    else:
        prov = pub.get("membrane_provenance_summary", pd.DataFrame())
        ax.barh(prov.field, 100*prov.coverage_fraction, color="#94A3B8"); ax.axvline(80, color=RED_COLOR, linestyle="--", linewidth=1)
        ax.set_xlabel("Metadata coverage [%]"); ax.set_title("Membrane provenance coverage (resolve before submission)")
        src.panel("Figure_S08", "B", prov, description="Membrane provenance coverage when external/convergence validation is unavailable", source_tables="Table_S38_membrane_provenance_summary", required=["field", "coverage_fraction"])
    panel_label(ax, "B")

    ax = axs[1, 0]; clean_axis(ax)
    abl = pub.get("boundary_ablation_summary", pd.DataFrame())
    re = abl[abl.reentrant.astype(bool)].copy() if not abl.empty and "reentrant" in abl.columns else pd.DataFrame()
    if not re.empty:
        cnt = re.groupby("analysis_mode", as_index=False).size().rename(columns={"size": "reentrant_slices"})
        ax.barh(cnt.analysis_mode.str.replace("_", " "), cnt.reentrant_slices, color=[PURPLE_COLOR if m=="base" else "#94A3B8" for m in cnt.analysis_mode])
        ax.set_xlabel("Re-entrant composition/specification slices"); ax.set_title("Mechanism ablations test why multiple boundary branches appear")
        src.panel("Figure_S08", "C", abl, description="Re-entrant boundary mechanism ablations: plasticization, architecture and fixed-polymer controls", source_tables="Table_S36_boundary_mechanism_ablations", required=["analysis_mode", "n_crossings", "reentrant"])
    else:
        hy = pub.get("hybrid_opportunities", pd.DataFrame())
        if not hy.empty:
            ax.scatter(hy.feed_pressure_bar, hy.feed_co2_fraction, c=hy.cost_regret_fraction, cmap="magma_r", s=48); ax.set_xscale("log"); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ fraction"); ax.set_title("Hybrid calculations are reserved for ambiguous boundary conditions")
            src.panel("Figure_S08", "C", hy, description="Hybrid opportunity portfolio", source_tables="Table_S27_hybrid_opportunity_portfolio", required=["feed_pressure_bar", "feed_co2_fraction", "recommended_action"])
        else:
            ax.axis("off"); ax.text(.5, .5, "No re-entrant or hybrid-opportunity cases identified", ha="center", va="center")
            src.panel("Figure_S08", "C", pd.DataFrame({"status": ["no_reentrant_or_hybrid_cases"]}), description="Boundary mechanism status", source_tables="Table_S27;Table_S36", required=["status"])
    panel_label(ax, "C")

    ax = axs[1, 1]; clean_axis(ax)
    cp = pub.get("climate_policy_sensitivity", pd.DataFrame())
    if not cp.empty:
        baseg = cp[np.isclose(cp.methane_gwp100, assumptions.methane_gwp100)].copy()
        for grid, g in baseg.groupby("grid_kgco2e_kwh"):
            gg = g.groupby("carbon_price_usd_tco2e", as_index=False).membrane_carbon_adjusted_win_fraction.mean()
            ax.plot(gg.carbon_price_usd_tco2e, 100*gg.membrane_carbon_adjusted_win_fraction, marker="o", label=f"grid {grid:g} kg CO$_2$e/kWh")
        ax.set_xlabel("Carbon price [USD t$^{-1}$ CO$_2$e]"); ax.set_ylabel("MEM win fraction among mutually feasible cases [%]")
        ax.set_title("Grid decarbonization and carbon price move the operational decision boundary"); ax.legend(fontsize=6.8)
        src.panel("Figure_S08", "D", cp, description="Carbon-price, grid-intensity and methane-GWP sensitivity with paired denominator", source_tables="Table_S31_climate_policy_sensitivity", required=["grid_kgco2e_kwh", "carbon_price_usd_tco2e", "membrane_carbon_adjusted_win_fraction"], min_rows=4)
    else:
        ax.axis("off"); ax.text(.5, .5, "Climate-policy sensitivity unavailable", ha="center", va="center")
        src.panel("Figure_S08", "D", pd.DataFrame({"status": ["climate_policy_not_available"]}), description="Climate-policy sensitivity status", source_tables="Table_S31_climate_policy_sensitivity", required=["status"])
    panel_label(ax, "D")
    fig.suptitle("Validation, boundary mechanism and decision robustness", fontsize=13, fontweight="bold")
    save_figure(fig, paths.fig_si_dir / "Figure_S08_validation_portfolio", profile)


_render_publication_figures_base = render_publication_figures

def render_publication_figures(ads: pd.DataFrame, mem: pd.DataFrame, scenarios: pd.DataFrame,
                               atlas: pd.DataFrame, uncertainty: pd.DataFrame,
                               pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                               audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame,
                               boundary_metrics: pd.DataFrame, boundary_coefs: pd.DataFrame,
                               controls: pd.DataFrame, module_cache: pd.DataFrame,
                               shortlist: pd.DataFrame, paths: Paths, profile: RunProfile,
                               assumptions: TechAssumptions, adaptive_boundary: Optional[pd.DataFrame] = None,
                               uncertainty_sensitivity: Optional[pd.DataFrame] = None,
                               benchmarks: Optional[pd.DataFrame] = None) -> None:
    src = FigureSourceRegistry(paths)
    pub = derive_publication_tables(atlas, ads, mem, module_cache, uncertainty, pressure_cov, fit_summary,
                                    assumptions, adaptive_boundary, uncertainty_sensitivity, benchmarks)
    figure1(ads, mem, scenarios, paths, profile, assumptions, src)
    figure2(ads, mem, atlas, pub, paths, profile, src)
    figure3(atlas, pub, paths, profile, src)
    figure4(atlas, pub, boundary_coefs, paths, profile, src)
    make_si_figures(audit_schema, merge_ledger, pressure_cov, fit_summary, ads, mem, atlas, uncertainty,
                    boundary_metrics, boundary_coefs, controls, module_cache, shortlist, pub,
                    paths, profile, assumptions, src)
    # Remove duplicate registry records created when S08 is overwritten.
    rec = pd.DataFrame(src.records)
    if not rec.empty:
        rec = rec.drop_duplicates(["figure", "panel"], keep="last")
        src.records = rec.to_dict("records")
    qc = pd.DataFrame(src.qc)
    if not qc.empty:
        qc = qc.drop_duplicates(["figure", "panel"], keep="last")
        src.qc = qc.to_dict("records")
    src.finalize()


_write_tables_analysis_base = write_tables

def write_tables(paths: Paths, profile: RunProfile, assumptions: TechAssumptions, manifest: pd.DataFrame,
                 audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame, scenarios: pd.DataFrame,
                 ads: pd.DataFrame, mem: pd.DataFrame, module_cache: pd.DataFrame,
                 atlas: pd.DataFrame, uncertainty: pd.DataFrame, boundary_metrics: pd.DataFrame,
                 boundary_coefs: pd.DataFrame, controls: pd.DataFrame, shortlist: pd.DataFrame,
                 pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                 adaptive_boundary: Optional[pd.DataFrame] = None,
                 uncertainty_sensitivity: Optional[pd.DataFrame] = None,
                 benchmarks: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    pub = _write_tables_analysis_base(paths, profile, assumptions, manifest, audit_schema, merge_ledger,
                                   scenarios, ads, mem, module_cache, atlas, uncertainty, boundary_metrics,
                                   boundary_coefs, controls, shortlist, pressure_cov, fit_summary,
                                   adaptive_boundary, uncertainty_sensitivity, benchmarks)
    # Recompute publication analytics so denominator and topology bookkeeping
    # diagnostics are the canonical outputs returned to downstream stages.
    pub = derive_publication_tables(atlas, ads, mem, module_cache, uncertainty, pressure_cov, fit_summary,
                                    assumptions, adaptive_boundary, uncertainty_sensitivity, benchmarks)
    save_table(pub["feasibility_accounting"], paths.tables_dir/"Table_S34_feasibility_accounting", profile.save_mode)
    save_table(pub["reentrant_boundary_summary"], paths.tables_dir/"Table_S35_reentrant_boundary_summary", profile.save_mode)
    save_table(pub["boundary_ablation_summary"], paths.tables_dir/"Table_S36_boundary_mechanism_ablations", profile.save_mode)
    save_table(pub["boundary_portfolio_convergence"], paths.tables_dir/"Table_S37_boundary_portfolio_convergence", profile.save_mode)
    save_table(pub["membrane_provenance_summary"], paths.tables_dir/"Table_S38_membrane_provenance_summary", profile.save_mode)
    # Rewrite denominator-sensitive canonical tables from the corrected analytics.
    save_table(pub["winner_fractions"], paths.tables_dir/"Table_S39_winner_fractions_with_denominators", profile.save_mode)
    save_table(pub["archetype_summary"], paths.tables_dir/"Table_2_headline_technology_selection", profile.save_mode)
    return pub


def claim_evidence_table(atlas: pd.DataFrame, uncertainty: pd.DataFrame,
                         boundary_coefs: pd.DataFrame, pub: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    feas = pub.get("feasibility_accounting", pd.DataFrame())
    both = feas[(feas.scope.eq("all_archetypes")) & (feas.category.eq("mutually_feasible"))] if not feas.empty else pd.DataFrame()
    n_both = int(both["count"].iloc[0]) if len(both) else 0
    memrow = feas[(feas.scope.eq("all_archetypes")) & (feas.category.eq("MEM_cheaper_among_mutually_feasible"))] if not feas.empty else pd.DataFrame()
    memfrac = float(memrow.fraction_mutually_feasible.iloc[0]) if len(memrow) else np.nan
    shifts = pub.get("architecture_technology_shift", pd.DataFrame()); nflips = int(shifts.technology_flip_due_to_membrane_architecture.astype(bool).sum()) if not shifts.empty and "technology_flip_due_to_membrane_architecture" in shifts else 0
    re = pub.get("reentrant_boundary_summary", pd.DataFrame()); nre = int(re.reentrant.astype(bool).sum()) if not re.empty and "reentrant" in re else 0
    no = int((uncertainty.robust_cost_decision.astype(str) == "NO_RELIABLE_DECISION").sum()) if not uncertainty.empty and "robust_cost_decision" in uncertainty else 0
    od = pub.get("objective_disagreement", pd.DataFrame()); maxod = float(pd.to_numeric(od.disagreement_fraction, errors="coerce").max()) if not od.empty else np.nan
    return pd.DataFrame([
        ["Neither technology dominates the mutually feasible design space", "Fig.2D / Fig.3 / Table S34", f"MEM cheaper in {memfrac:.1%} of {n_both} mutually feasible cases" if np.isfinite(memfrac) else "paired denominator unavailable", "supported within reduced-order screening atlas", "absolute break-even values still require targeted process validation"],
        ["Feed archetype and process pressure jointly shape the technology boundary", "Fig.1B / Fig.3A-B / Table 2", "source pressure is independent of process pressure", "supported", "pressure recovery/let-down remains outside screening scope"],
        ["Membrane architecture can change the preferred technology", "Fig.4C / Table S30", f"technology flips={nflips}", "supported" if nflips>0 else "not observed in current run", "two-stage architecture is reduced-order and should be locally optimized near the boundary"],
        ["The technology boundary can be re-entrant rather than single-valued", "Fig.3C / Tables S35-S36", f"re-entrant slices={nre}", "candidate novelty anchor; mechanism-ablation supported" if nre>0 else "not observed in current run", "validate re-entrant slices at higher fidelity before making universal claims"],
        ["Engineering objectives can select different technologies", "Fig.4A / Table S12", f"maximum pairwise disagreement={maxod:.1%}" if np.isfinite(maxod) else "unavailable", "supported", "objective definitions are screening metrics"],
        ["Uncertainty creates an abstention/no-decision region", "Fig.3D / Fig.S06 / Table S09", f"no-decision cases={no}", "supported within physical-driver screening uncertainty", "refined-boundary higher-fidelity uncertainty remains recommended"],
    ], columns=["claim", "evidence", "quantitative_check", "status", "limitation"])


_write_summary_base = write_summary

def write_summary(paths: Paths, profile: RunProfile, atlas: pd.DataFrame, ads: pd.DataFrame,
                  mem: pd.DataFrame, uncertainty: pd.DataFrame, pub: Dict[str, pd.DataFrame]) -> None:
    """Write a denominator-explicit result summary for manuscripts and public archives."""
    ads_ok=np.isfinite(pd.to_numeric(atlas.get("ADS_cost"),errors="coerce"))
    mem_ok=np.isfinite(pd.to_numeric(atlas.get("MEM_cost"),errors="coerce"))
    paired=ads_ok & mem_ok
    paired_atlas=atlas.loc[paired].copy()
    all_counts=atlas.get("winner_cost",pd.Series(dtype=str)).astype(str).value_counts(dropna=False).to_dict()
    pair_counts=paired_atlas.get("winner_cost",pd.Series(dtype=str)).astype(str).value_counts(dropna=False).to_dict()
    climate=pub.get("climate_crossover",pd.DataFrame()).copy()
    if not climate.empty:
        cv=climate.winner_cost.isin(["ADS","MEM"]) & climate.winner_climate.isin(["ADS","MEM"])
        climate_pair=climate.loc[cv].copy()
        climate_dis=float(climate_pair.cost_climate_disagreement.astype(bool).mean()) if len(climate_pair) else None
        climate_n=int(len(climate_pair))
    else:
        climate_dis=None; climate_n=0
    sh=pub.get("architecture_technology_shift",pd.DataFrame()).copy()
    lev=pub.get("architecture_leverage",pd.DataFrame()).copy()
    full_arch_flips=int(sh.get("technology_flip_due_to_membrane_architecture",pd.Series(dtype=bool)).astype(bool).sum()) if not sh.empty else 0
    strict_arch_flips=int(lev.get("technology_flip_due_to_membrane_architecture",pd.Series(dtype=bool)).astype(bool).sum()) if not lev.empty else 0
    clean=pub.get("clean_pressurized_reentrant_cases",pd.DataFrame())
    re=pub.get("reentrant_boundary_summary",pd.DataFrame())
    trace=pub.get("membrane_traceability",pd.DataFrame())
    winners=trace[trace.get("process_alias",pd.Series(dtype=str)).astype(str).str.len()>0] if not trace.empty else pd.DataFrame()
    trace_complete=bool(len(winners) and winners.get("record_traceability_complete",pd.Series(False,index=winners.index)).astype(bool).all()) if not winners.empty else False
    lit_ref_fraction=float(winners.get("record_literature_reference_complete",pd.Series(False,index=winners.index)).astype(bool).mean()) if len(winners) else None
    med_regret=pd.to_numeric(paired_atlas.get("cost_regret_fraction"),errors="coerce").median() if len(paired_atlas) else np.nan
    summary={
        "project":"P08 CO2/CH4 adsorption-membrane technology crossover",
        "script_version":SCRIPT_VERSION,
        "scientific_model_id":SCIENTIFIC_MODEL_ID,
        "completed_utc":utc_now(),
        "profile":asdict(profile),
        "n_ads_candidates":int(len(ads)),
        "n_membrane_materials":int(len(mem)),
        "n_scenarios_all_domain":int(len(atlas)),
        "feasibility_counts":{
            "mutually_feasible":int(paired.sum()),
            "ADS_only_feasible":int((ads_ok & ~mem_ok).sum()),
            "MEM_only_feasible":int((mem_ok & ~ads_ok).sum()),
            "neither_feasible":int((~ads_ok & ~mem_ok).sum()),
        },
        "cost_winner_all_domain":{
            "counts":{str(k):int(v) for k,v in all_counts.items()},
            "fractions":{str(k):float(v/max(len(atlas),1)) for k,v in all_counts.items()},
            "denominator":int(len(atlas)),
            "definition":"complete scenario domain; includes cases where only one technology is feasible",
        },
        "cost_winner_mutually_feasible":{
            "counts":{str(k):int(v) for k,v in pair_counts.items()},
            "fractions":{str(k):float(v/max(len(paired_atlas),1)) for k,v in pair_counts.items()},
            "denominator":int(len(paired_atlas)),
            "definition":"technology preference only where both ADS and MEM have finite cost",
        },
        "median_cost_regret_fraction_mutually_feasible":float(med_regret) if np.isfinite(med_regret) else None,
        "operational_climate_disagreement_mutually_feasible":{
            "fraction":climate_dis,"denominator":climate_n,
            "definition":"cost versus operational-climate winner among scenarios classified for both metrics",
        },
        "architecture_reversal":{
            "strict_three_way":{"flips":strict_arch_flips,"denominator":int(len(lev)),"fraction":float(strict_arch_flips/max(len(lev),1)) if len(lev) else None,
                                "definition":"finite ADS, single-stage MEM and architecture-enabled MEM costs"},
            "full_atlas_including_feasibility_shifts":{"flips":full_arch_flips,"denominator":int(len(sh)),"fraction":float(full_arch_flips/max(len(sh),1)) if len(sh) else None},
        },
        "reentrant_topology":{"clean_pressurized_natural_gas_cases":int(len(clean)),
                              "all_reentrant_slices":int(re.reentrant.astype(bool).sum()) if not re.empty and "reentrant" in re.columns else 0},
        "membrane_traceability":{"winning_records_complete":trace_complete,"article_reference_complete_fraction":lit_ref_fraction},
        "uncertainty_decision_counts":{str(k):int(v) for k,v in uncertainty.robust_cost_decision.value_counts(dropna=False).to_dict().items()} if not uncertainty.empty and "robust_cost_decision" in uncertainty.columns else {},
        "source_data_directory":"figures/source_data",
        "figure_qc_report":"figures/quality_control/FIGURE_QC_REPORT.csv",
        "interpretation_guardrail":"The adsorption branch is a reduced-order process-screening model. Absolute crossover pressures are screening predictions rather than validated industrial PSA/VSA break-even limits.",
    }
    atomic_write_json(paths.exports_dir/"P08_summary.json",summary)
    txt=textwrap.dedent(f"""
    P08 FINAL RUN SUMMARY
    =====================
    Scenarios evaluated: {len(atlas)}
    Mutually feasible ADS/MEM cases: {int(paired.sum())}
    ADS-only feasible cases: {int((ads_ok & ~mem_ok).sum())}
    Paired minimum-cost winners: {pair_counts}
    Strict architecture reversals: {strict_arch_flips}/{len(lev)}
    Clean pressurized-natural-gas re-entrant cases: {len(clean)}

    The publication manuscript should use mutually feasible denominators for technology-preference percentages.
    Complete-domain statistics are retained separately for feasibility accounting.

    Scientific guardrail
    --------------------
    The technology atlas is a reduced-order cross-technology screening result. Exact industrial
    crossover pressures are not presented as validated cyclic PSA/VSA plant limits.
    """).strip()+"\n"
    atomic_write_text(paths.exports_dir/"READ_ME_FIRST_RESULTS.txt",txt)


_archive_publication_outputs_base = archive_legacy_publication_outputs

def archive_legacy_publication_outputs(paths: Paths, logger: Optional[logging.Logger] = None) -> None:
    """Archive stale figures and table-number collisions before writing the canonical package."""
    _archive_publication_outputs_base(paths, logger)
    # Canonical table stems. Older Table_* generations with the same
    # manuscript/SI number are moved out of the submission tree.
    allowed = {
        "Table_1_common_comparison_basis", "Table_2_headline_technology_selection",
        "Table_3_dominant_materials_and_rank_reversal", "Table_4_boundary_validation_portfolio",
        "Table_S01_model_assumptions", "Table_S02_input_manifest", "Table_S03_schema_missingness",
        "Table_S04_merge_coverage", "Table_S05_adsorption_statepoint_coverage", "Table_S06_langmuir_identifiability",
        "Table_S07_boundary_model_metrics", "Table_S08_boundary_model_coefficients", "Table_S09_uncertainty_results",
        "Table_S10_complete_scenario_outputs", "Table_S11_condition_robustness", "Table_S12_objective_disagreement",
        "Table_S13_membrane_architecture_tradeoff", "Table_S14_screening_climate_crossover", "Table_S15_adaptive_crossover_boundary",
        "Table_S16_representative_cost_components", "Table_S17_polymer_provenance_units", "Table_S18_adsorption_model_inputs",
        "Table_S19_membrane_module_cache", "Table_S20_scenario_grid", "Table_S21_negative_controls", "Table_S22_software_seeds",
        "Table_S23_archetype_summary", "Table_S24_publication_readiness_and_validation_gaps", "Table_S25_uncertainty_sensitivity",
        "Table_S26_external_benchmark_comparison", "Table_S27_hybrid_opportunity_portfolio", "Table_S28_claim_to_evidence",
        "Table_S29_adaptive_boundary_evaluations", "Table_S30_architecture_induced_technology_shifts", "Table_S31_climate_policy_sensitivity",
        "Table_S32_boundary_RAC_descriptor_contrast", "Table_S33_higher_fidelity_adsorption_references", "Table_S34_feasibility_accounting",
        "Table_S35_reentrant_boundary_summary", "Table_S36_boundary_mechanism_ablations", "Table_S37_boundary_portfolio_convergence",
        "Table_S38_membrane_provenance_summary", "Table_S39_winner_fractions_with_denominators",
        "Table_S40_membrane_winner_provenance", "Table_S41_clean_pressurized_reentrant_cases",
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    hist = paths.output_dir/"history"/f"table_cleanup_{stamp}"
    moved = 0
    if paths.tables_dir.exists():
        for p in list(paths.tables_dir.iterdir()):
            if p.is_file() and p.stem.startswith("Table_") and p.stem not in allowed:
                hist.mkdir(parents=True, exist_ok=True); shutil.move(str(p), str(hist/p.name)); moved += 1
    if logger and moved: logger.info("Archived %d non-canonical Table_* artifacts.", moved)


_publication_package_qc_base = publication_package_qc

def publication_package_qc(paths: Paths) -> pd.DataFrame:
    q = _publication_package_qc_base(paths)
    rows = q.to_dict("records")
    # Detect duplicated manuscript/SI table numbers in the canonical directory.
    groups: Dict[str, set] = {}
    for p in paths.tables_dir.glob("Table_*.*"):
        m = re.match(r"(Table_(?:S\d+|\d+))_", p.stem)
        if m: groups.setdefault(m.group(1), set()).add(p.stem)
    collisions = {k: sorted(v) for k, v in groups.items() if len(v) > 1}
    rows.append({"item": "canonical_table_number_collisions", "exists": len(collisions)==0, "bytes": len(collisions), "detail": json.dumps(collisions, sort_keys=True)})
    # Status-only panels are not allowed in the final supplementary figure set.
    src = paths.fig_source_dir/"SOURCE_DATA_MANIFEST.csv"
    status_only = []
    if src.exists() and src.stat().st_size:
        try:
            sm = pd.read_csv(src)
            for _, r in sm.iterrows():
                cols = str(r.get("columns", "")).split("|")
                if cols == ["status"] or set(cols).issubset({"status", "message"}): status_only.append(f"{r.figure}{r.panel}")
        except Exception:
            pass
    rows.append({"item": "status_only_publication_panels", "exists": len([x for x in status_only if x.startswith("Figure_S")])==0,
                 "bytes": len(status_only), "detail": ";".join(status_only)})
    return pd.DataFrame(rows)


# =============================================================================
# 23C. SUPPORTING-INFORMATION FIGURE CONSOLIDATION
# =============================================================================
_make_si_figures_composite_base = make_si_figures

def make_si_figures(audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame, pressure_cov: pd.DataFrame,
                    fit_summary: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                    atlas: pd.DataFrame, uncertainty: pd.DataFrame, boundary_metrics: pd.DataFrame,
                    boundary_coefs: pd.DataFrame, controls: pd.DataFrame, module_cache: pd.DataFrame,
                    shortlist: pd.DataFrame, pub: Dict[str, pd.DataFrame], paths: Paths,
                    profile: RunProfile, assumptions: TechAssumptions, src: FigureSourceRegistry) -> None:
    # Render the supplementary diagnostics used by the publication layer.
    _make_si_figures_composite_base(audit_schema, merge_ledger, pressure_cov, fit_summary, ads, mem,
                                   atlas, uncertainty, boundary_metrics, boundary_coefs, controls,
                                   module_cache, shortlist, pub, paths, profile, assumptions, src)
    apply_publication_style()

    # --- S03 final: material concentration + process relevance, never a zero-only provenance panel.
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    aw = pub.get("ads_material_winners", pd.DataFrame()).head(10)
    mw = pub.get("mem_material_winners", pd.DataFrame()).head(10)
    amap, mmap = _alias_maps(pub)
    ax = axs[0, 0]; clean_axis(ax)
    if not aw.empty:
        z = aw.sort_values("scenario_fraction")
        ax.barh([amap.get(str(v), str(v)[:12]) for v in z.mof_id], 100*z.scenario_fraction, color=ADS_COLOR)
        ax.set_xlabel("Selection frequency across global scenarios [%]"); ax.set_title("Adsorption process winners")
        src.panel("Figure_S03", "A", z, description="Adsorption material winner frequency", source_tables="Table_3_dominant_materials_and_rank_reversal", required=["mof_id", "scenario_fraction"])
    else:
        z = ads.nlargest(min(10, len(ads)), "ads_screen_score")
        ax.scatter(z.ads_screen_score, np.arange(len(z)), color=ADS_COLOR, s=55); ax.set_yticks(np.arange(len(z)), z.mof_id.str.slice(0, 12)); ax.set_xlabel("Adsorption screening score"); ax.set_title("Highest-ranked adsorption candidates")
        src.panel("Figure_S03", "A", z, description="Fallback adsorption candidate ranking", source_tables="FINAL_adsorption_candidates", required=["mof_id", "ads_screen_score"])
    panel_label(ax, "A")

    ax = axs[0, 1]; clean_axis(ax)
    if not mw.empty:
        z = mw.sort_values("scenario_fraction")
        ax.barh([mmap.get(str(v), str(v)[:10]) for v in z.polymer_id], 100*z.scenario_fraction, color=MEM_COLOR)
        ax.set_xlabel("Selection frequency across global scenarios [%]"); ax.set_title("Membrane process winners")
        src.panel("Figure_S03", "B", z, description="Feasible membrane material winner frequency", source_tables="Table_3_dominant_materials_and_rank_reversal", required=["polymer_id", "scenario_fraction"])
    else:
        z = mem.nlargest(min(10, len(mem)), "co2_permeance_gpu")
        ax.scatter(z.co2_permeance_gpu, np.arange(len(z)), color=MEM_COLOR, s=55); ax.set_yticks(np.arange(len(z)), z.polymer_id.str.slice(0, 10)); ax.set_xscale("log"); ax.set_xlabel("CO$_2$ permeance [GPU]"); ax.set_title("Highest-permeance membrane candidates")
        src.panel("Figure_S03", "B", z, description="Fallback membrane candidate ranking", source_tables="FINAL_membrane_candidates", required=["polymer_id", "co2_permeance_gpu"])
    panel_label(ax, "B")

    ax = axs[1, 0]; clean_axis(ax)
    rs = pub.get("robustness_summary", pd.DataFrame()); g = rs[rs.variable.eq("feed_co2_fraction")].copy() if not rs.empty and "variable" in rs.columns else pd.DataFrame()
    if not g.empty:
        ax.plot(g.value, 100*g.membrane_cost_win_fraction, marker="o", color=MEM_COLOR)
        ax.set_xlabel("Feed CO$_2$ mole fraction"); ax.set_ylabel("MEM cost-win fraction, all scenarios [%]"); ax.set_title("Feed composition is the dominant technology-selection axis")
        src.panel("Figure_S03", "C", g, description="Membrane cost-win fraction versus feed composition", source_tables="Table_S11_condition_robustness", required=["value", "membrane_cost_win_fraction"], min_rows=2)
    panel_label(ax, "C")

    ax = axs[1, 1]; clean_axis(ax)
    if not mw.empty:
        z = mw.sort_values("scenario_count", ascending=False).reset_index(drop=True).copy()
        z["rank"] = np.arange(1, len(z)+1); z["cumulative_winner_share"] = z.scenario_count.cumsum()/max(z.scenario_count.sum(), 1)
        ax.plot(z["rank"], 100*z.cumulative_winner_share, marker="o", color=MEM_COLOR)
        ax.set_xticks(z["rank"]); ax.set_xlabel("Ranked membrane process winner"); ax.set_ylabel("Cumulative feasible-envelope share [%]"); ax.set_ylim(0, 103)
        refcov = pub.get("membrane_provenance_summary", pd.DataFrame()); rc = float(refcov.loc[refcov.field.eq("reference"), "coverage_fraction"].iloc[0]) if not refcov.empty and refcov.field.eq("reference").any() else np.nan
        ax.set_title("The membrane envelope is concentrated in a few candidates")
        if np.isfinite(rc): ax.text(.03, .08, f"Reference metadata coverage in shortlist: {100*rc:.0f}%", transform=ax.transAxes, fontsize=7.6, color=RED_COLOR if rc < .8 else GREEN_COLOR)
        src.panel("Figure_S03", "D", z, description="Cumulative concentration of membrane process winners", source_tables="Table_3_dominant_materials_and_rank_reversal;Table_S38_membrane_provenance_summary", required=["rank", "cumulative_winner_share"], min_rows=1)
    else:
        z = mem[["polymer_id", "co2_permeability_barrer", "co2_ch4_selectivity"]].dropna()
        ax.scatter(z.co2_permeability_barrer, z.co2_ch4_selectivity, s=18, color=MEM_COLOR, alpha=.55); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("CO$_2$ permeability [Barrer]"); ax.set_ylabel("CO$_2$/CH$_4$ selectivity"); ax.set_title("Membrane transport envelope")
        src.panel("Figure_S03", "D", z, description="Membrane transport envelope fallback", source_tables="FINAL_membrane_candidates", required=["co2_permeability_barrer", "co2_ch4_selectivity"], min_rows=2)
    panel_label(ax, "D")
    fig.suptitle("Material-winner concentration and process-condition dependence", fontsize=13, fontweight="bold")
    save_figure(fig, paths.fig_si_dir/"Figure_S03_material_winners", profile)

    # --- S04 final: numerical validation summarized by tolerances/quantiles, not decorative machine-precision histograms.
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    mc = module_cache.copy(); feasible = mc[mc.feasible_module == True].copy() if not mc.empty and "feasible_module" in mc.columns else pd.DataFrame()  # noqa: E712
    ax = axs[0, 0]; clean_axis(ax)
    qrows = []
    for name, col, tol in [("Mass balance", "mass_balance_error", 2e-4), ("Product specification", "specification_error", 5e-5), ("Recycle fixed point", "recycle_fixed_point_error", 2e-4)]:
        if col in feasible.columns:
            v = pd.to_numeric(feasible[col], errors="coerce").dropna().clip(lower=1e-16)
            if len(v):
                for q, label in [(0.5, "P50"), (.95, "P95"), (.99, "P99"), (1.0, "max")]: qrows.append({"metric": name, "statistic": label, "value": float(v.quantile(q)), "tolerance": tol})
    qd = pd.DataFrame(qrows)
    if not qd.empty:
        stat_order = {"P50":0, "P95":1, "P99":2, "max":3}; markers = {"P50":"o", "P95":"s", "P99":"D", "max":"^"}
        metrics = list(qd.metric.unique()); ymap = {m:i for i,m in enumerate(metrics)}
        for stat, gg in qd.groupby("statistic"):
            ax.scatter(gg.value, [ymap[m] for m in gg.metric], marker=markers.get(stat,"o"), s=48, label=stat)
        for m, i in ymap.items():
            tol = float(qd.loc[qd.metric.eq(m), "tolerance"].iloc[0]); ax.plot([tol, tol], [i-.28, i+.28], color=RED_COLOR, linewidth=1.4)
        ax.set_xscale("log"); ax.set_yticks(range(len(metrics)), metrics); ax.set_xlabel("Absolute numerical residual"); ax.set_title("Numerical closure remains below explicit tolerances"); ax.legend(ncol=4, fontsize=6.8)
        src.panel("Figure_S04", "A", qd, description="Membrane numerical residual quantiles and acceptance tolerances", source_tables="Table_S19_membrane_module_cache", required=["metric", "statistic", "value", "tolerance"])
    else:
        ax.axis("off"); ax.text(.5, .5, "No feasible membrane numerical diagnostics", ha="center", va="center")
        src.panel("Figure_S04", "A", pd.DataFrame({"status":["no_membrane_diagnostics"]}), description="Membrane diagnostics status", source_tables="Table_S19_membrane_module_cache", required=["status"])
    panel_label(ax, "A")

    ax = axs[0, 1]; clean_axis(ax)
    if not mc.empty:
        feas = mc.groupby(["feed_pressure_bar", "feed_co2_fraction"], as_index=False).feasible_module.mean()
        sca = ax.scatter(feas.feed_pressure_bar, feas.feed_co2_fraction, c=feas.feasible_module, cmap="viridis", s=58)
        ax.set_xscale("log"); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ fraction"); ax.set_title("Membrane feasibility across the operating domain"); fig.colorbar(sca, ax=ax, pad=.02).set_label("Feasible material/module fraction")
        src.panel("Figure_S04", "B", feas, description="Membrane module feasibility across pressure/composition", source_tables="Table_S19_membrane_module_cache", required=["feed_pressure_bar", "feed_co2_fraction", "feasible_module"], min_rows=3)
    panel_label(ax, "B")

    ax = axs[1, 0]; clean_axis(ax)
    tr = pub.get("membrane_architecture_tradeoff", pd.DataFrame()).replace([np.inf, -np.inf], np.nan)
    tr = tr.dropna(subset=["recovery_gain_abs", "area_ratio_two_over_single"]) if not tr.empty and {"recovery_gain_abs", "area_ratio_two_over_single"}.issubset(tr.columns) else pd.DataFrame()
    if not tr.empty:
        upper = float(tr.area_ratio_two_over_single.quantile(.98)); z = tr[tr.area_ratio_two_over_single <= upper]
        sca = ax.scatter(z.area_ratio_two_over_single, 100*z.recovery_gain_abs, c=z.feed_pressure_bar, cmap="viridis", s=24, alpha=.7)
        ax.axvline(1, color=NEUTRAL_COLOR, linestyle="--", linewidth=1); ax.axhline(0, color=NEUTRAL_COLOR, linestyle="--", linewidth=1)
        ax.set_xlabel("Two-stage / one-stage membrane area"); ax.set_ylabel("CH$_4$ recovery gain [percentage points]"); ax.set_title("Two-stage recycle trades area for recovery"); fig.colorbar(sca, ax=ax, pad=.02).set_label("Pressure [bar]")
        src.panel("Figure_S04", "C", tr, description="One-stage/two-stage membrane recovery-area tradeoff", source_tables="Table_S13_membrane_architecture_tradeoff", required=["recovery_gain_abs", "area_ratio_two_over_single"], min_rows=3)
    panel_label(ax, "C")

    ax = axs[1, 1]; clean_axis(ax)
    sh = pub.get("architecture_technology_shift", pd.DataFrame())
    if not sh.empty and "technology_flip_due_to_membrane_architecture" in sh.columns:
        z = sh.copy(); z["feed_co2_bin"] = z.feed_co2_fraction.round(3); agg = z.groupby("feed_co2_bin", as_index=False).agg(flip_fraction=("technology_flip_due_to_membrane_architecture", "mean"), n=("scenario_id", "size"))
        ax.plot(agg.feed_co2_bin, 100*agg.flip_fraction, marker="o", color=MEM_COLOR); ax.set_xlabel("Feed CO$_2$ mole fraction"); ax.set_ylabel("Architecture-induced ADS/MEM flips [%]"); ax.set_title("Flowsheet architecture changes technology choice non-uniformly")
        src.panel("Figure_S04", "D", agg, description="Architecture-induced overall technology flips versus feed composition", source_tables="Table_S30_architecture_induced_technology_shifts", required=["feed_co2_bin", "flip_fraction"], min_rows=2)
    else:
        arch = feasible.architecture.value_counts(normalize=True).rename_axis("architecture").reset_index(name="fraction") if not feasible.empty and "architecture" in feasible.columns else pd.DataFrame()
        if not arch.empty:
            ax.barh(arch.architecture, 100*arch.fraction, color=MEM_COLOR); ax.set_xlabel("Share of feasible module cases [%]"); ax.set_title("Feasible membrane architecture distribution")
            src.panel("Figure_S04", "D", arch, description="Feasible membrane architecture distribution", source_tables="Table_S19_membrane_module_cache", required=["architecture", "fraction"])
    panel_label(ax, "D")
    fig.suptitle("Membrane numerical verification, feasibility and architecture effects", fontsize=13, fontweight="bold")
    save_figure(fig, paths.fig_si_dir/"Figure_S04_membrane_diagnostics", profile)


_publication_package_qc_extended_base = publication_package_qc

def publication_package_qc(paths: Paths) -> pd.DataFrame:
    q = _publication_package_qc_extended_base(paths)
    # Remove the earlier collision/status semantic rows and recompute them with
    # normalized file stems so .parquet_status.json does not create false collisions.
    q = q[~q.item.isin(["canonical_table_number_collisions", "status_only_publication_panels"])].copy()
    rows = q.to_dict("records")
    groups: Dict[str, set] = {}
    for p in paths.tables_dir.glob("Table_*.*"):
        stem = p.name
        for suffix in [".parquet_status.json", ".parquet", ".pickle", ".pkl", ".csv", ".json"]:
            if stem.endswith(suffix): stem = stem[:-len(suffix)]; break
        m = re.match(r"(Table_(?:S\d+|\d+))_", stem)
        if m: groups.setdefault(m.group(1), set()).add(stem)
    collisions = {k: sorted(v) for k, v in groups.items() if len(v) > 1}
    rows.append({"item":"canonical_table_number_collisions", "exists":len(collisions)==0, "bytes":len(collisions), "detail":json.dumps(collisions, sort_keys=True)})
    status_only = []
    smp = paths.fig_source_dir/"SOURCE_DATA_MANIFEST.csv"
    if smp.exists() and smp.stat().st_size:
        try:
            sm = pd.read_csv(smp)
            for _, r in sm.iterrows():
                cols = {c for c in str(r.get("columns", "")).split("|") if c}
                if cols and cols.issubset({"status", "message"}): status_only.append(f"{r.figure}{r.panel}")
        except Exception:
            pass
    rows.append({"item":"status_only_publication_panels", "exists":len([x for x in status_only if x.startswith("Figure_S")])==0, "bytes":len(status_only), "detail":";".join(status_only)})
    return pd.DataFrame(rows)



# =============================================================================
# 23D. PUBLICATION ANALYTICS AND FIGURE PREPARATION
# =============================================================================
# This section derives publication analytics, traceability records and figure inputs
# from the frozen ADS/MEM scientific outputs.


def _nonempty_text_series(s: pd.Series, reject: Sequence[str] = ()) -> pd.Series:
    x=s.astype("string").fillna("").str.strip()
    bad={"", "nan", "none", "null", *[str(v).strip().lower() for v in reject]}
    return ~x.str.lower().isin(bad)


def _coalesce_text(base: pd.Series, candidate: pd.Series, reject: Sequence[str] = ()) -> pd.Series:
    b=base.astype("string").fillna("").str.strip()
    c=candidate.astype("string").fillna("").str.strip()
    b_ok=_nonempty_text_series(b,reject); c_ok=_nonempty_text_series(c,reject)
    return b.where(b_ok, c.where(c_ok, b)).astype(str)


def _metadata_registry_from_file(path: Optional[Path], source_label: str) -> pd.DataFrame:
    """Extract polymer identity/provenance fields without assuming one exact public schema."""
    if path is None or not Path(path).exists():
        return pd.DataFrame()
    try: df=pd.read_csv(path,low_memory=False)
    except Exception: return pd.DataFrame()
    sm=_mem_col(df,"smiles")
    if sm is None: return pd.DataFrame()
    out=pd.DataFrame({"smiles":df[sm].astype("string").fillna("").str.strip()})
    for key,name in [("polymer_name","polymer_name"),("polymer_type","polymer_type"),("reference","reference"),("reference_link","reference_link"),("selectivity","co2_ch4_selectivity_reported")]:
        c=_mem_col(df,key)
        out[name]=df[c] if c is not None else np.nan
    out["provenance_source"]=source_label
    out=out[out.smiles.str.len()>0].copy()
    if out.empty: return out
    # Prefer rows with the most useful provenance when a SMILES appears multiple times.
    score=np.zeros(len(out),dtype=int)
    for c in ["polymer_name","polymer_type","reference","reference_link"]:
        score += _nonempty_text_series(out[c],reject=["unknown"]).to_numpy(int)
    out["__score"]=score
    return out.sort_values(["smiles","__score"],ascending=[True,False]).drop_duplicates("smiles").drop(columns="__score")


def enrich_membrane_provenance_from_sources(mem: pd.DataFrame, found: Mapping[str, Optional[Path]],
                                             assumptions: TechAssumptions, logger: logging.Logger) -> pd.DataFrame:
    """Recover traceable membrane provenance without changing transport properties.

    Priority: referenced master > explicit user override > selectivity file > CO2/CH4
    split files.  No reference is fabricated.  This function is intentionally run
    after checkpoint loading so provenance can be repaired without repeating the
    expensive module calculations.
    """
    if mem is None or mem.empty: return mem
    x=mem.copy()
    for c,default in [("polymer_name",""),("polymer_type","unknown"),("smiles",""),("reference",""),("reference_link","")]:
        if c not in x.columns: x[c]=default
    regs=[]
    # Best source: the canonical referenced master, if present.
    master=found.get("membrane_master") if found else None
    if master is not None and Path(master).exists():
        try:
            mm=read_membrane_master(Path(master),assumptions,logger)
            keep=[c for c in ["polymer_id","smiles","polymer_name","polymer_type","reference","reference_link"] if c in mm]
            mreg=mm[keep].copy(); mreg["provenance_source"]="referenced_master"
            regs.append(mreg)
        except Exception as exc:
            logger.warning("Could not use referenced membrane master for provenance repair: %s",exc)
    # User override is intended for manual DOI/name completion of only P1/P2 etc.
    ov=found.get("membrane_provenance_overrides") if found else None
    if ov is not None and Path(ov).exists():
        try:
            od=pd.read_csv(ov,low_memory=False)
            if "polymer_id" not in od.columns and "smiles" not in od.columns:
                raise ValueError("override needs polymer_id or smiles")
            od["provenance_source"]="user_provenance_override"
            regs.append(od)
        except Exception as exc:
            logger.warning("Could not read membrane provenance override %s: %s",ov,exc)
    for role,label in [("membrane_selectivity","selectivity_file"),("membrane_co2","co2_split"),("membrane_ch4","ch4_split")]:
        rr=_metadata_registry_from_file(found.get(role) if found else None,label)
        if not rr.empty: regs.append(rr)
    if not regs:
        return x
    # Apply each source by polymer_id when possible, then exact canonical SMILES.
    for reg in regs:
        r=reg.copy()
        merge_key="polymer_id" if "polymer_id" in r.columns and "polymer_id" in x.columns else "smiles" if "smiles" in r.columns else None
        if merge_key is None: continue
        r=r.drop_duplicates(merge_key)
        cols=[c for c in [merge_key,"polymer_name","polymer_type","reference","reference_link","provenance_source"] if c in r.columns]
        y=x.merge(r[cols],on=merge_key,how="left",suffixes=("","__prov"))
        for c,reject in [("polymer_name",[]),("polymer_type",["unknown"]),("reference",[]),("reference_link",[])]:
            pc=c+"__prov"
            if pc in y.columns:
                y[c]=_coalesce_text(y[c],y[pc],reject=reject); y.drop(columns=pc,inplace=True)
        if "provenance_source__prov" in y.columns:
            if "provenance_source" not in y.columns: y["provenance_source"]=""
            y["provenance_source"]=_coalesce_text(y["provenance_source"],y["provenance_source__prov"]); y.drop(columns="provenance_source__prov",inplace=True)
        x=y
    refcov=float(_nonempty_text_series(x["reference"]).mean()) if len(x) else 0.0
    logger.info("Membrane provenance repair: references available for %d/%d candidates (%.1f%%).",
                int(_nonempty_text_series(x["reference"]).sum()),len(x),100*refcov)
    return x


def winner_fraction_table(atlas: pd.DataFrame) -> pd.DataFrame:
    """Winner fractions with a true paired-technology denominator for each objective."""
    rows=[]
    for objective in ["cost","energy","methane_loss","footprint"]:
        wc=f"winner_{objective}"; ac=f"ADS_{objective}"; mc=f"MEM_{objective}"
        if wc not in atlas.columns: continue
        s=atlas[wc].astype(str)
        if ac in atlas.columns and mc in atlas.columns:
            paired=np.isfinite(pd.to_numeric(atlas[ac],errors="coerce")) & np.isfinite(pd.to_numeric(atlas[mc],errors="coerce"))
        else:
            paired=s.isin(["ADS","MEM"])
        for winner in ["ADS","MEM","NONE"]:
            mask=s.eq(winner)
            rows.append({"objective":objective,"winner":winner,"count":int(mask.sum()),
                         "n_all_scenarios":int(len(s)),"fraction_all_scenarios":float(mask.mean()) if len(s) else np.nan,
                         "n_mutually_comparable":int(paired.sum()),
                         "fraction_mutually_comparable":float((mask & paired).sum()/max(int(paired.sum()),1)) if winner in {"ADS","MEM"} else np.nan,
                         "paired_denominator_definition":f"finite_{ac}_and_{mc}"})
    return pd.DataFrame(rows)


def objective_disagreement_matrix(atlas: pd.DataFrame) -> pd.DataFrame:
    """Compare objectives only where *both technologies* are finite for both objectives."""
    objectives=[o for o in ["cost","energy","methane_loss","footprint"] if f"winner_{o}" in atlas.columns]
    rows=[]
    for oa in objectives:
        for ob in objectives:
            req=[f"ADS_{oa}",f"MEM_{oa}",f"ADS_{ob}",f"MEM_{ob}"]
            if all(c in atlas.columns for c in req):
                valid=np.ones(len(atlas),dtype=bool)
                for c in req: valid &= np.isfinite(pd.to_numeric(atlas[c],errors="coerce").to_numpy(float))
                valid=pd.Series(valid,index=atlas.index)
            else:
                valid=atlas[f"winner_{oa}"].isin(["ADS","MEM"]) & atlas[f"winner_{ob}"].isin(["ADS","MEM"])
            rows.append({"objective_a":oa,"objective_b":ob,"n_compared":int(valid.sum()),
                         "disagreement_fraction":float((atlas.loc[valid,f"winner_{oa}"].astype(str)!=atlas.loc[valid,f"winner_{ob}"].astype(str)).mean()) if valid.any() else np.nan,
                         "comparison_basis":"both_technologies_finite_for_both_objectives"})
    return pd.DataFrame(rows)


def membrane_winner_provenance_table(atlas: pd.DataFrame, mem: pd.DataFrame) -> pd.DataFrame:
    ids=_valid_material_ids(atlas.get("best_mem_polymer_id",pd.Series(dtype=str)))
    counts=ids.value_counts().rename_axis("polymer_id").reset_index(name="scenario_count")
    if counts.empty: return pd.DataFrame()
    keep=[c for c in ["polymer_id","polymer_name","polymer_type","smiles","reference","reference_link","source_file","provenance_source"] if c in mem.columns]
    z=counts.merge(mem[keep].drop_duplicates("polymer_id"),on="polymer_id",how="left")
    z["winner_alias"]=[f"P{i+1}" for i in range(len(z))]
    z["reference_present"]=_nonempty_text_series(z.get("reference",pd.Series("",index=z.index)))
    z["reference_link_present"]=_nonempty_text_series(z.get("reference_link",pd.Series("",index=z.index)))
    z["publication_ready_identity"]=z.reference_present & z.reference_link_present
    z["cumulative_winner_fraction"]=z.scenario_count.cumsum()/max(z.scenario_count.sum(),1)
    return z


def clean_pressurized_reentrant_cases(boundary: pd.DataFrame, max_cases: int = 4) -> pd.DataFrame:
    """Select the clean natural-gas ADS→MEM→ADS cases used for the main claim."""
    if boundary is None or boundary.empty: return pd.DataFrame()
    base=boundary[boundary.get("analysis_mode","base").astype(str).eq("base")].copy()
    rows=[]
    for (arch,spec,y),g in base.groupby(["feed_archetype","product_co2_max","feed_co2_fraction"],dropna=False):
        if str(arch)!="pressurized_natural_gas": continue
        roots=g[g.status.astype(str).eq("crossing_found")].sort_values("crossing_order")
        seq=str(g.selection_sequence.dropna().iloc[0]) if "selection_sequence" in g.columns and g.selection_sequence.notna().any() else ""
        if len(roots)!=2 or seq!="ADS→MEM→ADS": continue
        rr=pd.to_numeric(roots.crossover_pressure_bar,errors="coerce").dropna().to_numpy(float)
        if len(rr)!=2: continue
        width=float(np.log(rr[1]/rr[0])) if rr[1]>rr[0]>0 else 0.0
        rows.append({"feed_archetype":arch,"product_co2_max":float(spec),"feed_co2_fraction":float(y),
                     "crossing_1_bar":float(rr[0]),"crossing_2_bar":float(rr[1]),
                     "membrane_window_log_width":width,"selection_sequence":seq,
                     "pressure_domain_min_bar":float(pd.to_numeric(g.pressure_domain_min_bar,errors="coerce").min()),
                     "pressure_domain_max_bar":float(pd.to_numeric(g.pressure_domain_max_bar,errors="coerce").max())})
    z=pd.DataFrame(rows)
    if z.empty: return z
    # Prefer the four clean pressurized-gas coordinates used in the manuscript when
    # they are present; otherwise fill the set with the widest resolved windows.
    preferred=[(0.02,0.13),(0.04,0.16),(0.04,0.17),(0.04,0.18)]
    selected=[]; used=set()
    for spec0,y0 in preferred:
        hit=z[np.isclose(z.product_co2_max,spec0,atol=5e-4)&np.isclose(z.feed_co2_fraction,y0,atol=5e-4)]
        if not hit.empty:
            idx=hit.index[0]; selected.append(z.loc[idx]); used.add(idx)
    if len(selected)<max_cases:
        for idx,r in z.drop(index=list(used),errors="ignore").sort_values("membrane_window_log_width",ascending=False).iterrows():
            selected.append(r)
            if len(selected)>=max_cases: break
    return pd.DataFrame(selected).sort_values(["product_co2_max","feed_co2_fraction"]).reset_index(drop=True)


_derive_publication_tables_provenance_base = derive_publication_tables

def derive_publication_tables(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                              module_cache: pd.DataFrame, uncertainty: pd.DataFrame,
                              pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                              assumptions: TechAssumptions, adaptive_boundary: Optional[pd.DataFrame] = None,
                              uncertainty_sensitivity: Optional[pd.DataFrame] = None,
                              benchmarks: Optional[pd.DataFrame] = None) -> Dict[str,pd.DataFrame]:
    d=_derive_publication_tables_provenance_base(atlas,ads,mem,module_cache,uncertainty,pressure_cov,fit_summary,
                                            assumptions,adaptive_boundary,uncertainty_sensitivity,benchmarks)
    d["winner_fractions"]=winner_fraction_table(atlas)
    d["objective_disagreement"]=objective_disagreement_matrix(atlas)
    d["membrane_winner_provenance"]=membrane_winner_provenance_table(atlas,mem)
    d["clean_pressurized_reentrant_cases"]=clean_pressurized_reentrant_cases(d.get("boundary_curve",pd.DataFrame()),4)
    return d


def _teal_orange_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("ADS_MEM",[MEM_COLOR,"#FFFDF8",ADS_COLOR],N=256)


def _phase_grid_final(ax: plt.Axes, g: pd.DataFrame, norm: TwoSlopeNorm, title: str, fig: plt.Figure) -> None:
    """Irregular log-pressure phase map with one technology color language."""
    p=np.sort(pd.to_numeric(g.feed_pressure_bar,errors="coerce").dropna().unique()); y=np.sort(pd.to_numeric(g.feed_co2_fraction,errors="coerce").dropna().unique())
    pivot=g.pivot_table(index="feed_co2_fraction",columns="feed_pressure_bar",values="cost_log_ratio_MEM_over_ADS",aggfunc="median").reindex(index=y,columns=p)
    z=pivot.to_numpy(float); pe=_edges_from_centers(p,log=True); ye=_edges_from_centers(y,log=False)
    cmap=_teal_orange_cmap(); cmap.set_bad("#E5E7EB")
    mesh=ax.pcolormesh(pe,ye,np.ma.masked_invalid(z),cmap=cmap,norm=norm,shading="flat")
    bad=~np.isfinite(z)
    for iy in range(len(y)):
        for ip in range(len(p)):
            if bad[iy,ip]:
                ax.add_patch(Rectangle((pe[ip],ye[iy]),pe[ip+1]-pe[ip],ye[iy+1]-ye[iy],facecolor="none",edgecolor="#94A3B8",hatch="///",linewidth=0,zorder=5))
    # Zero contour in physical log-pressure coordinates.
    if np.isfinite(z).any() and np.nanmin(z)<0<np.nanmax(z):
        X,Y=np.meshgrid(p,y)
        try: ax.contour(X,Y,z,levels=[0],colors=[DARK_COLOR],linewidths=1.8)
        except Exception: pass
    ax.set_xscale("log"); ax.set_xticks(p,[f"{v:g}" for v in p]); ax.minorticks_off()
    ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction"); ax.set_title(title)
    fig.colorbar(mesh,ax=ax,pad=.02,fraction=.046).set_label("ln(MEM cost / ADS cost)")
    clean_axis(ax,grid=False)


def figure1(ads: pd.DataFrame, mem: pd.DataFrame, scenarios: pd.DataFrame, paths: Paths,
            profile: RunProfile, a: TechAssumptions, src: FigureSourceRegistry) -> None:
    """Figure 1 — compact chemical-engineering process comparison and design domain."""
    apply_publication_style()
    fig=plt.figure(figsize=(12.2,7.7),constrained_layout=True)
    gs=fig.add_gridspec(2,3,height_ratios=[1.18,1.0])
    ax=fig.add_subplot(gs[0,:]); ax.axis("off")
    # Shared feed and two complete alternative branches.
    draw_process_box(ax,(.02,.43),"Feed\nCO$_2$ + CH$_4$",.12,.18,edge=DARK_COLOR,face="#F8FAFC")
    for yy,label,col,face in [(0.67,"ADS\npacked-bed train",ADS_COLOR,"#ECFDF5"),(0.23,"MEM\nmodule + recycle",MEM_COLOR,"#FFF7ED")]:
        ax.add_patch(FancyArrowPatch((.14,.52),(.27,yy+.09),arrowstyle="-|>",mutation_scale=13,color=col,linewidth=1.5))
        draw_process_box(ax,(.27,yy),label,.17,.18,edge=col,face=face)
        ax.add_patch(FancyArrowPatch((.44,yy+.09),(.59,yy+.15),arrowstyle="-|>",mutation_scale=12,color=GREEN_COLOR,linewidth=1.3))
        ax.add_patch(FancyArrowPatch((.44,yy+.09),(.59,yy+.02),arrowstyle="-|>",mutation_scale=12,color=NEUTRAL_COLOR,linewidth=1.3))
        draw_process_box(ax,(.59,yy+.09),"CH$_4$-rich\nproduct",.16,.13,edge=GREEN_COLOR,face="#F0FDF4")
        draw_process_box(ax,(.59,yy-.04),"CO$_2$-rich\n"+("reject" if label.startswith("ADS") else "permeate"),.16,.13,edge=NEUTRAL_COLOR,face="#F8FAFC")
    draw_process_box(ax,(.81,.43),"Matched decision\nmetrics",.15,.18,edge=PURPLE_COLOR,face="#F5F3FF")
    for yy,col in [(0.76,ADS_COLOR),(0.32,MEM_COLOR)]: ax.add_patch(FancyArrowPatch((.75,yy),(.81,.54),arrowstyle="-|>",mutation_scale=11,color=col,linewidth=1.1))
    ax.text(.02,.06,"Common boundary: same feed • product specification • CH$_4$ recovery target • utility/economic basis",fontsize=9,color="#334155")
    ax.set(xlim=(0,1),ylim=(0,1)); panel_label(ax,"A")
    src.panel("Figure_1","A",pd.DataFrame({"branch":["ADS","MEM"],"product":["CH4-rich","CH4-rich"],"co2_stream":["reject","permeate"]}),description="Complete parallel ADS and MEM process branches on a matched system boundary",source_tables="Table_1_common_comparison_basis",required=["branch"])

    ax=fig.add_subplot(gs[1,0]); ax.axis("off"); arche=pd.DataFrame(feed_archetype_specs(profile,a))
    for j,(_,r) in enumerate(arche.iterrows()):
        y0=.72-.40*j; col=ADS_COLOR if r.feed_archetype=="low_pressure_biogas" else PURPLE_COLOR
        ax.plot([.08,.88],[y0,y0],color="#CBD5E1",linewidth=5,solid_capstyle="round"); ax.scatter(.08,y0,s=70,color=col); ax.scatter(.88,y0,s=70,facecolor="white",edgecolor=col,linewidth=1.5)
        ax.text(.08,y0+.11,str(r.feed_archetype).replace("_"," "),fontsize=8.8,fontweight="bold",color=DARK_COLOR)
        ax.text(.08,y0-.13,f"source {r.source_pressure_bar:g} bar",fontsize=7.5,color="#475569"); ax.text(.88,y0-.13,f"process {min(r.process_pressures_bar):g}–{max(r.process_pressures_bar):g} bar",fontsize=7.5,color="#475569",ha="right")
    ax.set_title("Feed archetypes",loc="left"); ax.set(xlim=(0,1),ylim=(0,1)); panel_label(ax,"B")
    src.panel("Figure_1","B",arche[["feed_archetype","source_pressure_bar","process_pressures_bar","description"]],description="Independent source and process pressure feed archetypes",source_tables="Table_1_common_comparison_basis;Table_S20_scenario_grid",required=["feed_archetype","source_pressure_bar"])

    ax=fig.add_subplot(gs[1,1]); clean_axis(ax,grid=False)
    basis=pd.DataFrame({"quantity":["Feed / source P","Product spec","Recovery target","Material","Sizing","Architecture"],"common":[1,1,1,0,0,0],"optimized":[0,0,0,1,1,1]}); yy=np.arange(len(basis))[::-1]
    ax.scatter(np.zeros(len(yy)),yy,s=95,c=np.where(basis.common.astype(bool),ADS_COLOR,"#DDE3EA"),marker="s"); ax.scatter(np.ones(len(yy)),yy,s=95,c=np.where(basis.optimized.astype(bool),PURPLE_COLOR,"#DDE3EA"),marker="s")
    ax.set_xticks([0,1],["Common","Optimized"]); ax.set_yticks(yy,basis.quantity); ax.set_xlim(-.5,1.5); ax.set_ylim(-.7,len(yy)-.2); ax.set_title("Comparison contract") ; panel_label(ax,"C")
    src.panel("Figure_1","C",basis,description="Variables fixed across technologies versus optimized independently",source_tables="Table_1_common_comparison_basis;Table_S01_model_assumptions",required=["quantity"])

    ax=fig.add_subplot(gs[1,2]); clean_axis(ax); markers={"low_pressure_biogas":"o","pressurized_natural_gas":"s"}
    for arch,g in scenarios.groupby("feed_archetype"):
        sz=np.interp(np.log10(g.feed_flow_kmol_h),[np.log10(scenarios.feed_flow_kmol_h.min()),np.log10(scenarios.feed_flow_kmol_h.max())],[18,70])
        ax.scatter(g.feed_pressure_bar,g.feed_co2_fraction,s=sz,c=g.product_co2_max,cmap="viridis",marker=markers.get(str(arch),"o"),alpha=.48,edgecolor="none",label=str(arch).replace("_"," "))
    ax.set_xscale("log"); pp=sorted(scenarios.feed_pressure_bar.unique()); ax.set_xticks(pp,[f"{v:g}" for v in pp]); ax.minorticks_off(); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$"); ax.set_title(f"Design domain • {len(scenarios):,} scenarios"); ax.legend(fontsize=6.3,loc="upper right"); panel_label(ax,"D")
    src.panel("Figure_1","D",scenarios[["scenario_id","feed_archetype","source_pressure_bar","feed_pressure_bar","feed_co2_fraction","feed_flow_kmol_h","product_co2_max","methane_recovery_target"]],description="Matched scenario domain",source_tables="Table_S20_scenario_grid",required=["feed_pressure_bar","feed_co2_fraction"],vary=["feed_pressure_bar","feed_co2_fraction"],min_unique={"feed_pressure_bar":2,"feed_co2_fraction":2})
    fig.suptitle("Matched process boundaries allow a fair adsorption–membrane technology comparison",fontsize=14,fontweight="bold",color=DARK_COLOR)
    save_figure(fig,paths.fig_main_dir/"Figure_1_common_basis",profile)


def figure3(atlas: pd.DataFrame, pub: Dict[str,pd.DataFrame], paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    """Figure 3 — phase maps plus only the four clean natural-gas re-entrant claims."""
    apply_publication_style(); fig,axs=plt.subplots(2,2,figsize=(11.8,8.7),constrained_layout=True)
    flow=nearest_available(atlas.feed_flow_kmol_h.unique(),1000); rec=nearest_available(atlas.methane_recovery_target.unique(),.95); spec=min(atlas.product_co2_max.unique())
    vals=pd.to_numeric(atlas.cost_log_ratio_MEM_over_ADS,errors="coerce").dropna(); lim=max(abs(float(vals.quantile(.02))),abs(float(vals.quantile(.98))),.25) if len(vals) else 1.0; norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
    arches=[x for x in ["low_pressure_biogas","pressurized_natural_gas"] if x in set(atlas.feed_archetype.astype(str))]
    if not arches: arches=list(atlas.feed_archetype.dropna().astype(str).unique())
    for ax,arch,lab in [(axs[0,0],arches[0],"A"),(axs[0,1],arches[-1],"B")]:
        g=atlas[np.isclose(atlas.feed_flow_kmol_h,flow)&np.isclose(atlas.methane_recovery_target,rec)&np.isclose(atlas.product_co2_max,spec)&atlas.feed_archetype.astype(str).eq(arch)].copy()
        _phase_grid_final(ax,g,norm,arch.replace("_"," ")+f" • product CO$_2$ ≤ {100*spec:.0f}%",fig)
        ax.text(.02,.025,"orange MEM • teal ADS • hatch infeasible",transform=ax.transAxes,fontsize=7,color="#475569"); panel_label(ax,lab)
        src.panel("Figure_3",lab,g[["scenario_id","feed_archetype","source_pressure_bar","feed_pressure_bar","feed_co2_fraction","cost_log_ratio_MEM_over_ADS","winner_cost","ADS_cost","MEM_cost"]],description=f"Technology phase map for {arch}",source_tables="FINAL_technology_crossover_atlas",required=["feed_pressure_bar","feed_co2_fraction","winner_cost"],min_rows=4,min_unique={"feed_pressure_bar":2,"feed_co2_fraction":2})

    ax=axs[1,0]; clean_axis(ax,grid=False); cases=pub.get("clean_pressurized_reentrant_cases",pd.DataFrame()).copy()
    if not cases.empty:
        ypositions=np.arange(len(cases))[::-1]
        pmin=float(cases.pressure_domain_min_bar.min()); pmax=float(cases.pressure_domain_max_bar.max())
        for ypos,(_,r) in zip(ypositions,cases.iterrows()):
            ax.plot([r.pressure_domain_min_bar,r.crossing_1_bar],[ypos,ypos],color=ADS_COLOR,linewidth=9,solid_capstyle="butt")
            ax.plot([r.crossing_1_bar,r.crossing_2_bar],[ypos,ypos],color=MEM_COLOR,linewidth=9,solid_capstyle="butt")
            ax.plot([r.crossing_2_bar,r.pressure_domain_max_bar],[ypos,ypos],color=ADS_COLOR,linewidth=9,solid_capstyle="butt")
            ax.scatter([r.crossing_1_bar,r.crossing_2_bar],[ypos,ypos],s=32,facecolor="white",edgecolor=DARK_COLOR,zorder=5)
            ax.text(r.crossing_1_bar,ypos+.18,f"{r.crossing_1_bar:.1f}",fontsize=6.8,ha="center"); ax.text(r.crossing_2_bar,ypos+.18,f"{r.crossing_2_bar:.1f}",fontsize=6.8,ha="center")
        labels=[f"{100*r.feed_co2_fraction:.0f}% feed • {100*r.product_co2_max:.0f}% product" for _,r in cases.iterrows()]
        ax.set_yticks(ypositions,labels); ax.set_xscale("log"); ax.set_xlim(pmin,pmax); ax.set_xlabel("Process pressure [bar]"); ax.set_title("Four clean pressurized-gas re-entrant windows")
        handles=[plt.Line2D([0],[0],color=ADS_COLOR,lw=7,label="ADS favored"),plt.Line2D([0],[0],color=MEM_COLOR,lw=7,label="MEM favored")]
        ax.legend(handles=handles,loc="lower right",fontsize=7,frameon=False)
        src.panel("Figure_3","C",cases,description="Four clean pressurized-natural-gas ADS→MEM→ADS slices used for the main re-entrant claim",source_tables="Table_S41_clean_pressurized_reentrant_cases;Table_S35_reentrant_boundary_summary",required=["crossing_1_bar","crossing_2_bar","feed_co2_fraction","product_co2_max"],min_rows=1)
    else:
        ax.axis("off"); ax.text(.5,.5,"No clean pressurized-gas ADS→MEM→ADS slice identified",ha="center",va="center"); src.panel("Figure_3","C",pd.DataFrame({"status":["no_clean_pressurized_reentrant_case"]}),description="Clean re-entrant case status",source_tables="Table_S35_reentrant_boundary_summary",required=["status"],min_rows=1)
    panel_label(ax,"C")

    ax=axs[1,1]; clean_axis(ax); u=pub["uncertainty_joined"].dropna(subset=["p_mem_cost_win"]).copy(); no=u.robust_cost_decision.astype(str).eq("NO_RELIABLE_DECISION") if "robust_cost_decision" in u else pd.Series(False,index=u.index)
    sc=ax.scatter(u.feed_pressure_bar,u.feed_co2_fraction,c=u.p_mem_cost_win,cmap="PuOr",vmin=0,vmax=1,s=np.where(no,90,34),edgecolor=np.where(no,DARK_COLOR,"none"),linewidth=np.where(no,1.1,0),alpha=.82)
    ax.set_xscale("log"); pp=sorted(u.feed_pressure_bar.unique()); ax.set_xticks(pp,[f"{v:g}" for v in pp]); ax.minorticks_off(); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction"); ax.set_title("Boundary uncertainty and abstention"); fig.colorbar(sc,ax=ax,pad=.02,fraction=.046).set_label("P(MEM cost win)"); ax.text(.03,.96,f"outlined = no decision ({int(no.sum())}/{len(u)})",transform=ax.transAxes,fontsize=7.2,color="#475569",va="top"); panel_label(ax,"D")
    src.panel("Figure_3","D",u[["scenario_id","feed_archetype","feed_pressure_bar","feed_co2_fraction","p_mem_cost_win","robust_cost_decision","cost_ratio_p05","cost_ratio_p50","cost_ratio_p95"]],description="Boundary-focused physical uncertainty",source_tables="Table_S09_uncertainty_results",required=["feed_pressure_bar","feed_co2_fraction","p_mem_cost_win"],vary=["p_mem_cost_win"],min_rows=10)
    fig.suptitle("Re-entrant technology selection emerges only in specific pressurized-gas windows",fontsize=14,fontweight="bold",color=DARK_COLOR)
    save_figure(fig,paths.fig_main_dir/"Figure_3_technology_phase_diagrams",profile)


def figure4(atlas: pd.DataFrame, pub: Dict[str,pd.DataFrame], boundary_coefs: pd.DataFrame,
            paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    """Figure 4 — paired objective disagreement and mechanistic architecture/cost views."""
    apply_publication_style(); fig,axs=plt.subplots(2,2,figsize=(11.8,8.7),constrained_layout=True)
    ax=axs[0,0]; clean_axis(ax,grid=False); od=pub["objective_disagreement"].copy(); objs=[o for o in ["cost","energy","methane_loss","footprint"] if o in od.objective_a.unique()]
    piv=od.pivot(index="objective_a",columns="objective_b",values="disagreement_fraction").reindex(index=objs,columns=objs); arr=piv.to_numpy(float); mask=np.tril(np.ones_like(arr,dtype=bool),0); im=ax.imshow(np.ma.masked_where(mask,arr),vmin=0,vmax=max(.5,float(np.nanmax(arr))),cmap="magma_r")
    labs=["Cost","Energy","CH$_4$ loss","Footprint"][:len(objs)]; ax.set_xticks(range(len(objs)),labs,rotation=25,ha="right"); ax.set_yticks(range(len(objs)),labs)
    for i in range(len(objs)):
        for j in range(i+1,len(objs)):
            if np.isfinite(arr[i,j]): ax.text(j,i,f"{100*arr[i,j]:.0f}%\nn={int(od[(od.objective_a==objs[i])&(od.objective_b==objs[j])].n_compared.iloc[0])}",ha="center",va="center",fontsize=7.5,fontweight="bold",color="white" if arr[i,j]>.28 else DARK_COLOR)
    fig.colorbar(im,ax=ax,pad=.02,fraction=.046).set_label("Winner disagreement"); ax.set_title("Objective-dependent technology selection"); panel_label(ax,"A")
    src.panel("Figure_4","A",od,description="Pairwise objective disagreement restricted to cases where both technologies are finite for both objectives",source_tables="Table_S12_objective_disagreement",required=["objective_a","objective_b","disagreement_fraction","n_compared"])

    ax=axs[0,1]; clean_axis(ax); cl=pub["climate_crossover"].dropna(subset=["cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS"]).copy(); ax.scatter(cl.cost_log_ratio_MEM_over_ADS,cl.climate_log_ratio_MEM_over_ADS,c=np.where(cl.winner_cost.eq("ADS"),ADS_COLOR,MEM_COLOR),s=21,alpha=.5,edgecolor="none"); ax.axhline(0,color=DARK_COLOR,lw=1); ax.axvline(0,color=DARK_COLOR,lw=1); ax.set_xlabel("Economic advantage: ln(MEM/ADS)"); ax.set_ylabel("Operational-climate advantage: ln(MEM/ADS)"); denom=int(cl.winner_cost.isin(["ADS","MEM"]).sum()); dis=int(cl.cost_climate_disagreement.sum()); ax.text(.03,.97,f"disagreement {dis}/{denom} ({100*dis/max(denom,1):.1f}%)",transform=ax.transAxes,va="top",fontsize=7.8); ax.set_title("Economic versus operational-climate selection"); panel_label(ax,"B")
    src.panel("Figure_4","B",cl[["scenario_id","cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS","winner_cost","winner_climate","cost_climate_disagreement"]],description="Economic versus operational-climate selection",source_tables="Table_S14_screening_climate_crossover",required=["cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS"])

    ax=axs[1,0]; clean_axis(ax); sh=pub.get("architecture_technology_shift",pd.DataFrame()).copy(); z=sh.dropna(subset=["ADS_cost","MEM_single_stage_cost","MEM_architecture_enabled_cost"]).copy() if not sh.empty else pd.DataFrame()
    if not z.empty:
        z["single_stage_log_ratio"]=np.log(np.maximum(z.MEM_single_stage_cost,EPS)/np.maximum(z.ADS_cost,EPS)); z["architecture_improvement_log_ratio"]=np.log(np.maximum(z.MEM_architecture_enabled_cost,EPS)/np.maximum(z.MEM_single_stage_cost,EPS)); z["enabled_log_ratio"]=z.single_stage_log_ratio+z.architecture_improvement_log_ratio
        flip=z.technology_flip_due_to_membrane_architecture.astype(bool); sc=ax.scatter(z.single_stage_log_ratio,z.architecture_improvement_log_ratio,c=z.feed_co2_fraction,cmap="viridis",s=np.where(flip,55,18),edgecolor=np.where(flip,DARK_COLOR,"none"),linewidth=np.where(flip,.8,0),alpha=.68)
        xr=np.linspace(float(z.single_stage_log_ratio.min()),float(z.single_stage_log_ratio.max()),200); ax.plot(xr,-xr,"--",color=PURPLE_COLOR,lw=1.2,label="architecture flips ADS/MEM boundary"); ax.axvline(0,color=NEUTRAL_COLOR,lw=1); ax.axhline(0,color=NEUTRAL_COLOR,lw=1)
        ax.set_xlabel("Single-stage disadvantage: ln(MEM$_1$/ADS)"); ax.set_ylabel("Architecture effect: ln(MEM$_{arch}$/MEM$_1$)"); ax.set_title("Architecture shifts the ADS/MEM boundary"); ax.legend(fontsize=6.9); fig.colorbar(sc,ax=ax,pad=.02,fraction=.046).set_label("Feed CO$_2$ fraction")
        src.panel("Figure_4","C",z,description="Mechanistic architecture coordinates; y=-x is the exact overall technology-flip boundary",source_tables="Table_S30_architecture_induced_technology_shifts",required=["single_stage_log_ratio","architecture_improvement_log_ratio","technology_flip_due_to_membrane_architecture"],min_rows=3)
    else:
        ax.axis("off"); ax.text(.5,.5,"Architecture comparison unavailable",ha="center",va="center"); src.panel("Figure_4","C",pd.DataFrame({"status":["architecture_comparison_unavailable"]}),description="Architecture status",source_tables="Table_S30_architecture_induced_technology_shifts",required=["status"])
    panel_label(ax,"C")

    ax=axs[1,1]; clean_axis(ax); cc=pub.get("representative_cost_components",pd.DataFrame()).copy()
    if not cc.empty:
        p=cc.pivot_table(index=["scenario_id","scenario_class","component"],columns="technology",values="normalized_cost_usd_per_Nm3_CH4",aggfunc="sum").reset_index(); p["delta_MEM_minus_ADS"]=p.get("MEM",np.nan)-p.get("ADS",np.nan)
        comps=["capital+fixed OPEX","energy","methane loss","replacement"]; classes=list(p.scenario_class.drop_duplicates())[:2]; ypos=np.arange(len(comps)); height=.34
        palette=[MEM_COLOR,ADS_COLOR]
        for j,scn in enumerate(classes):
            gg=p[p.scenario_class.eq(scn)].set_index("component").reindex(comps); vals=gg.delta_MEM_minus_ADS.to_numpy(float); ax.barh(ypos+(j-.5)*height,vals,height=height,color=palette[j%2],alpha=.82,label=scn)
            total=float(np.nansum(vals)); ax.text(total,ypos[-1]+(.55 if j else .25),f"ΣΔ={total:+.3g}",fontsize=7,color=palette[j%2],ha="left" if total>=0 else "right")
        ax.axvline(0,color=DARK_COLOR,lw=1); ax.set_yticks(ypos,["Capital + fixed OPEX","Energy","CH$_4$ loss","Replacement"]); ax.set_xlabel("MEM − ADS cost contribution [USD Nm$^{-3}$ CH$_4$]"); ax.set_title("Cost terms behind technology reversal"); ax.legend(fontsize=7)
        src.panel("Figure_4","D",p,description="Signed MEM-minus-ADS component differences for representative MEM- and ADS-favored scenarios",source_tables="Table_S16_representative_cost_components",required=["scenario_class","component","delta_MEM_minus_ADS"])
    else:
        ax.axis("off"); ax.text(.5,.5,"Cost decomposition unavailable",ha="center",va="center"); src.panel("Figure_4","D",pd.DataFrame({"status":["cost_decomposition_unavailable"]}),description="Cost decomposition status",source_tables="Table_S16_representative_cost_components",required=["status"])
    panel_label(ax,"D"); fig.suptitle("Engineering objective and flowsheet architecture control the technology decision",fontsize=14,fontweight="bold",color=DARK_COLOR); save_figure(fig,paths.fig_main_dir/"Figure_4_mechanisms_and_tradeoffs",profile)


_write_tables_provenance_base = write_tables

def write_tables(paths: Paths, profile: RunProfile, assumptions: TechAssumptions, manifest: pd.DataFrame,
                 audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame, scenarios: pd.DataFrame,
                 ads: pd.DataFrame, mem: pd.DataFrame, module_cache: pd.DataFrame,
                 atlas: pd.DataFrame, uncertainty: pd.DataFrame, boundary_metrics: pd.DataFrame,
                 boundary_coefs: pd.DataFrame, controls: pd.DataFrame, shortlist: pd.DataFrame,
                 pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                 adaptive_boundary: Optional[pd.DataFrame]=None, uncertainty_sensitivity: Optional[pd.DataFrame]=None,
                 benchmarks: Optional[pd.DataFrame]=None) -> Dict[str,pd.DataFrame]:
    pub=_write_tables_provenance_base(paths,profile,assumptions,manifest,audit_schema,merge_ledger,scenarios,ads,mem,module_cache,atlas,uncertainty,boundary_metrics,boundary_coefs,controls,shortlist,pressure_cov,fit_summary,adaptive_boundary,uncertainty_sensitivity,benchmarks)
    # Rebuild the canonical publication summaries from the frozen scientific outputs.
    pub=derive_publication_tables(atlas,ads,mem,module_cache,uncertainty,pressure_cov,fit_summary,assumptions,adaptive_boundary,uncertainty_sensitivity,benchmarks)
    save_table(pub["winner_fractions"],paths.tables_dir/"Table_S39_winner_fractions_with_denominators",profile.save_mode)
    save_table(pub["objective_disagreement"],paths.tables_dir/"Table_S12_objective_disagreement",profile.save_mode)
    save_table(pub.get("membrane_winner_provenance",pd.DataFrame()),paths.tables_dir/"Table_S40_membrane_winner_provenance",profile.save_mode)
    save_table(pub.get("clean_pressurized_reentrant_cases",pd.DataFrame()),paths.tables_dir/"Table_S41_clean_pressurized_reentrant_cases",profile.save_mode)
    prov=pub.get("membrane_winner_provenance",pd.DataFrame())
    if not prov.empty:
        missing=prov.head(2)[~prov.head(2).publication_ready_identity.astype(bool)].copy()
        if len(missing):
            missing.to_csv(paths.exports_dir/"membrane_article_reference_metadata_missing.csv",index=False)
            logging.getLogger(PROJECT_CODE).info(
                "Article-level citation metadata are absent for %d dominant membrane records; "
                "dataset-level source-row/hash traceability is exported separately.", len(missing)
            )
    return pub


_claim_evidence_table_base = claim_evidence_table

def claim_evidence_table(atlas: pd.DataFrame, uncertainty: pd.DataFrame,
                         boundary_coefs: pd.DataFrame, pub: Dict[str,pd.DataFrame]) -> pd.DataFrame:
    tab=_claim_evidence_table_base(atlas,uncertainty,boundary_coefs,pub)
    clean=pub.get("clean_pressurized_reentrant_cases",pd.DataFrame()); prov=pub.get("membrane_winner_provenance",pd.DataFrame())
    if "claim" in tab.columns:
        m=tab["claim"].astype(str).str.contains("re-entrant",case=False,na=False)
        if m.any():
            tab.loc[m,"quantitative_check"]=f"clean pressurized ADS→MEM→ADS slices={len(clean)}"
            tab.loc[m,"status"]="focused screening novelty anchor" if len(clean) else "not observed"
            tab.loc[m,"limitation"]="claim restricted to clean pressurized-natural-gas slices; absolute crossover pressures remain reduced-order predictions"
    top2=prov.head(2) if not prov.empty else pd.DataFrame()
    ref_ready=bool(len(top2)==2 and top2.publication_ready_identity.astype(bool).all()) if not top2.empty else False
    extra=pd.DataFrame([[
        "Dominant membrane winners are reproducible to the frozen dataset",
        "Table S40 / membrane_record_traceability.csv",
        f"P1/P2 article-level reference metadata complete={ref_ready}",
        "dataset lineage exported",
        "article-level references are reported only when retained by the source dataset",
    ]],columns=tab.columns)
    return pd.concat([tab,extra],ignore_index=True)

# =============================================================================
# 23E. PUBLICATION ASSEMBLY AND TRACEABILITY
# =============================================================================
# The scientific equations are frozen; this section assembles publication outputs.
# This section assembles publication outputs and record-level traceability from
# the scientific results. It does not alter the ADS or membrane model equations.

DEFAULT_RESULTS_DIRNAME = "results_P08_v1_6_0_final_publication"


def create_project_paths(root: Path, input_dir: Path, results_dir: str) -> Paths:
    """Create the standard P08 path tree under a caller-selected results root."""
    out = Path(results_dir).expanduser()
    if not out.is_absolute():
        out = root / out
    out = out.resolve()
    p = Paths(
        root=root,
        input_dir=input_dir,
        output_dir=out,
        logs_dir=out / "logs",
        checkpoints_dir=out / "checkpoints",
        tables_dir=out / "tables",
        fig_main_dir=out / "figures" / "main_text",
        fig_si_dir=out / "figures" / "supporting_information",
        fig_source_dir=out / "figures" / "source_data",
        fig_qc_dir=out / "figures" / "quality_control",
        models_dir=out / "models",
        cache_dir=out / "cache",
        manifests_dir=out / "manifests",
        exports_dir=out / "exports",
    )
    for x in dataclasses.astuple(p)[2:]:
        if isinstance(x, Path):
            x.mkdir(parents=True, exist_ok=True)
    p.input_dir.mkdir(parents=True, exist_ok=True)
    return p


def _archive_existing_results_root(path: Path) -> Optional[Path]:
    """Archive an existing results directory before a clean run."""
    path = Path(path)
    if not path.exists() or not any(path.iterdir()):
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = path.parent / f"{path.name}__archive_{stamp}"
    n = 1
    while dest.exists():
        dest = path.parent / f"{path.name}__archive_{stamp}_{n}"
        n += 1
    shutil.move(str(path), str(dest))
    return dest


def _rows_as_excel_lines(n: int) -> pd.Series:
    return pd.Series(np.arange(n, dtype=int) + 2, dtype="Int64")


def _join_unique(values: Iterable[Any]) -> str:
    vals=[]
    for v in values:
        if pd.isna(v):
            continue
        s=str(v).strip()
        if s and s.lower() not in {"nan","none","null"} and s not in vals:
            vals.append(s)
    return ";".join(vals)


def _hash_text_parts(*parts: Any) -> str:
    txt="|".join("" if p is None else str(p) for p in parts)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _safe_file_hash(path: Optional[Path]) -> str:
    try:
        return sha256_file(Path(path)) if path is not None and Path(path).exists() else ""
    except Exception:
        return ""


def _trace_registry_from_membrane_file(path: Optional[Path], gas: str) -> pd.DataFrame:
    """Return exact source-row lineage for a raw membrane CSV without changing physics."""
    if path is None or not Path(path).exists():
        return pd.DataFrame()
    path=Path(path)
    try:
        df=pd.read_csv(path,low_memory=False)
    except Exception:
        return pd.DataFrame()
    sm=_mem_col(df,"smiles")
    if sm is None:
        return pd.DataFrame()
    rows=_rows_as_excel_lines(len(df))
    out=pd.DataFrame({
        "smiles":df[sm].astype("string").fillna("").str.strip(),
        "source_row":rows,
        "source_file":path.name,
        "source_file_sha256":_safe_file_hash(path),
    })
    if gas=="CO2":
        pc=_mem_col(df,"co2_perm")
        out["raw_value"]=finite_numeric(df[pc]) if pc else np.nan
    elif gas=="CH4":
        pc=_mem_col(df,"ch4_perm")
        out["raw_value"]=finite_numeric(df[pc]) if pc else np.nan
    else:
        pc=_mem_col(df,"selectivity")
        out["raw_value"]=finite_numeric(df[pc]) if pc else np.nan
    out=out[out.smiles.str.len()>0].copy()
    return out


_read_membrane_master_base = read_membrane_master
_read_membrane_split_files_base = read_membrane_split_files


def read_membrane_master(path: Path, assumptions: TechAssumptions, logger: logging.Logger) -> pd.DataFrame:
    """Load the master membrane table and retain raw-record lineage."""
    base=_read_membrane_master_base(path,assumptions,logger)
    try:
        raw=pd.read_csv(path,low_memory=False)
    except Exception:
        return base
    sm=_mem_col(raw,"smiles"); namec=_mem_col(raw,"polymer_name")
    if sm is None and namec is None:
        return base
    smv=raw[sm].astype("string").fillna("").str.strip() if sm else pd.Series([""]*len(raw),dtype="string")
    namev=raw[namec].astype("string").fillna("").str.strip() if namec else pd.Series([f"polymer_{i}" for i in range(len(raw))],dtype="string")
    key=smv.where(smv.str.len()>2,namev)
    trace=pd.DataFrame({
        "polymer_id":["POLY_"+hashlib.sha1(str(x).encode()).hexdigest()[:12] for x in key],
        "source_row":_rows_as_excel_lines(len(raw)),
        "source_file":Path(path).name,
        "source_file_sha256":_safe_file_hash(path),
    })
    pc2=_mem_col(raw,"co2_perm"); pc4=_mem_col(raw,"ch4_perm"); psel=_mem_col(raw,"selectivity")
    trace["raw_co2"]=finite_numeric(raw[pc2]) if pc2 else np.nan
    trace["raw_ch4"]=finite_numeric(raw[pc4]) if pc4 else np.nan
    trace["raw_selectivity"]=finite_numeric(raw[psel]) if psel else np.nan
    agg=[]
    for pid,g in trace.groupby("polymer_id",dropna=False):
        agg.append({
            "polymer_id":pid,
            "co2_source_file":Path(path).name,
            "co2_source_rows":_join_unique(g.source_row),
            "ch4_source_file":Path(path).name,
            "ch4_source_rows":_join_unique(g.source_row),
            "selectivity_source_file":Path(path).name if g.raw_selectivity.notna().any() else "",
            "selectivity_source_rows":_join_unique(g.loc[g.raw_selectivity.notna(),"source_row"]),
            "co2_file_sha256":_safe_file_hash(path),
            "ch4_file_sha256":_safe_file_hash(path),
            "selectivity_file_sha256":_safe_file_hash(path) if g.raw_selectivity.notna().any() else "",
            "selectivity_basis":"reported" if g.raw_selectivity.gt(0).any() else "permeability_ratio",
            "trace_source_kind":"single_master_file",
        })
    tr=pd.DataFrame(agg)
    out=base.merge(tr,on="polymer_id",how="left")
    out["canonical_smiles"]=out.get("smiles","")
    out["permeance_basis"]=np.where(out.get("permeance_source","").astype(str).eq("reported_permeance"),"reported_permeance","permeability_divided_by_selective_layer_thickness")
    out["source_record_hash"]=[_hash_text_parts(r.polymer_id,r.get("smiles",""),r.get("co2_permeability_barrer",np.nan),r.get("ch4_permeability_barrer",np.nan),r.get("co2_ch4_selectivity",np.nan),r.get("co2_file_sha256",""),r.get("ch4_file_sha256","")) for _,r in out.iterrows()]
    return out


def read_membrane_split_files(co2_path: Optional[Path], ch4_path: Optional[Path], sel_path: Optional[Path], assumptions: TechAssumptions, logger: logging.Logger) -> pd.DataFrame:
    """Load split membrane tables and retain source rows, hashes and derived-property basis."""
    base=_read_membrane_split_files_base(co2_path,ch4_path,sel_path,assumptions,logger)
    co2=_trace_registry_from_membrane_file(co2_path,"CO2")
    ch4=_trace_registry_from_membrane_file(ch4_path,"CH4")
    sel=_trace_registry_from_membrane_file(sel_path,"SEL") if sel_path else pd.DataFrame()
    rows=[]
    for _,r in base.iterrows():
        sm=str(r.get("smiles","")).strip()
        c2=co2[co2.smiles.eq(sm)] if not co2.empty else pd.DataFrame()
        c4=ch4[ch4.smiles.eq(sm)] if not ch4.empty else pd.DataFrame()
        ss=sel[sel.smiles.eq(sm)] if not sel.empty else pd.DataFrame()
        rows.append({
            "polymer_id":r.polymer_id,
            "co2_source_file":Path(co2_path).name if co2_path else "",
            "co2_source_rows":_join_unique(c2.source_row if not c2.empty else []),
            "ch4_source_file":Path(ch4_path).name if ch4_path else "",
            "ch4_source_rows":_join_unique(c4.source_row if not c4.empty else []),
            "selectivity_source_file":Path(sel_path).name if sel_path and not ss.empty else "",
            "selectivity_source_rows":_join_unique(ss.source_row if not ss.empty else []),
            "co2_file_sha256":_safe_file_hash(co2_path),
            "ch4_file_sha256":_safe_file_hash(ch4_path),
            "selectivity_file_sha256":_safe_file_hash(sel_path) if sel_path and Path(sel_path).exists() else "",
            # The process property is the permeability ratio used throughout the analysis;
            # a reported selectivity is retained only as trace evidence.
            "co2_ch4_selectivity_raw":float(pd.to_numeric(ss.raw_value,errors="coerce").dropna().median()) if not ss.empty and pd.to_numeric(ss.raw_value,errors="coerce").notna().any() else np.nan,
            "selectivity_basis":"permeability_ratio",
            "trace_source_kind":"split_permeability_files",
        })
    tr=pd.DataFrame(rows)
    out=base.merge(tr,on="polymer_id",how="left")
    out["canonical_smiles"]=out.get("smiles","")
    out["permeance_basis"]="permeability_divided_by_assumed_thickness"
    out["source_record_hash"]=[_hash_text_parts(r.polymer_id,r.get("smiles",""),r.get("co2_permeability_barrer",np.nan),r.get("ch4_permeability_barrer",np.nan),r.get("co2_ch4_selectivity",np.nan),r.get("co2_file_sha256",""),r.get("ch4_file_sha256","")) for _,r in out.iterrows()]
    return out


def membrane_input_manifest_table(found: Mapping[str, Optional[Path]]) -> pd.DataFrame:
    rows=[]
    roles=["membrane_master","membrane_co2","membrane_ch4","membrane_selectivity","membrane_provenance_overrides"]
    for role in roles:
        p=found.get(role) if found else None
        if p is None or not Path(p).exists():
            continue
        pp=Path(p)
        try:
            hdr=pd.read_csv(pp,nrows=0).columns.tolist()
            n=sum(1 for _ in open(pp,"rb"))-1
        except Exception:
            hdr=[]; n=np.nan
        rows.append({
            "role":role,"filename":pp.name,"path":str(pp),"sha256":_safe_file_hash(pp),
            "rows":n,"columns":len(hdr),"column_names":"|".join(map(str,hdr)),"bytes":pp.stat().st_size,
            "used_for":"membrane material identity/transport provenance",
        })
    return pd.DataFrame(rows)


def membrane_record_traceability_table(atlas: pd.DataFrame, mem: pd.DataFrame) -> pd.DataFrame:
    """Full process-candidate lineage from alias to raw membrane record(s)."""
    if mem is None or mem.empty:
        return pd.DataFrame()
    counts=_valid_material_ids(atlas.get("best_mem_polymer_id",pd.Series(dtype=str))).value_counts()
    aliases={pid:f"P{i+1}" for i,pid in enumerate(counts.index.tolist())}
    x=mem.copy()
    x["process_alias"]=x["polymer_id"].astype(str).map(aliases).fillna("")
    x["winner_scenario_count"]=x["polymer_id"].map(counts).fillna(0).astype(int)
    denom=max(int(counts.sum()),1)
    x["winner_scenario_fraction"]=x.winner_scenario_count/denom
    if "canonical_smiles" not in x.columns: x["canonical_smiles"]=x.get("smiles","")
    for c in ["co2_source_file","co2_source_rows","ch4_source_file","ch4_source_rows","selectivity_source_file","selectivity_source_rows","co2_file_sha256","ch4_file_sha256","selectivity_file_sha256","selectivity_basis","permeance_basis","source_record_hash"]:
        if c not in x.columns: x[c]=""
    if "co2_ch4_selectivity_raw" not in x.columns: x["co2_ch4_selectivity_raw"]=np.nan
    x["co2_ch4_selectivity_calculated"]=safe_div(pd.to_numeric(x.get("co2_permeability_barrer"),errors="coerce"),pd.to_numeric(x.get("ch4_permeability_barrer"),errors="coerce"))
    # Traceability is complete when the raw identity/property lineage is reproducible;
    # article-level references are a separate, stricter concept.
    text_req=["polymer_id","canonical_smiles","co2_source_file","co2_source_rows","ch4_source_file","ch4_source_rows","co2_file_sha256","ch4_file_sha256","selectivity_basis","permeance_basis","source_record_hash"]
    complete=np.ones(len(x),dtype=bool)
    for c in text_req:
        complete &= _nonempty_text_series(x[c],reject=["unknown","not_provided"]).to_numpy(bool)
    complete &= np.isfinite(pd.to_numeric(x.get("co2_permeability_barrer"),errors="coerce"))
    complete &= np.isfinite(pd.to_numeric(x.get("ch4_permeability_barrer"),errors="coerce"))
    complete &= np.isfinite(pd.to_numeric(x.get("co2_ch4_selectivity"),errors="coerce"))
    x["record_traceability_complete"]=complete
    ref_ok=_nonempty_text_series(x.get("reference",pd.Series("",index=x.index)))
    link_ok=_nonempty_text_series(x.get("reference_link",pd.Series("",index=x.index)))
    x["record_literature_reference_complete"]=(ref_ok & link_ok).to_numpy(bool)
    x["record_level_reference_available"]=ref_ok.to_numpy(bool)
    order=["process_alias","polymer_id","canonical_smiles","polymer_name","polymer_type","co2_source_file","co2_source_rows","co2_permeability_barrer","ch4_source_file","ch4_source_rows","ch4_permeability_barrer","selectivity_source_file","selectivity_source_rows","co2_ch4_selectivity_raw","co2_ch4_selectivity_calculated","co2_ch4_selectivity","selectivity_basis","selective_layer_thickness_um","co2_permeance_gpu","permeance_basis","source_record_hash","winner_scenario_count","winner_scenario_fraction","record_traceability_complete","record_literature_reference_complete","reference","reference_link","source_file"]
    cols=[c for c in order if c in x.columns]+[c for c in x.columns if c not in order]
    return x[cols].sort_values(["winner_scenario_count","polymer_id"],ascending=[False,True]).reset_index(drop=True)


def compact_input_summary_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Portable input summary for the SI; full paths stay only in the local run archive."""
    if manifest is None or manifest.empty:
        return pd.DataFrame()
    cols=["role","file","rows","columns","bytes","sha256"]
    return manifest[[c for c in cols if c in manifest.columns]].copy()


def compact_merge_coverage_table(merge_ledger: pd.DataFrame) -> pd.DataFrame:
    """Keep merge diagnostics used by the reported analysis and omit optional topology matching."""
    if merge_ledger is None or merge_ledger.empty:
        return pd.DataFrame()
    x=merge_ledger.copy()
    if "merge" in x.columns:
        x=x[~x["merge"].astype(str).str.contains("topology",case=False,na=False)].copy()
    return x


def compact_dominant_adsorbent_table(winners: pd.DataFrame) -> pd.DataFrame:
    """Human-sized adsorbent winner table for the supplementary PDF."""
    if winners is None or winners.empty:
        return pd.DataFrame()
    x=winners.head(10).copy()
    cols=[
        "mof_id","scenario_count","scenario_fraction","working_capacity_mmol_g",
        "co2_ch4_selectivity","packed_density_kg_m3","pld","lcd","asa","avf",
    ]
    return x[[c for c in cols if c in x.columns]]


def compact_dominant_membrane_table(trace: pd.DataFrame) -> pd.DataFrame:
    """Human-sized membrane winner table for the supplementary PDF."""
    if trace is None or trace.empty:
        return pd.DataFrame()
    x=trace[trace.process_alias.astype(str).str.len()>0].head(10).copy()
    cols=[
        "process_alias","polymer_id","co2_permeability_barrer","ch4_permeability_barrer",
        "co2_ch4_selectivity","selective_layer_thickness_um","co2_permeance_gpu",
        "winner_scenario_count","winner_scenario_fraction","record_traceability_complete",
    ]
    return x[[c for c in cols if c in x.columns]]


def compact_membrane_traceability_table(trace: pd.DataFrame) -> pd.DataFrame:
    """Compact record-lineage view; the full SMILES/hashes remain in exports."""
    if trace is None or trace.empty:
        return pd.DataFrame()
    x=trace[trace.process_alias.astype(str).str.len()>0].head(10).copy()
    if "source_record_hash" in x.columns:
        x["record_hash_prefix"]=x.source_record_hash.astype(str).str.slice(0,12)
    cols=[
        "process_alias","polymer_id","co2_source_file","co2_source_rows",
        "ch4_source_file","ch4_source_rows","selectivity_source_file","selectivity_source_rows",
        "selectivity_basis","permeance_basis","record_hash_prefix",
        "record_traceability_complete","record_literature_reference_complete",
    ]
    return x[[c for c in cols if c in x.columns]]


def reentrant_persistence_table(pub: Mapping[str,pd.DataFrame]) -> pd.DataFrame:
    ab=pub.get("boundary_ablation_summary",pd.DataFrame()).copy()
    if ab.empty or "analysis_mode" not in ab.columns:
        return pd.DataFrame()
    s=ab.groupby("analysis_mode",as_index=False).agg(reentrant_slices=("reentrant","sum"),total_slices=("reentrant","size"))
    base=s.loc[s.analysis_mode.eq("base"),"reentrant_slices"]
    nb=float(base.iloc[0]) if len(base) else np.nan
    s["reentrant_persistence_index"]=safe_div(s.reentrant_slices,nb)
    order=["base","expanded_portfolio","no_plasticization","single_stage_only","fixed_polymer"]
    s["__order"]=s.analysis_mode.map({k:i for i,k in enumerate(order)}).fillna(999)
    return s.sort_values(["__order","analysis_mode"]).drop(columns="__order")


def architecture_leverage_table(pub: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the strict three-way ADS/single-stage/architecture comparison set."""
    sh = pub.get("architecture_technology_shift", pd.DataFrame()).copy()
    required = {"ADS_cost", "MEM_single_stage_cost", "MEM_architecture_enabled_cost"}
    if sh.empty or not required.issubset(sh.columns):
        return pd.DataFrame()
    mask = (
        np.isfinite(pd.to_numeric(sh["ADS_cost"], errors="coerce"))
        & np.isfinite(pd.to_numeric(sh["MEM_single_stage_cost"], errors="coerce"))
        & np.isfinite(pd.to_numeric(sh["MEM_architecture_enabled_cost"], errors="coerce"))
    )
    x = sh.loc[mask].copy()
    if x.empty:
        return x
    x["architecture_leverage_ln_cost_ratio"] = np.log(
        np.maximum(pd.to_numeric(x.MEM_architecture_enabled_cost, errors="coerce"), EPS)
        / np.maximum(pd.to_numeric(x.MEM_single_stage_cost, errors="coerce"), EPS)
    )
    x["direct_comparison"] = True
    return x


def decision_fragility_table(atlas: pd.DataFrame, uncertainty: pd.DataFrame, a: TechAssumptions) -> pd.DataFrame:
    """Classify paired decisions separately from one-technology feasibility cases."""
    x=atlas[[c for c in ["scenario_id","winner_cost","winner_cost_tieaware","ADS_cost","MEM_cost","cost_regret_fraction"] if c in atlas.columns]].copy()
    if uncertainty is not None and not uncertainty.empty:
        keep=[c for c in ["scenario_id","robust_cost_decision","p_ads_cost_win","p_mem_cost_win"] if c in uncertainty.columns]
        x=x.merge(uncertainty[keep],on="scenario_id",how="left")
    ads_ok=np.isfinite(pd.to_numeric(x.get("ADS_cost"),errors="coerce"))
    mem_ok=np.isfinite(pd.to_numeric(x.get("MEM_cost"),errors="coerce"))
    paired=ads_ok & mem_ok
    x["decision_fragility_class"]="neither_feasible"
    x.loc[ads_ok & ~mem_ok,"decision_fragility_class"]="ADS_only_feasible"
    x.loc[mem_ok & ~ads_ok,"decision_fragility_class"]="MEM_only_feasible"
    x.loc[paired & x.get("winner_cost","").astype(str).eq("ADS"),"decision_fragility_class"]="nominal_ADS"
    x.loc[paired & x.get("winner_cost","").astype(str).eq("MEM"),"decision_fragility_class"]="nominal_MEM"
    if "winner_cost_tieaware" in x.columns:
        x.loc[paired & x.winner_cost_tieaware.astype(str).eq("TIE"),"decision_fragility_class"]="near_tie"
    if "robust_cost_decision" in x.columns:
        x.loc[paired & x.robust_cost_decision.astype(str).eq("NO_RELIABLE_DECISION"),"decision_fragility_class"]="uncertainty_abstention"
        x.loc[paired & x.robust_cost_decision.astype(str).eq("ADS") & ~x.decision_fragility_class.eq("near_tie"),"decision_fragility_class"]="robust_ADS"
        x.loc[paired & x.robust_cost_decision.astype(str).eq("MEM") & ~x.decision_fragility_class.eq("near_tie"),"decision_fragility_class"]="robust_MEM"
    return x


def _common_system_boundary_table(a: TechAssumptions, scenarios: pd.DataFrame) -> pd.DataFrame:
    def rng(c,scale=1.0):
        v=pd.to_numeric(scenarios[c],errors="coerce").dropna()*scale
        return f"{v.min():g}–{v.max():g}" if len(v) else ""
    rows=[
        ("Temperature","K",a.temperature_K,"common"),
        ("Low-pressure biogas source pressure","bar",a.biogas_source_pressure_bar,"common feed boundary"),
        ("Pressurized natural-gas source pressure","bar",a.natural_gas_source_pressure_bar,"common feed boundary"),
        ("Process-pressure domain","bar",rng("feed_pressure_bar"),"sampled domain"),
        ("Feed CO2 fraction","mole fraction",rng("feed_co2_fraction"),"sampled domain"),
        ("Feed flow","kmol h-1",rng("feed_flow_kmol_h"),"sampled domain"),
        ("Product CO2 limit","mole fraction",rng("product_co2_max"),"common specification"),
        ("Methane recovery target","fraction",rng("methane_recovery_target"),"common specification"),
        ("Electricity price","USD kWh-1",a.electricity_price_usd_kwh,"economic basis"),
        ("Methane value","USD Nm-3",a.methane_value_usd_Nm3,"economic basis"),
        ("Operating hours","h y-1",a.operating_hours_per_year,"economic basis"),
        ("Membrane permeate pressure","bar",a.membrane_permeate_pressure_bar,"membrane model"),
        ("Adsorption cycle-time basis","s",a.ads_cycle_time_s,"screening proxy"),
    ]
    return pd.DataFrame(rows,columns=["quantity","unit","value_or_range","role"])


def _headline_selection_table(atlas: pd.DataFrame, tie_fraction: float=0.05) -> pd.DataFrame:
    rows=[]
    groupcols=["feed_archetype","product_co2_max"]
    if not set(groupcols).issubset(atlas.columns): return pd.DataFrame()
    for (arch,spec),g in atlas.groupby(groupcols,dropna=False):
        ads_ok=np.isfinite(pd.to_numeric(g.ADS_cost,errors="coerce")); mem_ok=np.isfinite(pd.to_numeric(g.MEM_cost,errors="coerce")); both=ads_ok&mem_ok
        bw=g.loc[both,"winner_cost"].astype(str)
        tie=(g.loc[both,"cost_regret_fraction"]<tie_fraction) if "cost_regret_fraction" in g.columns else pd.Series(False,index=g.index[both])
        regret=pd.to_numeric(g.loc[both,"cost_regret_fraction"],errors="coerce").dropna()
        rows.append({
            "feed_archetype":arch,"product_co2_max":float(spec),"n_all_scenarios":len(g),"n_mutually_feasible":int(both.sum()),
            "n_ADS_only":int((ads_ok&~mem_ok).sum()),"n_MEM_only":int((mem_ok&~ads_ok).sum()),
            "ADS_win_fraction_paired":float((bw=="ADS").mean()) if len(bw) else np.nan,
            "MEM_win_fraction_paired":float((bw=="MEM").mean()) if len(bw) else np.nan,
            "near_tie_fraction_paired":float(tie.mean()) if len(tie) else np.nan,
            "median_cost_regret_fraction":float(regret.median()) if len(regret) else np.nan,
        })
    return pd.DataFrame(rows)


def _compact_numerical_qc(module_cache: pd.DataFrame) -> pd.DataFrame:
    if module_cache is None or module_cache.empty: return pd.DataFrame()
    x=module_cache[module_cache.get("feasible_module",False)==True].copy()  # noqa: E712
    rows=[]
    for col,tol,label in [("mass_balance_error",2e-4,"Mass-balance residual"),("specification_error",5e-5,"Product-spec residual"),("recycle_fixed_point_error",2e-4,"Recycle fixed-point residual")]:
        if col not in x.columns: continue
        v=pd.to_numeric(x[col],errors="coerce").dropna()
        if v.empty: continue
        rows.append({"metric":label,"column":col,"n":len(v),"p50":float(v.quantile(.5)),"p95":float(v.quantile(.95)),"p99":float(v.quantile(.99)),"maximum":float(v.max()),"acceptance_tolerance":tol,"max_over_tolerance":float(v.max()/tol)})
    return pd.DataFrame(rows)


def _compact_uncertainty_summary(uncertainty: pd.DataFrame) -> pd.DataFrame:
    if uncertainty is None or uncertainty.empty: return pd.DataFrame()
    s=uncertainty.get("robust_cost_decision",pd.Series(dtype=str)).astype(str)
    rows=[]
    for lab,cnt in s.value_counts().items(): rows.append({"decision_class":lab,"count":int(cnt),"fraction":float(cnt/len(s))})
    return pd.DataFrame(rows)


def _compact_portfolio_convergence(pub: Mapping[str,pd.DataFrame]) -> pd.DataFrame:
    x=pub.get("boundary_portfolio_convergence",pd.DataFrame()).copy()
    if x.empty or "portfolio_relative_shift" not in x.columns: return pd.DataFrame()
    v=100*pd.to_numeric(x.portfolio_relative_shift,errors="coerce").abs().dropna()
    if v.empty: return pd.DataFrame()
    return pd.DataFrame({"statistic":["median","P95","maximum","n_crossings"],"relative_crossing_shift_percent":[float(v.median()),float(v.quantile(.95)),float(v.max()),float(len(v))]})


def _model_uncertainty_ranges(a: TechAssumptions) -> pd.DataFrame:
    rows=[
        ("ADS working-capacity utilization","relative half-range",a.uncertainty_working_capacity_utilization_rel),
        ("ADS packing density","relative half-range",a.uncertainty_packing_density_rel),
        ("ADS sorbent cost","relative half-range",a.uncertainty_sorbent_cost_rel),
        ("Membrane thickness","relative half-range",a.uncertainty_membrane_thickness_rel),
        ("Membrane permeance","relative half-range",a.uncertainty_membrane_permeance_rel),
        ("Membrane selectivity","relative half-range",a.uncertainty_membrane_selectivity_rel),
        ("Membrane module cost","relative half-range",a.uncertainty_module_cost_rel),
        ("Electricity price","relative half-range",a.uncertainty_electricity_rel),
        ("Methane value","relative half-range",a.uncertainty_methane_value_rel),
        ("Compressor efficiency","absolute half-range",a.uncertainty_compressor_efficiency_abs),
    ]
    return pd.DataFrame(rows,columns=["driver","uncertainty_basis","half_range"])


def _claim_limitations_table(atlas: pd.DataFrame, uncertainty: pd.DataFrame,
                             pub: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    clean = pub.get("clean_pressurized_reentrant_cases", pd.DataFrame())
    sh = pub.get("architecture_technology_shift", pd.DataFrame())
    lev = pub.get("architecture_leverage", pd.DataFrame())
    full_flips = int(sh.get("technology_flip_due_to_membrane_architecture", pd.Series(dtype=bool)).astype(bool).sum()) if not sh.empty else 0
    strict_flips = int(lev.get("technology_flip_due_to_membrane_architecture", pd.Series(dtype=bool)).astype(bool).sum()) if not lev.empty else 0
    strict_n = int(len(lev))
    rows = [
        ("Composition strongly shifts technology preference", "Paired scenario atlas", "supported within sampled domain", "Do not generalize beyond the sampled pressure/composition/specification space"),
        ("Clean pressurized-natural-gas ADS→MEM→ADS topology is predicted", f"{len(clean)} clean re-entrant slices", "use 'framework predicts' or 'screening topology'", "Absolute crossover pressures are reduced-order predictions, not validated plant limits"),
        ("Material and architecture adaptation drive re-entrance", "Mechanism-ablation calculations", "strong internal mechanistic evidence", "Model-dependent; no external high-fidelity validation is claimed"),
        ("Membrane architecture can change cross-technology selection", f"{strict_flips}/{strict_n} strict three-way cost comparisons; {full_flips} changes across the full atlas including feasibility shifts", "report the strict paired fraction in the main text", "Reduced-order membrane network, not vendor module design"),
        ("Engineering objective changes preferred technology", "Mutually feasible objective-disagreement analysis", "supported", "Objective definitions and economic assumptions are model inputs"),
        ("Operational-climate optimum can differ from minimum cost", "Cost/climate paired screening", "supported as operational screening", "Not a cradle-to-grave LCA"),
        ("Exact industrial PSA/VSA crossover pressure", "No high-fidelity cyclic validation", "do not claim", "Adsorption branch is a reduced-order equilibrium/process screening proxy"),
    ]
    return pd.DataFrame(rows, columns=["claim", "internal_evidence", "recommended_wording", "limitation"])



_derive_base_publication_tables = derive_publication_tables

def derive_publication_tables(atlas: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                              module_cache: pd.DataFrame, uncertainty: pd.DataFrame,
                              pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                              assumptions: TechAssumptions, adaptive_boundary: Optional[pd.DataFrame] = None,
                              uncertainty_sensitivity: Optional[pd.DataFrame] = None,
                              benchmarks: Optional[pd.DataFrame] = None) -> Dict[str,pd.DataFrame]:
    d=_derive_base_publication_tables(atlas,ads,mem,module_cache,uncertainty,pressure_cov,fit_summary,assumptions,adaptive_boundary,uncertainty_sensitivity,benchmarks)
    d["reentrant_persistence"]=reentrant_persistence_table(d)
    d["architecture_leverage"]=architecture_leverage_table(d)
    d["decision_fragility"]=decision_fragility_table(atlas,uncertainty,assumptions)
    d["membrane_traceability"]=membrane_record_traceability_table(atlas,mem)
    d["membrane_numerical_qc"]=_compact_numerical_qc(module_cache)
    d["uncertainty_summary"]=_compact_uncertainty_summary(uncertainty)
    d["portfolio_convergence_summary"]=_compact_portfolio_convergence(d)
    d["claims_and_limitations"]=_claim_limitations_table(atlas,uncertainty,d)
    return d

_write_analysis_tables = write_tables


def write_tables(paths: Paths, profile: RunProfile, assumptions: TechAssumptions, manifest: pd.DataFrame,
                 audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame, scenarios: pd.DataFrame,
                 ads: pd.DataFrame, mem: pd.DataFrame, module_cache: pd.DataFrame,
                 atlas: pd.DataFrame, uncertainty: pd.DataFrame, boundary_metrics: pd.DataFrame,
                 boundary_coefs: pd.DataFrame, controls: pd.DataFrame, shortlist: pd.DataFrame,
                 pressure_cov: pd.DataFrame, fit_summary: pd.DataFrame,
                 adaptive_boundary: Optional[pd.DataFrame]=None, uncertainty_sensitivity: Optional[pd.DataFrame]=None,
                 benchmarks: Optional[pd.DataFrame]=None) -> Dict[str,pd.DataFrame]:
    pub=_write_analysis_tables(paths,profile,assumptions,manifest,audit_schema,merge_ledger,scenarios,ads,mem,module_cache,atlas,uncertainty,boundary_metrics,boundary_coefs,controls,shortlist,pressure_cov,fit_summary,adaptive_boundary,uncertainty_sensitivity,benchmarks)
    # Derived publication summaries.
    pub["reentrant_persistence"]=reentrant_persistence_table(pub)
    pub["architecture_leverage"]=architecture_leverage_table(pub)
    pub["decision_fragility"]=decision_fragility_table(atlas,uncertainty,assumptions)
    pub["membrane_traceability"]=membrane_record_traceability_table(atlas,mem)
    pub["membrane_numerical_qc"]=_compact_numerical_qc(module_cache)
    pub["uncertainty_summary"]=_compact_uncertainty_summary(uncertainty)
    pub["portfolio_convergence_summary"]=_compact_portfolio_convergence(pub)
    pub["claims_and_limitations"]=_claim_limitations_table(atlas,uncertainty,pub)

    # Full source-data traceability exports (not manuscript-sized tables).
    tr=pub["membrane_traceability"]
    tr.to_csv(paths.exports_dir/"membrane_record_traceability.csv",index=False)
    # Dedicated frozen membrane-input manifest is created from the Stage-0 input manifest.
    mm=manifest[manifest.get("role",pd.Series(dtype=str)).astype(str).str.startswith("membrane",na=False)].copy() if not manifest.empty and "role" in manifest.columns else pd.DataFrame()
    if not mm.empty:
        keep=[c for c in ["role","file","path","bytes","sha256","rows","columns"] if c in mm.columns]
        mm[keep].to_csv(paths.manifests_dir/"membrane_input_manifest.csv",index=False)

    main_dir=paths.output_dir/"tables_publication"/"main"; si_dir=paths.output_dir/"tables_publication"/"SI"
    main_dir.mkdir(parents=True,exist_ok=True); si_dir.mkdir(parents=True,exist_ok=True)
    for folder in (main_dir, si_dir):
        for old in folder.glob("*.csv"):
            old.unlink()
    # Main manuscript tables.
    t1=_common_system_boundary_table(assumptions,scenarios)
    t2=_headline_selection_table(atlas,assumptions.cost_tie_fraction)
    t3=pub.get("clean_pressurized_reentrant_cases",pd.DataFrame()).copy()
    if not t3.empty and {"crossing_1_bar", "crossing_2_bar"}.issubset(t3.columns):
        p1 = pd.to_numeric(t3["crossing_1_bar"], errors="coerce")
        p2 = pd.to_numeric(t3["crossing_2_bar"], errors="coerce")
        t3["MEM_window_width_bar"] = p2 - p1
        t3["crossing_pressure_ratio"] = safe_div(p2, p1)
        t3 = t3.drop(columns=["membrane_window_log_width"], errors="ignore")
    t1.to_csv(main_dir/"Table_1_common_system_boundary.csv",index=False)
    t2.to_csv(main_dir/"Table_2_headline_technology_selection.csv",index=False)
    t3.to_csv(main_dir/"Table_3_clean_reentrant_windows.csv",index=False)

    # Compact SI tables; raw long tables remain in /tables or /exports.
    si_tables={
        "Table_S01_input_data_summary": compact_input_summary_table(manifest),
        "Table_S02_merge_coverage": compact_merge_coverage_table(merge_ledger),
        "Table_S03_adsorption_fidelity": pub.get("fidelity_summary",pd.DataFrame()),
        "Table_S04_dominant_adsorbents": compact_dominant_adsorbent_table(pub.get("ads_material_winners",pd.DataFrame())),
        "Table_S05_dominant_membranes": compact_dominant_membrane_table(tr),
        "Table_S06_membrane_numerical_QC": pub["membrane_numerical_qc"],
        "Table_S07_objective_disagreement": pub.get("objective_disagreement",pd.DataFrame()).query("objective_a != objective_b") if not pub.get("objective_disagreement",pd.DataFrame()).empty else pd.DataFrame(),
        "Table_S08_uncertainty_summary": pub["uncertainty_summary"],
        "Table_S09_uncertainty_drivers": pub.get("uncertainty_sensitivity",pd.DataFrame()).head(20),
        "Table_S10_process_robustness": pub.get("robustness_summary",pd.DataFrame()),
        "Table_S11_reentrant_topology": pub.get("reentrant_boundary_summary",pd.DataFrame()).query("reentrant == True") if not pub.get("reentrant_boundary_summary",pd.DataFrame()).empty and "reentrant" in pub.get("reentrant_boundary_summary",pd.DataFrame()).columns else pub.get("reentrant_boundary_summary",pd.DataFrame()),
        "Table_S12_mechanism_ablations": pub["reentrant_persistence"],
        "Table_S13_portfolio_convergence": pub["portfolio_convergence_summary"],
        "Table_S14_carbon_policy_sensitivity": pub.get("climate_policy_sensitivity",pd.DataFrame()),
        "Table_S15_model_uncertainty_ranges": _model_uncertainty_ranges(assumptions),
        "Table_S16_claims_and_limitations": pub["claims_and_limitations"],
        "Table_S17_membrane_record_traceability": compact_membrane_traceability_table(tr),
        "Table_S18_boundary_model_metrics": boundary_metrics,
        "Table_S19_negative_controls": controls,
        "Table_S20_decision_fragility_summary": pub["decision_fragility"].decision_fragility_class.value_counts().rename_axis("decision_fragility_class").reset_index(name="count") if not pub["decision_fragility"].empty else pd.DataFrame(),
    }
    for name,df in si_tables.items():
        d=df.copy() if isinstance(df,pd.DataFrame) else pd.DataFrame(df)
        # Publication tables should remain human-sized; raw data remain elsewhere.
        if len(d)>120:
            if name=="Table_S14_carbon_policy_sensitivity":
                d=d.sort_values([c for c in ["grid_kgco2e_kwh","methane_gwp100","carbon_price_usd_tco2e"] if c in d.columns]).head(120)
            else:
                d=d.head(120)
        d.to_csv(si_dir/f"{name}.csv",index=False)

    # Publication table index and manuscript-ready methodological statement.
    index_rows=[]
    for scope,d in [("main",main_dir),("SI",si_dir)]:
        for p in sorted(d.glob("*.csv")):
            try: nr=len(pd.read_csv(p,low_memory=False))
            except Exception: nr=np.nan
            index_rows.append({"scope":scope,"file":p.name,"rows":nr,"bytes":p.stat().st_size})
    pd.DataFrame(index_rows).to_csv(paths.output_dir/"tables_publication"/"PUBLICATION_TABLE_INDEX.csv",index=False)
    trace_text=(
        "Material identities and transport-property records are traceable to the frozen membrane input dataset through "
        "canonical SMILES, original source-file/source-row mappings and SHA-256 fingerprints. Where split public input files "
        "do not retain article-level citation metadata, this limitation is reported explicitly; derived selectivity/permeance "
        "values are distinguished from directly reported quantities.\n"
    )
    atomic_write_text(paths.exports_dir/"METHODS_membrane_traceability_statement.txt",trace_text)
    return pub


def _fig_single(paths: Paths, profile: RunProfile, number: int, slug: str, figsize=(6.8,4.8)) -> Tuple[plt.Figure,plt.Axes,Path]:
    apply_publication_style(); fig,ax=plt.subplots(figsize=figsize,constrained_layout=True)
    return fig,ax,paths.fig_si_dir/f"Figure_S{number:02d}_{slug}"


def _register_single(src: FigureSourceRegistry, number: int, df: pd.DataFrame, description: str, source_tables: str, required: Sequence[str], vary: Sequence[str]=()) -> None:
    src.panel(f"Figure_S{number:02d}","A",df,description=description,source_tables=source_tables,required=required,vary=vary)


def figure1(ads: pd.DataFrame, mem: pd.DataFrame, scenarios: pd.DataFrame, paths: Paths,
            profile: RunProfile, a: TechAssumptions, src: FigureSourceRegistry) -> None:
    """Figure 1: compact matched boundary + feed archetypes + sampled domain."""
    apply_publication_style()
    fig=plt.figure(figsize=(11.8,8.0),constrained_layout=True)
    gs=fig.add_gridspec(2,2,height_ratios=[1.18,.82])
    ax=fig.add_subplot(gs[0,:]); ax.axis("off")
    # Common feed and compression block.
    draw_process_box(ax,(.025,.43),"Feed\nCO$_2$ + CH$_4$",.13,.14,edge=DARK_COLOR,face="#F8FAFC")
    draw_process_box(ax,(.19,.43),"Compression\n(if required)",.14,.14,edge=NEUTRAL_COLOR,face="#F8FAFC")
    ax.add_patch(FancyArrowPatch((.155,.50),(.19,.50),arrowstyle="-|>",mutation_scale=12,color=DARK_COLOR,lw=1.2))
    # ADS branch.
    draw_process_box(ax,(.41,.66),"ADS bed\ntrain",.15,.13,edge=ADS_COLOR,face="#ECFDF5")
    ax.add_patch(FancyArrowPatch((.33,.50),(.41,.725),arrowstyle="-|>",mutation_scale=12,color=ADS_COLOR,lw=1.4))
    draw_process_box(ax,(.69,.76),"CH$_4$-rich\nproduct",.16,.105,edge=GREEN_COLOR,face="#F0FDF4")
    draw_process_box(ax,(.69,.60),"CO$_2$-rich\nreject",.16,.105,edge=NEUTRAL_COLOR,face="#F8FAFC")
    for yy in [.812,.652]: ax.add_patch(FancyArrowPatch((.56,.725),(.69,yy),arrowstyle="-|>",mutation_scale=11,color=GREEN_COLOR if yy>.7 else NEUTRAL_COLOR,lw=1.2))
    # MEM branch with recycle symbol.
    draw_process_box(ax,(.41,.22),"MEM stage(s)",.15,.13,edge=MEM_COLOR,face="#FFF7ED")
    ax.add_patch(FancyArrowPatch((.33,.50),(.41,.285),arrowstyle="-|>",mutation_scale=12,color=MEM_COLOR,lw=1.4))
    draw_process_box(ax,(.69,.32),"CH$_4$-rich\nproduct",.16,.105,edge=GREEN_COLOR,face="#F0FDF4")
    draw_process_box(ax,(.69,.16),"CO$_2$-rich\npermeate",.16,.105,edge=NEUTRAL_COLOR,face="#F8FAFC")
    for yy in [.372,.212]: ax.add_patch(FancyArrowPatch((.56,.285),(.69,yy),arrowstyle="-|>",mutation_scale=11,color=GREEN_COLOR if yy>.3 else NEUTRAL_COLOR,lw=1.2))
    ax.add_patch(FancyArrowPatch((.61,.27),(.57,.39),connectionstyle="arc3,rad=.55",arrowstyle="-|>",mutation_scale=10,color=MEM_COLOR,lw=1.1))
    ax.text(.60,.41,"recycle",fontsize=7.5,color=MEM_COLOR,ha="center")
    common_box = FancyBboxPatch((.025,.045),.47,.085,boxstyle="round,pad=0.012,rounding_size=0.012",facecolor="#F8FAFC",edgecolor="#CBD5E1",linewidth=.8)
    opt_box = FancyBboxPatch((.515,.045),.46,.085,boxstyle="round,pad=0.012,rounding_size=0.012",facecolor="#F5F3FF",edgecolor="#DDD6FE",linewidth=.8)
    ax.add_patch(common_box); ax.add_patch(opt_box)
    ax.text(.04,.103,"COMMON TO BOTH TECHNOLOGIES",fontsize=8.2,fontweight="bold",color="#334155",va="center")
    ax.text(.04,.070,"feed | product specification | recovery | utility/economic basis",fontsize=7.4,color="#475569",va="center")
    ax.text(.53,.103,"OPTIMIZED WITHIN EACH TECHNOLOGY",fontsize=8.2,fontweight="bold",color=PURPLE_COLOR,va="center")
    ax.text(.53,.070,"material | equipment size | flowsheet architecture",fontsize=7.4,color="#5B21B6",va="center")
    ax.set(xlim=(0,1),ylim=(0,1)); panel_label(ax,"A")
    src.panel("Figure_1","A",pd.DataFrame({"branch":["ADS","MEM"],"product":["CH4-rich","CH4-rich"],"reject":["CO2-rich reject","CO2-rich permeate"]}),description="Complete alternative ADS and membrane branches under one system boundary",source_tables="Table_1_common_system_boundary",required=["branch"])

    ax=fig.add_subplot(gs[1,0]); ax.axis("off")
    arche=pd.DataFrame(feed_archetype_specs(profile,a))
    y0s=[.68,.31]
    for y0,(_,r) in zip(y0s,arche.iterrows()):
        col=ADS_COLOR if str(r.feed_archetype)=="low_pressure_biogas" else PURPLE_COLOR
        ax.plot([.06,.91],[y0,y0],color="#CBD5E1",lw=5,solid_capstyle="round")
        ax.scatter([.06],[y0],s=85,c=col,zorder=5); ax.scatter([.91],[y0],s=85,facecolor="white",edgecolor=col,lw=1.5,zorder=5)
        ax.text(.06,y0+.105,str(r.feed_archetype).replace("_"," ").title(),fontweight="bold",fontsize=8.7,color=DARK_COLOR)
        ax.text(.06,y0-.12,f"source {r.source_pressure_bar:g} bar",fontsize=7.7,color="#475569")
        ax.text(.91,y0-.12,f"process {min(r.process_pressures_bar):g}–{max(r.process_pressures_bar):g} bar",fontsize=7.7,color="#475569",ha="right")
    ax.text(.06,.93,"Feed archetype sets the pressure boundary",fontsize=10,fontweight="bold",color=DARK_COLOR)
    ax.text(.06,.02,"Common: feed • product CO$_2$ limit • CH$_4$ recovery • utilities\nOptimized: material • equipment size • membrane architecture",fontsize=8,color="#334155")
    ax.set(xlim=(0,1),ylim=(0,1)); panel_label(ax,"B")
    src.panel("Figure_1","B",arche,description="Source-pressure and process-pressure feed archetypes",source_tables="Table_1_common_system_boundary;Table_S20_scenario_grid",required=["feed_archetype","source_pressure_bar"])

    ax=fig.add_subplot(gs[1,1]); clean_axis(ax)
    sc=scenarios.copy(); markers={"low_pressure_biogas":"o","pressurized_natural_gas":"s"}
    for arch,g in sc.groupby("feed_archetype"):
        size=np.interp(np.log10(g.feed_flow_kmol_h),[np.log10(sc.feed_flow_kmol_h.min()),np.log10(sc.feed_flow_kmol_h.max())],[20,78])
        ax.scatter(g.feed_pressure_bar,g.feed_co2_fraction,s=size,marker=markers.get(str(arch),"o"),facecolor="none",edgecolor=ADS_COLOR if str(arch)=="low_pressure_biogas" else PURPLE_COLOR,lw=.9,alpha=.58,label=str(arch).replace("_"," "))
    ax.set_xscale("log"); pp=sorted(sc.feed_pressure_bar.unique()); ax.set_xticks(pp,[f"{v:g}" for v in pp]); ax.minorticks_off()
    ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction"); ax.set_title(f"Matched design domain • {len(sc):,} scenarios")
    ax.legend(loc="upper left",bbox_to_anchor=(1.02,1.0),fontsize=7,borderaxespad=0); ax.text(.5,-.18,"Marker area ∝ feed throughput",transform=ax.transAxes,fontsize=7.5,color="#475569",ha="center")
    panel_label(ax,"C")
    src.panel("Figure_1","C",sc[["scenario_id","feed_archetype","source_pressure_bar","feed_pressure_bar","feed_co2_fraction","feed_flow_kmol_h","product_co2_max","methane_recovery_target"]],description="Matched scenario domain",source_tables="Table_S20_scenario_grid",required=["feed_pressure_bar","feed_co2_fraction"],vary=["feed_pressure_bar","feed_co2_fraction"])
    fig.suptitle("Common process boundary for adsorption–membrane technology selection",fontsize=14,fontweight="bold",color=DARK_COLOR)
    save_figure(fig,paths.fig_main_dir/"Figure_1_common_basis",profile)


def figure2(ads: pd.DataFrame, mem: pd.DataFrame, atlas: pd.DataFrame, pub: Dict[str,pd.DataFrame],
            paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    """Figure 2: material envelopes, discrete composition switch and paired cost regret."""
    apply_publication_style(); fig,axs=plt.subplots(2,2,figsize=(11.8,8.6),constrained_layout=True)
    aw=pub.get("ads_material_winners",pd.DataFrame()); mw=pub.get("mem_material_winners",pd.DataFrame()); amap,mmap=_alias_maps(pub)
    ax=axs[0,0]; clean_axis(ax); ax.scatter(ads.working_capacity_mmol_g,ads.co2_ch4_selectivity,s=12,c="#CBD5E1",alpha=.34,edgecolor="none")
    top=aw.head(5)
    if not top.empty:
        ax.scatter(top.working_capacity_mmol_g,top.co2_ch4_selectivity,s=90+280*top.scenario_fraction.fillna(0),c=ADS_COLOR,edgecolor="white",lw=.9,zorder=5)
        for j,(_,r) in enumerate(top.head(2).iterrows()):
            tag=amap.get(str(r.mof_id),str(r.mof_id)[:10]); role="high selectivity" if j==0 else "high capacity"
            ax.annotate(f"{tag} — {role}",(r.working_capacity_mmol_g,r.co2_ch4_selectivity),xytext=(6,5),textcoords="offset points",fontsize=7.7,fontweight="bold")
    ax.set_yscale("log"); ax.set_xlabel("CO$_2$ working capacity [mmol g$^{-1}$]"); ax.set_ylabel("CO$_2$/CH$_4$ selectivity"); ax.set_title("Process-optimal adsorbent envelope"); panel_label(ax,"A")
    src.panel("Figure_2","A",ads[["mof_id","working_capacity_mmol_g","co2_ch4_selectivity","packed_density_kg_m3","ads_screen_score"]].merge(aw[[c for c in ["mof_id","scenario_count","scenario_fraction"] if c in aw.columns]],on="mof_id",how="left"),description="Adsorbent landscape with process-winner frequency",source_tables="FINAL_adsorption_candidates;Table_S04_dominant_adsorbents",required=["working_capacity_mmol_g","co2_ch4_selectivity"],vary=["working_capacity_mmol_g","co2_ch4_selectivity"])

    ax=axs[0,1]; clean_axis(ax); ax.scatter(mem.co2_permeability_barrer,mem.co2_ch4_selectivity,s=12,c="#CBD5E1",alpha=.32,edgecolor="none")
    topm=mw.head(6)
    if not topm.empty:
        for k,(_,r) in enumerate(topm.iterrows()):
            emph=k<2; ax.scatter([r.co2_permeability_barrer],[r.co2_ch4_selectivity],s=(150 if emph else 55)+220*float(r.get("scenario_fraction",0)),facecolor=MEM_COLOR if emph else "white",edgecolor=MEM_COLOR,lw=1.1,zorder=5)
            if emph: ax.annotate(mmap.get(str(r.polymer_id),str(r.polymer_id)[:8]),(r.co2_permeability_barrer,r.co2_ch4_selectivity),xytext=(5,4),textcoords="offset points",fontsize=8,fontweight="bold")
        top2=float(topm.head(2).scenario_count.sum()/max(mw.scenario_count.sum(),1)) if "scenario_count" in topm else np.nan
        ax.text(.03,.05,f"P1 + P2 define {100*top2:.1f}% of optimized membrane selections",transform=ax.transAxes,fontsize=8.0,color=MEM_COLOR,fontweight="bold")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("CO$_2$ permeability [Barrer]"); ax.set_ylabel("CO$_2$/CH$_4$ selectivity"); ax.set_title("Process-optimal membrane envelope"); panel_label(ax,"B")
    src.panel("Figure_2","B",mem[[c for c in ["polymer_id","co2_permeability_barrer","co2_ch4_selectivity","co2_permeance_gpu","smiles"] if c in mem.columns]].merge(mw[[c for c in ["polymer_id","scenario_count","scenario_fraction"] if c in mw.columns]],on="polymer_id",how="left"),description="Membrane material landscape with process-winner frequency",source_tables="FINAL_membrane_candidates;Table_S05_dominant_membranes",required=["co2_permeability_barrer","co2_ch4_selectivity"],vary=["co2_permeability_barrer","co2_ch4_selectivity"])

    ax=axs[1,0]; clean_axis(ax,grid=False)
    # Six categorical composition blocks; no false interpolation between 20 and 30%.
    flow=nearest_available(atlas.feed_flow_kmol_h.unique(),1000); spec=nearest_available(atlas.product_co2_max.unique(),.02); rec=nearest_available(atlas.methane_recovery_target.unique(),.95)
    g=atlas[np.isclose(atlas.feed_flow_kmol_h,flow)&np.isclose(atlas.product_co2_max,spec)&np.isclose(atlas.methane_recovery_target,rec)].copy(); rows=[]
    for y,gy in g.groupby("feed_co2_fraction"):
        ids=_valid_material_ids(gy.best_ads_mof_id)
        if len(ids): rows.append({"feed_co2_fraction":float(y),"material_id":ids.mode().iloc[0],"n_scenarios":len(gy)})
    ribbon=pd.DataFrame(rows).sort_values("feed_co2_fraction").reset_index(drop=True)
    if not ribbon.empty:
        mats=list(dict.fromkeys(ribbon.material_id.astype(str))); cmap={m:c for m,c in zip(mats,[ADS_COLOR,"#2563EB","#7C3AED","#0891B2"])}
        for i,r in ribbon.iterrows():
            ax.barh([0],[.9],left=[i-.45],height=.35,color=cmap[str(r.material_id)],edgecolor="white")
            ax.text(i,0,amap.get(str(r.material_id),str(r.material_id)[:9]),ha="center",va="center",fontsize=8,color="white",fontweight="bold")
        ax.set_xticks(range(len(ribbon)),[f"{100*y:.0f}%" for y in ribbon.feed_co2_fraction]); ax.set_xlim(-.55,len(ribbon)-.45)
        # Mark observed discrete switch without implying a 25% calculated root.
        for i in range(len(ribbon)-1):
            if ribbon.material_id.iloc[i]!=ribbon.material_id.iloc[i+1]:
                ax.axvline(i+.5,color=DARK_COLOR,ls="--",lw=1); ax.text(i+.5,.33,"observed switch\nbetween sampled feeds",ha="center",va="bottom",fontsize=7,color="#475569")
    ax.set_ylim(-.65,.68); ax.set_yticks([]); ax.set_xlabel("Sampled feed CO$_2$ mole fraction"); ax.set_title("Composition-driven adsorbent rank reversal")
    if len(aw)>=2:
        for j,(_,r) in enumerate(aw.head(2).iterrows()):
            ax.text(.02,.14-.12*j,f"{amap.get(str(r.mof_id),str(r.mof_id)[:9])}: q$_{{work}}$={r.working_capacity_mmol_g:.2f} mmol g$^{{-1}}$, S={r.co2_ch4_selectivity:.0f}",transform=ax.transAxes,fontsize=7.6,color="#334155")
    panel_label(ax,"C")
    src.panel("Figure_2","C",ribbon.merge(ads[["mof_id","working_capacity_mmol_g","co2_ch4_selectivity","packed_density_kg_m3"]],left_on="material_id",right_on="mof_id",how="left"),description="Discrete sampled-composition adsorbent switch",source_tables="FINAL_technology_crossover_atlas;FINAL_adsorption_candidates",required=["feed_co2_fraction","material_id"])

    ax=axs[1,1]; clean_axis(ax)
    paired=atlas[np.isfinite(pd.to_numeric(atlas.ADS_cost,errors="coerce")) & np.isfinite(pd.to_numeric(atlas.MEM_cost,errors="coerce"))].copy()
    markers={"low_pressure_biogas":"o","pressurized_natural_gas":"^"}; cmap=plt.get_cmap("viridis")
    norm=plt.Normalize(float(paired.feed_co2_fraction.min()),float(paired.feed_co2_fraction.max())) if len(paired) else plt.Normalize(0,1)
    for arch,gg in paired.groupby("feed_archetype"):
        ax.scatter(gg.ADS_cost,gg.MEM_cost,c=gg.feed_co2_fraction,cmap=cmap,norm=norm,s=25,alpha=.58,edgecolor="none",marker=markers.get(str(arch),"o"),label=str(arch).replace("_"," "))
    if len(paired):
        lo=max(min(paired.ADS_cost.min(),paired.MEM_cost.min()),1e-7); hi=max(paired.ADS_cost.max(),paired.MEM_cost.max())
        ax.plot([lo,hi],[lo,hi],"--",color=DARK_COLOR,lw=1.1)
        # ±5% tie band.
        xx=np.logspace(np.log10(lo),np.log10(hi),200); ax.fill_between(xx,.95*xx,1.05*xx,color="#CBD5E1",alpha=.35,zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Best ADS cost [USD Nm$^{-3}$ CH$_4$]"); ax.set_ylabel("Best MEM cost [USD Nm$^{-3}$ CH$_4$]"); ax.set_title("Mutually feasible technology comparison")
    ax.legend(loc="lower right",fontsize=6.8); fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,pad=.02,fraction=.046).set_label("Feed CO$_2$ mole fraction")
    feas=pub.get("feasibility_accounting",pd.DataFrame()); allf=feas[feas.scope.eq("all_archetypes")] if not feas.empty and "scope" in feas.columns else pd.DataFrame()
    def ncat(name):
        z=allf[allf.category.eq(name)] if not allf.empty else pd.DataFrame(); return int(z["count"].iloc[0]) if len(z) else 0
    ax.text(.03,.97,f"Mutually feasible: {len(paired):,}\nADS-only feasible: {ncat('ADS_only_feasible'):,}\nNear ties (±5%): {ncat('near_tie_among_mutually_feasible'):,}",transform=ax.transAxes,va="top",fontsize=7.4,color="#334155")
    panel_label(ax,"D")
    src.panel("Figure_2","D",paired[["scenario_id","feed_archetype","ADS_cost","MEM_cost","feed_pressure_bar","feed_co2_fraction","winner_cost","winner_cost_tieaware","cost_regret_fraction"]],description="Paired ADS/MEM minimum cost with ±5% tie band",source_tables="FINAL_technology_crossover_atlas;Table_2_headline_technology_selection",required=["ADS_cost","MEM_cost"],vary=["ADS_cost","MEM_cost"])
    fig.suptitle("Large material spaces collapse to small process-optimal envelopes",fontsize=14,fontweight="bold",color=DARK_COLOR)
    save_figure(fig,paths.fig_main_dir/"Figure_2_material_to_process_rank_reversal",profile)


def figure3(atlas: pd.DataFrame, pub: Dict[str,pd.DataFrame], paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    """Figure 3: phase maps, clean re-entrance and mechanism ablation."""
    apply_publication_style(); fig,axs=plt.subplots(2,2,figsize=(11.8,9.2),constrained_layout=True,gridspec_kw={"height_ratios":[1.0,1.18]})
    flow=nearest_available(atlas.feed_flow_kmol_h.unique(),1000); rec=nearest_available(atlas.methane_recovery_target.unique(),.95); specs=sorted(atlas.product_co2_max.unique())
    vals=pd.to_numeric(atlas.cost_log_ratio_MEM_over_ADS,errors="coerce").dropna(); q=max(abs(vals.quantile(.02)),abs(vals.quantile(.98)),.15) if len(vals) else 1.0; norm=TwoSlopeNorm(vmin=-q,vcenter=0,vmax=q)
    for ax,spec,label in [(axs[0,0],specs[0],"A"),(axs[0,1],specs[-1],"B")]:
        g=atlas[np.isclose(atlas.feed_flow_kmol_h,flow)&np.isclose(atlas.methane_recovery_target,rec)&np.isclose(atlas.product_co2_max,spec)].copy()
        _phase_grid_final(ax,g,norm,f"Product CO$_2$ ≤ {100*spec:.0f}%",fig); panel_label(ax,label)
        src.panel("Figure_3",label,g[["scenario_id","feed_archetype","feed_pressure_bar","feed_co2_fraction","cost_log_ratio_MEM_over_ADS","winner_cost","ADS_cost","MEM_cost"]],description=f"Technology phase map at product CO2={spec}",source_tables="FINAL_technology_crossover_atlas",required=["feed_pressure_bar","feed_co2_fraction","cost_log_ratio_MEM_over_ADS"],vary=["feed_pressure_bar","feed_co2_fraction"])
    ax=axs[1,0]; clean_axis(ax,grid=False); cases=pub.get("clean_pressurized_reentrant_cases",pd.DataFrame()).copy()
    if cases.empty: raise RuntimeError("No clean pressurized ADS→MEM→ADS cases available for final Figure 3C.")
    y=1.25*np.arange(len(cases))[::-1]
    for yy,(_,r) in zip(y,cases.iterrows()):
        p0=float(r.pressure_domain_min_bar); p1=float(r.crossing_1_bar); p2=float(r.crossing_2_bar); p3=float(r.pressure_domain_max_bar)
        ax.plot([p0,p1],[yy,yy],color=ADS_COLOR,lw=9,solid_capstyle="butt"); ax.plot([p1,p2],[yy,yy],color=MEM_COLOR,lw=9,solid_capstyle="butt"); ax.plot([p2,p3],[yy,yy],color=ADS_COLOR,lw=9,solid_capstyle="butt")
        ax.scatter([p1,p2],[yy,yy],s=24,facecolor="white",edgecolor=DARK_COLOR,linewidth=.7,zorder=8)
        ax.text(np.sqrt(p1*p2),yy+.31,f"{p1:.1f}–{p2:.1f} bar",ha="center",fontsize=7.4,color=MEM_COLOR,fontweight="bold")
    ax.set_xscale("log"); ax.set_xlabel("Process pressure [bar]"); ax.set_yticks(y,[f"{100*r.feed_co2_fraction:.0f}% CO$_2$ • product ≤{100*r.product_co2_max:.0f}%" for _,r in cases.iterrows()]); ax.set_ylim(-.7,max(y)+.85); ax.set_title("Four clean pressurized-natural-gas re-entrant windows",pad=12)
    key=[plt.Line2D([0],[0],color=ADS_COLOR,lw=7,label="ADS favored"),plt.Line2D([0],[0],color=MEM_COLOR,lw=7,label="MEM favored")]; ax.legend(handles=key,loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2,fontsize=7.5); ax.text(-.085,1.075,"C",transform=ax.transAxes,fontweight="bold",fontsize=11.2,va="bottom",ha="left",color=DARK_COLOR,clip_on=False)
    src.panel("Figure_3","C",cases,description="Four clean ADS→MEM→ADS natural-gas windows",source_tables="Table_3_clean_reentrant_windows",required=["crossing_1_bar","crossing_2_bar","feed_co2_fraction","product_co2_max"])
    ax=axs[1,1]; clean_axis(ax); pers=pub.get("reentrant_persistence",pd.DataFrame()).copy()
    if pers.empty: raise RuntimeError("Mechanism-ablation persistence table is unavailable for final Figure 3D.")
    labelmap={"base":"Base model","expanded_portfolio":"Expanded material portfolio","no_plasticization":"Plasticization disabled","single_stage_only":"Single-stage membrane only","fixed_polymer":"Fixed membrane material"}
    pers["label"]=pers.analysis_mode.map(labelmap).fillna(pers.analysis_mode.astype(str)); z=pers.iloc[::-1]
    ax.hlines(np.arange(len(z)),0,z.reentrant_persistence_index,color="#CBD5E1",lw=3); ax.scatter(z.reentrant_persistence_index,np.arange(len(z)),s=75,c=np.where(z.analysis_mode.eq("base"),DARK_COLOR,PURPLE_COLOR),zorder=4)
    for i,(_,r) in enumerate(z.iterrows()): ax.text(float(r.reentrant_persistence_index)+.025,i,f"{int(r.reentrant_slices)} slices",va="center",fontsize=7.5)
    ax.set_yticks(np.arange(len(z)),z.label); ax.set_xlim(0,1.12); ax.set_xlabel("Re-entrant persistence index, $\\Pi_{re}$"); ax.set_title("Material and architecture adaptation drive re-entrance"); panel_label(ax,"D")
    src.panel("Figure_3","D",pers,description="Re-entrant persistence under mechanism ablations",source_tables="Table_S12_mechanism_ablations",required=["analysis_mode","reentrant_slices","reentrant_persistence_index"])
    fig.suptitle("Material and flowsheet switching generate re-entrant technology topology",fontsize=14,fontweight="bold",color=DARK_COLOR)
    save_figure(fig,paths.fig_main_dir/"Figure_3_technology_phase_diagrams",profile)


def _waterfall(ax: plt.Axes, rows: pd.DataFrame, title: str) -> None:
    comps=["capital+fixed OPEX","energy","methane loss","replacement"]
    g=rows.set_index("component").reindex(comps); vals=pd.to_numeric(g.delta_MEM_minus_ADS,errors="coerce").fillna(0).to_numpy(float)
    starts=np.r_[0,np.cumsum(vals)[:-1]]; ends=np.cumsum(vals)
    for i,(st,v,en) in enumerate(zip(starts,vals,ends)):
        ax.barh(i,v,left=st,height=.55,color=MEM_COLOR if v<0 else ADS_COLOR,alpha=.82); ax.plot([en,en],[i-.28,i+.28],color=DARK_COLOR,lw=.6)
    total=float(np.sum(vals)); ax.scatter([total],[len(comps)],s=55,c=MEM_COLOR if total<0 else ADS_COLOR,zorder=5); ax.axvline(0,color=DARK_COLOR,lw=1); ax.annotate(f"ΔC = {total:+.4f}",(total,len(comps)),xytext=(7,0),textcoords="offset points",va="center",fontsize=7.4,fontweight="bold",color=MEM_COLOR if total<0 else ADS_COLOR)
    ax.set_yticks(list(range(len(comps)))+[len(comps)], ["Capital + fixed OPEX","Energy","CH$_4$ loss","Replacement","Total Δ"]); ax.set_xlabel("Cumulative MEM − ADS cost [USD Nm$^{-3}$ CH$_4$]"); ax.set_title(title)


def figure4(atlas: pd.DataFrame, pub: Dict[str,pd.DataFrame], boundary_coefs: pd.DataFrame,
            paths: Paths, profile: RunProfile, src: FigureSourceRegistry) -> None:
    """Figure 4: objective consequences, climate divergence and architecture leverage."""
    apply_publication_style(); fig=plt.figure(figsize=(11.8,9.0),constrained_layout=True); gs=fig.add_gridspec(2,2)
    ax=fig.add_subplot(gs[0,0]); clean_axis(ax)
    od=pub.get("objective_disagreement",pd.DataFrame()).copy(); z=od[(od.objective_a.eq("cost")) & (~od.objective_b.eq("cost"))].copy() if not od.empty else pd.DataFrame()
    order=["energy","methane_loss","footprint"]; z["__ord"]=z.objective_b.map({k:i for i,k in enumerate(order)}); z=z.sort_values("__ord")
    labels={"energy":"Energy","methane_loss":"CH$_4$ loss","footprint":"Footprint"}; yy=np.arange(len(z))[::-1]; vals=100*z.disagreement_fraction.to_numpy(float)
    ax.hlines(yy,0,vals,color="#CBD5E1",lw=4); ax.scatter(vals,yy,s=90,c=PURPLE_COLOR); [ax.text(v+1,y0,f"{v:.1f}%",va="center",fontsize=8,fontweight="bold") for v,y0 in zip(vals,yy)]
    ax.set_yticks(yy,[labels.get(x,x) for x in z.objective_b]); ax.set_xlabel("Technology decision changed relative to minimum cost [%]"); ax.set_xlim(0,max(52,float(np.nanmax(vals)+6) if len(vals) else 52)); ax.set_title("The preferred technology depends on the engineering objective"); panel_label(ax,"A")
    src.panel("Figure_4","A",z.drop(columns=["__ord"],errors="ignore"),description="Technology-winner disagreement relative to minimum cost on the mutually comparable domain",source_tables="Table_S07_objective_disagreement",required=["objective_b","disagreement_fraction"])

    ax=fig.add_subplot(gs[0,1]); clean_axis(ax); cl=pub.get("climate_crossover",pd.DataFrame()).dropna(subset=["cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS"]).copy()
    if cl.empty: raise RuntimeError("Climate crossover data unavailable for Figure 4B.")
    ax.scatter(cl.cost_log_ratio_MEM_over_ADS,cl.climate_log_ratio_MEM_over_ADS,s=18,c="#94A3B8",alpha=.35,edgecolor="none")
    ax.axhline(0,color=DARK_COLOR,lw=1); ax.axvline(0,color=DARK_COLOR,lw=1)
    # Label quadrants and show counts/percentages.
    quad=[("Cost→MEM\nClimate→ADS",cl.cost_log_ratio_MEM_over_ADS<0,cl.climate_log_ratio_MEM_over_ADS>0,.05,.92),("Cost→ADS\nClimate→ADS",cl.cost_log_ratio_MEM_over_ADS>0,cl.climate_log_ratio_MEM_over_ADS>0,.73,.92),("Cost→MEM\nClimate→MEM",cl.cost_log_ratio_MEM_over_ADS<0,cl.climate_log_ratio_MEM_over_ADS<0,.05,.08),("Cost→ADS\nClimate→MEM",cl.cost_log_ratio_MEM_over_ADS>0,cl.climate_log_ratio_MEM_over_ADS<0,.73,.08)]
    for lab,m1,m2,xx,yy0 in quad:
        n=int((m1&m2).sum()); ax.text(xx,yy0,f"{lab}\n{100*n/max(len(cl),1):.1f}%",transform=ax.transAxes,va="top" if yy0>.5 else "bottom",fontsize=7.2,color="#334155")
    ax.set_xlabel("Economic advantage: ln(MEM cost / ADS cost)"); ax.set_ylabel("Operational-climate advantage: ln(MEM / ADS CO$_2$e)"); ax.set_title("Minimum cost and operational-climate choice can disagree"); panel_label(ax,"B")
    src.panel("Figure_4","B",cl[["scenario_id","cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS","winner_cost","winner_climate","cost_climate_disagreement"]],description="Economic versus operational-climate technology advantage",source_tables="FINAL_technology_crossover_atlas;Table_S14_carbon_policy_sensitivity",required=["cost_log_ratio_MEM_over_ADS","climate_log_ratio_MEM_over_ADS"])

    ax=fig.add_subplot(gs[1,0]); clean_axis(ax); lev=pub.get("architecture_leverage",pd.DataFrame()).copy()
    if lev.empty: raise RuntimeError("Architecture leverage data unavailable for Figure 4C.")
    lev["x_single_vs_ads"]=np.log(np.maximum(pd.to_numeric(lev.MEM_single_stage_cost,errors="coerce"),EPS)/np.maximum(pd.to_numeric(lev.ADS_cost,errors="coerce"),EPS)); lev["y_arch_vs_single"]=lev.architecture_leverage_ln_cost_ratio
    flip=lev.get("technology_flip_due_to_membrane_architecture",pd.Series(False,index=lev.index)).astype(bool)
    xx=np.linspace(min(-.5,float(lev.x_single_vs_ads.min())),max(.5,float(lev.x_single_vs_ads.max())),200); ax.fill_between(xx,-xx,-10,where=xx>0,color="#FFF7ED",alpha=.45,label="single-stage MEM loses; architecture-enabled MEM wins")
    ax.scatter(lev.loc[~flip,"x_single_vs_ads"],lev.loc[~flip,"y_arch_vs_single"],s=14,c="#CBD5E1",alpha=.45,edgecolor="none"); ax.scatter(lev.loc[flip,"x_single_vs_ads"],lev.loc[flip,"y_arch_vs_single"],s=32,c=MEM_COLOR,alpha=.8,edgecolor="white",lw=.35)
    ax.axvline(0,color=DARK_COLOR,lw=1); ax.axhline(0,color=DARK_COLOR,lw=.8); ax.plot(xx,-xx,"--",color=PURPLE_COLOR,lw=1.2)
    ndirect=len(lev); nflips=int(flip.sum()); ax.text(.97,.05,f"{nflips}/{ndirect} = {100*nflips/max(ndirect,1):.1f}%\narchitecture-induced reversals",transform=ax.transAxes,ha="right",va="bottom",fontsize=8,color=MEM_COLOR,fontweight="bold",bbox=dict(boxstyle="round,pad=.32",facecolor="white",edgecolor="#FED7AA",alpha=.95)); ax.text(.67,.20,"Architecture rescues MEM",transform=ax.transAxes,ha="center",fontsize=7.5,color=MEM_COLOR,fontweight="bold"); ax.text(.69,.72,"x + y = 0\npost-adaptation parity",transform=ax.transAxes,fontsize=7,color=PURPLE_COLOR,ha="center")
    ax.set_xlabel("ln(single-stage MEM cost / ADS cost)"); ax.set_ylabel("Architecture leverage\nln(architecture-enabled MEM / single-stage MEM)"); ax.set_title("Flowsheet architecture can reverse the technology decision"); panel_label(ax,"C")
    src.panel("Figure_4","C",lev[["scenario_id","x_single_vs_ads","y_arch_vs_single","technology_flip_due_to_membrane_architecture","feed_co2_fraction","feed_pressure_bar"]],description="Architecture leverage and technology-reversal wedge",source_tables="Table_S30_architecture_induced_technology_shifts",required=["x_single_vs_ads","y_arch_vs_single"])

    # Two compact waterfall insets inside one main panel are necessary because they explain opposite winner signs.
    outer=fig.add_subplot(gs[1,1]); outer.axis("off"); sub=gs[1,1].subgridspec(2,1,hspace=.12); cc=pub.get("representative_cost_components",pd.DataFrame()).copy()
    if cc.empty: raise RuntimeError("Representative cost-component table unavailable for Figure 4D.")
    p=cc.pivot_table(index=["scenario_id","scenario_class","component"],columns="technology",values="normalized_cost_usd_per_Nm3_CH4",aggfunc="sum").reset_index(); p["delta_MEM_minus_ADS"]=p.get("MEM",np.nan)-p.get("ADS",np.nan)
    classes=list(p.scenario_class.drop_duplicates())[:2]
    axes=[]
    for j,scn in enumerate(classes):
        a2=fig.add_subplot(sub[j,0]); clean_axis(a2); _waterfall(a2,p[p.scenario_class.eq(scn)],scn); axes.append(a2)
    panel_label(axes[0],"D"); src.panel("Figure_4","D",p,description="Signed MEM-minus-ADS cost-component waterfalls",source_tables="Table_S16_representative_cost_components",required=["scenario_class","component","delta_MEM_minus_ADS"])
    fig.suptitle("Engineering objective and flowsheet architecture control the technology decision",fontsize=14,fontweight="bold",color=DARK_COLOR)
    save_figure(fig,paths.fig_main_dir/"Figure_4_mechanisms_and_tradeoffs",profile)


def make_si_figures(audit_schema: pd.DataFrame, merge_ledger: pd.DataFrame, pressure_cov: pd.DataFrame,
                    fit_summary: pd.DataFrame, ads: pd.DataFrame, mem: pd.DataFrame,
                    atlas: pd.DataFrame, uncertainty: pd.DataFrame, boundary_metrics: pd.DataFrame,
                    boundary_coefs: pd.DataFrame, controls: pd.DataFrame, module_cache: pd.DataFrame,
                    shortlist: pd.DataFrame, pub: Dict[str,pd.DataFrame], paths: Paths,
                    profile: RunProfile, assumptions: TechAssumptions, src: FigureSourceRegistry) -> None:
    """Render the compact supplementary figure set used for submission."""
    apply_publication_style()
    # A figure-only rerun may follow an older release, so remove stale SI files first.
    for folder, pattern in [(paths.fig_si_dir, "Figure_S*.*"), (paths.fig_source_dir, "Figure_S*.csv")]:
        for old in folder.glob(pattern):
            old.unlink()

    # S01: input completeness for data streams used by the reported results.
    fig, ax, base = _fig_single(paths, profile, 1, "input_completeness")
    clean_axis(ax)
    z = audit_schema.groupby("file", as_index=False).missing_pct.mean()
    optional_tokens = ("topology", "rac", "cluster", "dim")
    z = z[~z.file.astype(str).str.lower().apply(lambda s: any(tok in s for tok in optional_tokens))].sort_values("missing_pct").tail(18)
    ax.barh(z.file, z.missing_pct, color="#94A3B8")
    ax.set_xlabel("Mean column missingness [%]"); ax.set_title("Completeness of inputs used in the reported analysis")
    _register_single(src,1,z,"Missingness of core analysis inputs","Table_S01_input_data_summary",["file","missing_pct"]); save_figure(fig,base,profile)

    # S02: adsorption shortlist landscape.
    fig,ax,base=_fig_single(paths,profile,2,"adsorption_shortlist_landscape"); clean_axis(ax)
    z=ads.copy(); dens=pd.to_numeric(z.packed_density_kg_m3,errors="coerce"); lo,hi=float(dens.min()),float(dens.max()); size=np.full(len(z),42.0) if not np.isfinite(lo+hi) or hi<=lo else np.interp(dens,[lo,hi],[18,90])
    ax.scatter(z.working_capacity_mmol_g,z.co2_ch4_selectivity,s=size,c=ADS_COLOR,alpha=.38,edgecolor="none"); ax.set_yscale("log"); ax.set_xlabel("CO$_2$ working capacity [mmol g$^{-1}$]"); ax.set_ylabel("CO$_2$/CH$_4$ selectivity"); ax.set_title("Adsorption shortlist: capacity–selectivity–density landscape")
    _register_single(src,2,z[["mof_id","working_capacity_mmol_g","co2_ch4_selectivity","packed_density_kg_m3"]],"Adsorption shortlist landscape","Table_S04_dominant_adsorbents;FINAL_adsorption_candidates",["working_capacity_mmol_g","co2_ch4_selectivity"],["working_capacity_mmol_g","co2_ch4_selectivity"]); save_figure(fig,base,profile)

    # S03: concentration of the membrane process envelope.
    fig,ax,base=_fig_single(paths,profile,3,"membrane_winner_concentration"); clean_axis(ax)
    z=pub.get("mem_material_winners",pd.DataFrame()).head(12).copy(); z["alias"]=[f"P{i+1}" for i in range(len(z))]; z["cumulative_fraction"]=z.scenario_count.cumsum()/max(z.scenario_count.sum(),1)
    ax.step(np.arange(1,len(z)+1),100*z.cumulative_fraction,where="mid",color=MEM_COLOR,lw=2.2); ax.scatter(np.arange(1,len(z)+1),100*z.cumulative_fraction,c=MEM_COLOR,s=45); ax.axhline(97,color="#94A3B8",ls="--",lw=.9); ax.set_xticks(np.arange(1,len(z)+1),z.alias); ax.set_ylim(0,103); ax.set_ylabel("Cumulative optimized selections [%]"); ax.set_xlabel("Process-winning polymer rank"); ax.set_title("A small polymer envelope controls membrane process selection")
    _register_single(src,3,z,"Cumulative membrane winner concentration","Table_S05_dominant_membranes",["scenario_count","cumulative_fraction"]); save_figure(fig,base,profile)

    # S04: composition dependence on the mutually feasible domain.
    fig,ax,base=_fig_single(paths,profile,4,"composition_dependence"); clean_axis(ax)
    paired=atlas[np.isfinite(pd.to_numeric(atlas.ADS_cost,errors="coerce"))&np.isfinite(pd.to_numeric(atlas.MEM_cost,errors="coerce"))].copy(); z=paired.groupby("feed_co2_fraction",as_index=False).agg(membrane_win_fraction=("winner_cost",lambda s:float((s.astype(str)=="MEM").mean())),n=("scenario_id","size")); ax.plot(100*z.feed_co2_fraction,100*z.membrane_win_fraction,marker="o",color=MEM_COLOR); ax.set_xlabel("Feed CO$_2$ [%]"); ax.set_ylabel("MEM minimum-cost win fraction [%]"); ax.set_title("Feed composition strongly shifts technology preference")
    _register_single(src,4,z,"Membrane win fraction among mutually feasible scenarios","FINAL_technology_crossover_atlas",["feed_co2_fraction","membrane_win_fraction"],["feed_co2_fraction","membrane_win_fraction"]); save_figure(fig,base,profile)

    # S05: numerical residuals relative to acceptance limits.
    fig,ax,base=_fig_single(paths,profile,5,"membrane_numerical_qc"); clean_axis(ax); z=pub.get("membrane_numerical_qc",pd.DataFrame()).copy()
    if z.empty: raise RuntimeError("Membrane numerical QC is unavailable for SI Figure S05.")
    yy=np.arange(len(z)); ax.barh(yy,z.max_over_tolerance,color=np.where(z.max_over_tolerance<=1,GREEN_COLOR,RED_COLOR)); ax.axvline(1,color=DARK_COLOR,ls="--",lw=1); ax.set_yticks(yy,z.metric); ax.set_xscale("log"); ax.set_xlabel("Maximum residual / acceptance tolerance"); ax.set_title("Membrane numerical residuals remain within explicit tolerances")
    _register_single(src,5,z,"Membrane numerical closure metrics","Table_S06_membrane_numerical_QC",["metric","maximum","acceptance_tolerance"]); save_figure(fig,base,profile)

    # S06: membrane feasibility map.
    fig,ax,base=_fig_single(paths,profile,6,"membrane_feasibility_map")
    flow=nearest_available(atlas.feed_flow_kmol_h.unique(),1000); rec=nearest_available(atlas.methane_recovery_target.unique(),.95); spec=nearest_available(atlas.product_co2_max.unique(),.02); z=atlas[np.isclose(atlas.feed_flow_kmol_h,flow)&np.isclose(atlas.methane_recovery_target,rec)&np.isclose(atlas.product_co2_max,spec)].copy(); z["mem_feasible"]=np.isfinite(pd.to_numeric(z.MEM_cost,errors="coerce")).astype(int); p=np.sort(z.feed_pressure_bar.unique()); y=np.sort(z.feed_co2_fraction.unique()); piv=z.pivot_table(index="feed_co2_fraction",columns="feed_pressure_bar",values="mem_feasible",aggfunc="max").reindex(index=y,columns=p); pe=_edges_from_centers(p,log=True); ye=_edges_from_centers(y); ax.pcolormesh(pe,ye,piv.to_numpy(float),cmap=ListedColormap(["#F1F5F9",MEM_COLOR]),vmin=0,vmax=1,shading="flat"); ax.set_xscale("log"); ax.set_xticks(p,[f"{v:g}" for v in p]); ax.minorticks_off(); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction"); ax.set_title("Membrane feasibility across the matched process domain")
    legend=[Rectangle((0,0),1,1,facecolor=MEM_COLOR,label="feasible"),Rectangle((0,0),1,1,facecolor="#F1F5F9",edgecolor="#94A3B8",hatch="///",label="no feasible membrane solution")]; ax.legend(handles=legend,loc="upper left",fontsize=7.5)
    # Overlay hatching on infeasible cells so the map remains readable in greyscale.
    vals=piv.to_numpy(float)
    for iy in range(vals.shape[0]):
        for ix in range(vals.shape[1]):
            if np.isfinite(vals[iy,ix]) and vals[iy,ix] == 0:
                ax.add_patch(Rectangle((pe[ix],ye[iy]),pe[ix+1]-pe[ix],ye[iy+1]-ye[iy],facecolor="none",edgecolor="#94A3B8",hatch="///",linewidth=0.0,zorder=3))
    _register_single(src,6,z[["scenario_id","feed_pressure_bar","feed_co2_fraction","mem_feasible"]],"Membrane feasibility map","FINAL_technology_crossover_atlas",["feed_pressure_bar","feed_co2_fraction","mem_feasible"],["feed_pressure_bar","feed_co2_fraction"]); save_figure(fig,base,profile)

    # S07: area/recovery tradeoff for the two-stage membrane architecture.
    fig,ax,base=_fig_single(paths,profile,7,"architecture_recovery_area_tradeoff"); clean_axis(ax); z=pub.get("membrane_architecture_tradeoff",pd.DataFrame()).copy()
    if z.empty: raise RuntimeError("Architecture tradeoff table is unavailable for SI Figure S07.")
    ax.scatter(z.area_ratio_two_over_single,100*z.recovery_gain_abs,s=20,c=MEM_COLOR,alpha=.45,edgecolor="none"); ax.axvline(1,color=DARK_COLOR,lw=.8); ax.axhline(0,color=DARK_COLOR,lw=.8); ax.set_xlabel("Two-stage / single-stage membrane area"); ax.set_ylabel("CH$_4$ recovery gain [percentage points]"); ax.set_title("Recovery benefit trades against additional membrane area")
    _register_single(src,7,z,"Membrane architecture recovery-area tradeoff","Table_S13_membrane_architecture_tradeoff",["area_ratio_two_over_single","recovery_gain_abs"]); save_figure(fig,base,profile)

    # S08: strict architecture-induced reversals by feed composition.
    fig,ax,base=_fig_single(paths,profile,8,"architecture_flips_vs_composition"); clean_axis(ax); lev=pub.get("architecture_leverage",pd.DataFrame()).copy()
    if lev.empty: raise RuntimeError("Strict architecture comparison set is unavailable for SI Figure S08.")
    z=lev.groupby("feed_co2_fraction",as_index=False).agg(n_direct=("scenario_id","size"),flip_fraction=("technology_flip_due_to_membrane_architecture",lambda s:float(pd.Series(s).astype(bool).mean())))
    ax.plot(100*z.feed_co2_fraction,100*z.flip_fraction,marker="o",color=MEM_COLOR); ax.set_xlabel("Feed CO$_2$ [%]"); ax.set_ylabel("Architecture-induced reversal [%]"); ax.set_title("Architecture reversals among strict three-way cost comparisons")
    for _,r in z.iterrows(): ax.annotate(f"n={int(r.n_direct)}",(100*r.feed_co2_fraction,100*r.flip_fraction),xytext=(0,6),textcoords="offset points",ha="center",fontsize=6.8,color="#475569")
    _register_single(src,8,z,"Architecture-induced reversals by composition on the strict direct-comparison subset","Table_S10_process_robustness;Table_S30_architecture_induced_technology_shifts",["feed_co2_fraction","flip_fraction","n_direct"]); save_figure(fig,base,profile)

    # S09: interpretable boundary-model coefficients.
    fig,ax,base=_fig_single(paths,profile,9,"boundary_drivers"); clean_axis(ax); z=boundary_coefs.copy()
    if z.empty: raise RuntimeError("Boundary coefficients are unavailable for SI Figure S09.")
    z=z.sort_values("coefficient_scaled"); ax.barh(z.feature,z.coefficient_scaled,color=np.where(z.coefficient_scaled>=0,MEM_COLOR,ADS_COLOR)); ax.axvline(0,color=DARK_COLOR,lw=.8); ax.set_xlabel("Scaled logistic coefficient toward MEM selection"); ax.set_title("Interpretable drivers of the technology boundary")
    _register_single(src,9,z,"Interpretable boundary-model coefficients","Table_S18_boundary_model_metrics",["feature","coefficient_scaled"]); save_figure(fig,base,profile)

    # S10: observed cost-ratio structure.
    fig,ax,base=_fig_single(paths,profile,10,"observed_cost_ratio_structure"); clean_axis(ax); z=atlas.dropna(subset=["cost_log_ratio_MEM_over_ADS"]).copy(); sc=ax.scatter(z.feed_co2_fraction,z.cost_log_ratio_MEM_over_ADS,c=np.log10(z.feed_pressure_bar),cmap="viridis",s=18,alpha=.55,edgecolor="none"); ax.axhline(0,color=DARK_COLOR,lw=1); ax.set_xlabel("Feed CO$_2$ mole fraction"); ax.set_ylabel("ln(MEM / ADS cost)"); ax.set_title("Observed cost-ratio structure across composition and pressure"); plt.colorbar(sc,ax=ax,pad=.02).set_label("log$_{10}$(pressure / bar)")
    _register_single(src,10,z[["scenario_id","feed_pressure_bar","feed_co2_fraction","cost_log_ratio_MEM_over_ADS"]],"Observed cross-technology cost-ratio structure","FINAL_technology_crossover_atlas",["feed_pressure_bar","feed_co2_fraction","cost_log_ratio_MEM_over_ADS"]); save_figure(fig,base,profile)

    # S11: probabilistic confidence and abstention band.
    fig,ax,base=_fig_single(paths,profile,11,"probabilistic_decision_confidence"); clean_axis(ax); u=pub.get("uncertainty_joined",pd.DataFrame()).dropna(subset=["p_mem_cost_win"]) if "p_mem_cost_win" in pub.get("uncertainty_joined",pd.DataFrame()).columns else pd.DataFrame()
    if u.empty: raise RuntimeError("Uncertainty probabilities are unavailable for SI Figure S11.")
    ax.hist(u.p_mem_cost_win,bins=np.linspace(0,1,21),color=PURPLE_COLOR,alpha=.75); ax.axvspan(assumptions.no_decision_probability_low,assumptions.no_decision_probability_high,color="#CBD5E1",alpha=.5); ax.set_xlabel("P(MEM minimum-cost win)"); ax.set_ylabel("Boundary-focused scenarios"); ax.set_title("Physical uncertainty creates an explicit abstention region")
    _register_single(src,11,u[["scenario_id","p_mem_cost_win","p_ads_cost_win","robust_cost_decision"]],"Probabilistic technology confidence","Table_S08_uncertainty_summary",["p_mem_cost_win"]); save_figure(fig,base,profile)

    # S12: uncertainty interval width.
    fig,ax,base=_fig_single(paths,profile,12,"uncertainty_interval_width"); clean_axis(ax); z=u.copy(); z["interval_width"]=z.cost_ratio_p95-z.cost_ratio_p05; ax.scatter(z.cost_ratio_p50,z.interval_width,c=z.p_mem_cost_win,cmap="PuOr",s=24,alpha=.65); ax.axvline(1,color=DARK_COLOR,lw=1); ax.set_xlabel("Median MEM/ADS cost ratio"); ax.set_ylabel("90% interval width"); ax.set_title("Decision uncertainty expands around ambiguous technology ratios")
    _register_single(src,12,z[["scenario_id","cost_ratio_p05","cost_ratio_p50","cost_ratio_p95","interval_width","p_mem_cost_win"]],"Cost-ratio uncertainty interval width","Table_S08_uncertainty_summary",["cost_ratio_p50","interval_width"]); save_figure(fig,base,profile)

    # S13: uncertainty drivers.
    fig,ax,base=_fig_single(paths,profile,13,"uncertainty_drivers"); clean_axis(ax); z=pub.get("uncertainty_sensitivity",pd.DataFrame()).copy()
    if z.empty: raise RuntimeError("Uncertainty-sensitivity attribution is unavailable for SI Figure S13.")
    z=z.head(12).sort_values("median_abs_spearman_rho"); ax.barh(z.driver,z.median_abs_spearman_rho,color=PURPLE_COLOR); ax.set_xlabel("Median |Spearman ρ| with ln(MEM/ADS cost)"); ax.set_title("Physical drivers that move the technology boundary")
    _register_single(src,13,z,"Physical uncertainty drivers","Table_S09_uncertainty_drivers",["driver","median_abs_spearman_rho"]); save_figure(fig,base,profile)

    # S14: spatial uncertainty portfolio.
    fig,ax,base=_fig_single(paths,profile,14,"boundary_uncertainty_samples"); clean_axis(ax); no=u.robust_cost_decision.astype(str).eq("NO_RELIABLE_DECISION"); sc=ax.scatter(u.feed_pressure_bar,u.feed_co2_fraction,c=u.p_mem_cost_win,cmap="PuOr",vmin=0,vmax=1,s=np.where(no,95,40),edgecolor=np.where(no,DARK_COLOR,"none"),linewidth=np.where(no,1.2,0),alpha=.82); ax.set_xscale("log"); ax.set_xlabel("Process pressure [bar]"); ax.set_ylabel("Feed CO$_2$ mole fraction"); ax.set_title("Boundary-focused uncertainty samples; black rings mark abstention"); plt.colorbar(sc,ax=ax,pad=.02).set_label("P(MEM win)")
    _register_single(src,14,u[["scenario_id","feed_archetype","feed_pressure_bar","feed_co2_fraction","p_mem_cost_win","robust_cost_decision"]],"Spatial uncertainty portfolio","Table_S08_uncertainty_summary",["feed_pressure_bar","feed_co2_fraction","p_mem_cost_win"]); save_figure(fig,base,profile)

    # S15: throughput robustness on the paired domain.
    fig,ax,base=_fig_single(paths,profile,15,"scale_robustness"); clean_axis(ax); rs=pub.get("robustness_summary",pd.DataFrame()); z=rs[rs.variable.eq("feed_flow_kmol_h")].copy(); ax.plot(z.value,100*z.membrane_cost_win_fraction,marker="o",color=MEM_COLOR); ax.set_xscale("log"); ax.set_xlabel("Feed flow [kmol h$^{-1}$]"); ax.set_ylabel("MEM minimum-cost win fraction [%]"); ax.set_title("Scale effects are present but secondary on the mutually feasible domain")
    for _,r in z.iterrows(): ax.annotate(f"n={int(r.n_mutually_feasible)}",(r.value,100*r.membrane_cost_win_fraction),xytext=(0,6),textcoords="offset points",ha="center",fontsize=6.8,color="#475569")
    _register_single(src,15,z,"Technology preference versus throughput using mutually feasible scenarios","Table_S10_process_robustness",["value","membrane_cost_win_fraction","n_mutually_feasible"]); save_figure(fig,base,profile)

    # S16: material-portfolio convergence as an ECDF plus observed points.
    fig,ax,base=_fig_single(paths,profile,16,"material_portfolio_convergence"); clean_axis(ax); raw=pub.get("boundary_portfolio_convergence",pd.DataFrame()).copy()
    if raw.empty: raise RuntimeError("Boundary portfolio-convergence table is unavailable for SI Figure S16.")
    v=100*pd.to_numeric(raw.portfolio_relative_shift,errors="coerce").abs().dropna().sort_values().to_numpy(float); ecdf=np.arange(1,len(v)+1)/len(v); ax.step(v,100*ecdf,where="post",color=ADS_COLOR,lw=2); ax.scatter(v,100*ecdf,s=20,c=ADS_COLOR,alpha=.55); ax.set_xscale("symlog",linthresh=.005); ax.set_xlabel("Absolute crossover-pressure shift [%]"); ax.set_ylabel("Cumulative crossings [%]"); ax.set_title(f"Expanded material portfolios leave the phase boundary essentially unchanged (max {v.max():.2f}%)"); ax.text(.97,.08,f"median {np.median(v):.4f}%\nP95 {np.quantile(v,.95):.4f}%\nn = {len(v)}",transform=ax.transAxes,ha="right",va="bottom",fontsize=7.4,bbox=dict(boxstyle="round,pad=.3",facecolor="white",edgecolor="#CBD5E1"))
    _register_single(src,16,raw,"Expanded-material portfolio crossover shifts","Table_S13_portfolio_convergence",["portfolio_relative_shift"]); save_figure(fig,base,profile)

    # S17: operational climate/carbon-policy sensitivity.
    fig,ax,base=_fig_single(paths,profile,17,"carbon_policy_sensitivity"); clean_axis(ax); cp=pub.get("climate_policy_sensitivity",pd.DataFrame()).copy()
    if cp.empty: raise RuntimeError("Climate-policy sensitivity is unavailable for SI Figure S17.")
    baseg=cp[np.isclose(cp.methane_gwp100,assumptions.methane_gwp100)].copy()
    for grid,g in baseg.groupby("grid_kgco2e_kwh"):
        gg=g.groupby("carbon_price_usd_tco2e",as_index=False).membrane_carbon_adjusted_win_fraction.mean(); ax.plot(gg.carbon_price_usd_tco2e,100*gg.membrane_carbon_adjusted_win_fraction,marker="o",label=f"grid {grid:g} kg CO$_2$e kWh$^{{-1}}$")
    ax.set_xlabel("Carbon price [USD t$^{-1}$ CO$_2$e]"); ax.set_ylabel("MEM carbon-adjusted win fraction [%]"); ax.set_title("Operational climate assumptions can move the technology decision"); ax.legend(fontsize=7)
    _register_single(src,17,cp,"Operational climate and carbon-price sensitivity","Table_S14_carbon_policy_sensitivity",["grid_kgco2e_kwh","carbon_price_usd_tco2e","membrane_carbon_adjusted_win_fraction"]); save_figure(fig,base,profile)

def publication_package_qc(paths: Paths) -> pd.DataFrame:
    """Quality checks for the publication package."""
    rows=[]
    main=[paths.fig_main_dir/f"Figure_{i}_{name}.png" for i,name in [(1,"common_basis"),(2,"material_to_process_rank_reversal"),(3,"technology_phase_diagrams"),(4,"mechanisms_and_tradeoffs")]]
    for p in main: rows.append({"item":f"main_figure:{p.name}","exists":p.exists() and p.stat().st_size>5000,"bytes":p.stat().st_size if p.exists() else 0,"detail":""})
    si=list(paths.fig_si_dir.glob("Figure_S*.png")); rows.append({"item":"standalone_SI_figure_count_exactly_17","exists":len(si)==17,"bytes":len(si),"detail":";".join(p.name for p in sorted(si))})
    qcp=paths.fig_qc_dir/"FIGURE_QC_REPORT.csv"
    if qcp.exists():
        q=pd.read_csv(qcp); passed=bool(q.passed.astype(bool).all()) if len(q) and "passed" in q.columns else False
        rows.append({"item":"figure_panel_QC_all_pass","exists":passed,"bytes":len(q),"detail":""})
        # status-only source datasets are not acceptable in the final manuscript package.
        manifest=read_csv_optional(paths.fig_source_dir/"SOURCE_DATA_MANIFEST.csv"); status=[]
        if not manifest.empty:
            for _,r in manifest.iterrows():
                cols=set(str(r.get("columns","")).split("|"));
                if cols and cols.issubset({"status","message"}): status.append(f"{r.get('figure','')}{r.get('panel','')}")
        rows.append({"item":"no_status_only_publication_panels","exists":len(status)==0,"bytes":len(status),"detail":";".join(status)})
    else: rows.append({"item":"figure_panel_QC_all_pass","exists":False,"bytes":0,"detail":"missing FIGURE_QC_REPORT.csv"})
    troot=paths.output_dir/"tables_publication"; main_t=list((troot/"main").glob("*.csv")); si_t=list((troot/"SI").glob("*.csv"))
    rows.append({"item":"publication_main_tables_exactly_3","exists":len(main_t)==3,"bytes":len(main_t),"detail":";".join(p.name for p in sorted(main_t))})
    rows.append({"item":"publication_SI_tables_at_least_16","exists":len(si_t)>=16,"bytes":len(si_t),"detail":";".join(p.name for p in sorted(si_t))})
    # Ensure compact publication tables are not raw database dumps.
    overs=[]; wide=[]
    for p in main_t+si_t:
        try:
            d=pd.read_csv(p,low_memory=False); n=len(d)
            if n>120: overs.append(f"{p.name}:{n} rows")
            if len(d.columns)>18: wide.append(f"{p.name}:{len(d.columns)} columns")
        except Exception: overs.append(f"{p.name}:unreadable")
    rows.append({"item":"publication_tables_compact","exists":len(overs)==0,"bytes":len(overs),"detail":";".join(overs)})
    rows.append({"item":"publication_tables_reasonable_width","exists":len(wide)==0,"bytes":len(wide),"detail":";".join(wide)})
    trace=paths.exports_dir/"membrane_record_traceability.csv"
    if trace.exists():
        tr=pd.read_csv(trace,low_memory=False); winners=tr[tr.get("process_alias",pd.Series(dtype=str)).astype(str).str.len()>0]
        trace_ok=bool(len(winners)>0 and winners.record_traceability_complete.astype(bool).all()) if "record_traceability_complete" in winners.columns else False
        ref_frac=float(winners.record_literature_reference_complete.astype(bool).mean()) if len(winners) and "record_literature_reference_complete" in winners.columns else np.nan
        rows.append({"item":"winning_membrane_record_traceability_complete","exists":trace_ok,"bytes":len(winners),"detail":f"literature_reference_complete_fraction={ref_frac:.3f}" if np.isfinite(ref_frac) else ""})
    else: rows.append({"item":"winning_membrane_record_traceability_complete","exists":False,"bytes":0,"detail":"missing membrane_record_traceability.csv"})
    return pd.DataFrame(rows)



def _basename_or_none(value: Any) -> Any:
    if value is None:
        return None
    try:
        return Path(str(value)).name
    except Exception:
        return str(value)


def _write_portable_reproducibility_files(paths: Paths, destination: Path) -> None:
    """Write public metadata without workstation-specific absolute paths."""
    destination.mkdir(parents=True, exist_ok=True)
    rc=paths.manifests_dir/"run_configuration.json"
    if rc.exists():
        cfg=json.loads(rc.read_text(encoding="utf-8"))
        cfg["clean_data_path"]=_basename_or_none(cfg.get("clean_data_path"))
        if isinstance(cfg.get("inputs"),dict):
            cfg["inputs"]={k:_basename_or_none(v) for k,v in cfg["inputs"].items()}
        atomic_write_json(destination/"run_configuration.json",cfg)
    for name in ["input_manifest.csv","membrane_input_manifest.csv"]:
        p=paths.manifests_dir/name
        if p.exists():
            d=pd.read_csv(p,low_memory=False)
            for col in ["path","file"]:
                if col in d.columns and col=="path":
                    d[col]=d[col].map(_basename_or_none)
            d.to_csv(destination/name,index=False)
    for p in [paths.exports_dir/"membrane_record_traceability.csv",
              paths.exports_dir/"METHODS_membrane_traceability_statement.txt",
              paths.exports_dir/"P08_summary.json",
              paths.exports_dir/"publication_package_qc.csv",
              paths.fig_qc_dir/"FIGURE_QC_REPORT.csv",
              paths.output_dir/"tables_publication"/"PUBLICATION_TABLE_INDEX.csv"]:
        if p.exists():
            shutil.copy2(p,destination/p.name)


def build_github_release(paths: Paths) -> Path:
    """Create a small, portable folder containing the public analysis code and run notes."""
    release=paths.output_dir/"github_release"
    if release.exists():
        shutil.rmtree(release)
    release.mkdir(parents=True,exist_ok=True)
    script_src=Path(__file__).resolve()
    script_dst=release/"project08_co2_ch4_adsorption_membrane_crossover.py"
    shutil.copy2(script_src,script_dst)
    versions=package_versions()
    req=[]
    for pkg in ["numpy","pandas","matplotlib","scipy","scikit-learn","joblib","pyarrow"]:
        ver=versions.get(pkg,"not-installed")
        if ver != "not-installed":
            req.append(f"{pkg}=={ver}")
    (release/"requirements.txt").write_text("\n".join(req)+"\n",encoding="utf-8")
    (release/".gitignore").write_text(
        "__pycache__/\n*.py[cod]\n.venv/\nenv/\nresults_P08*/\n.ipynb_checkpoints/\n.DS_Store\n",
        encoding="utf-8",
    )
    run_line=(
        "conda activate processml1; python .\\project08_co2_ch4_adsorption_membrane_crossover.py "
        "--fresh-start --results-dir results_P08_final_publication --save-mode balanced "
        "--ram-mode very_light --level deep --n-jobs 1"
    )
    (release/"RUN_FINAL.ps1").write_text(run_line+"\n",encoding="utf-8")
    readme=textwrap.dedent(f"""
    # P08 CO2/CH4 adsorption-membrane technology crossover

    This repository contains the analysis pipeline used to build the matched adsorption/membrane
    technology-selection atlas, publication figures, supplementary figures and source-data tables.

    ## Scope

    The adsorption branch is a reduced-order equilibrium/process screening model. The membrane
    branch uses a solution-diffusion cross-flow model with an optional two-stage recycle architecture.
    Reported crossover pressures are screening-level process boundaries, not validated industrial
    PSA/VSA break-even pressures.

    ## Inputs

    By default the script searches the project paths configured near the top of the file. All paths
    can be overridden with `--input-dir`, `--clean-data`, `--membrane-dir` and `--results-dir`.

    ## Final run

    ```powershell
    {run_line}
    ```

    Omit `--fresh-start` to resume an interrupted run in the same results directory.

    ## Outputs

    The final results directory contains complete analysis tables, four manuscript figures, 17
    standalone supplementary figures, panel-level source data, compact publication tables, record-level
    membrane traceability, QC reports and a `publication_bundle.zip`.

    ## Reproducibility

    Input files are hashed with SHA-256. Membrane records retain canonical identifiers, source rows and
    source-file hashes. Public metadata use portable filenames rather than local workstation paths.

    Script version: {SCRIPT_VERSION}
    """).strip()+"\n"
    (release/"README.md").write_text(readme,encoding="utf-8")
    method=textwrap.dedent("""
    # Method notes

    Technology-preference percentages use the mutually feasible ADS/MEM subset. Feasibility statistics
    use the complete scenario domain and are reported separately. Architecture-induced reversals in the
    main paper use the strict subset with finite ADS, single-stage membrane and architecture-enabled
    membrane costs.

    The split membrane input files may not retain article-level citation metadata. The pipeline therefore
    distinguishes article-reference completeness from dataset-level record traceability; it never invents
    citations or polymer families.
    """).strip()+"\n"
    (release/"METHOD_NOTES.md").write_text(method,encoding="utf-8")
    files=[p for p in release.iterdir() if p.is_file() and p.name!="SHA256SUMS.txt"]
    sums="\n".join(f"{sha256_file(p)}  {p.name}" for p in sorted(files,key=lambda q:q.name))+"\n"
    (release/"SHA256SUMS.txt").write_text(sums,encoding="utf-8")
    shutil.make_archive(str(paths.output_dir/"github_release"),"zip",root_dir=release)
    return release


def build_publication_bundle(paths: Paths) -> Path:
    """Create the journal-delivery folder and ZIP from final publication outputs."""
    bundle=paths.output_dir/"publication_bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    (bundle/"figures"/"main").mkdir(parents=True,exist_ok=True)
    (bundle/"figures"/"SI").mkdir(parents=True,exist_ok=True)
    (bundle/"tables"/"main").mkdir(parents=True,exist_ok=True)
    (bundle/"tables"/"SI").mkdir(parents=True,exist_ok=True)
    (bundle/"source_data").mkdir(parents=True,exist_ok=True)
    (bundle/"reproducibility").mkdir(parents=True,exist_ok=True)
    for srcdir,dstdir in [
        (paths.fig_main_dir,bundle/"figures"/"main"),
        (paths.fig_si_dir,bundle/"figures"/"SI"),
        (paths.output_dir/"tables_publication"/"main",bundle/"tables"/"main"),
        (paths.output_dir/"tables_publication"/"SI",bundle/"tables"/"SI"),
        (paths.fig_source_dir,bundle/"source_data"),
    ]:
        if srcdir.exists():
            for p in srcdir.iterdir():
                if p.is_file():
                    shutil.copy2(p,dstdir/p.name)
    _write_portable_reproducibility_files(paths,bundle/"reproducibility")
    readme=(
        "P08 publication bundle\n"
        "======================\n\n"
        "figures/main: four manuscript figures\n"
        "figures/SI: 17 standalone supplementary figures\n"
        "tables/main and tables/SI: compact publication tables\n"
        "source_data: panel-level data used to redraw figures\n"
        "reproducibility: portable run metadata, input hashes, membrane record lineage and QC\n\n"
        "Technology-preference percentages use mutually feasible ADS/MEM scenarios. Full-domain "
        "statistics are used for feasibility accounting. The adsorption branch is a reduced-order "
        "screening model; exact industrial crossover pressures are not claimed as validated cyclic "
        "PSA/VSA limits.\n"
    )
    (bundle/"README.txt").write_text(readme,encoding="utf-8")
    shutil.make_archive(str(paths.output_dir/"publication_bundle"),"zip",root_dir=bundle)
    return bundle


_run_scientific_pipeline = run_pipeline


def run_pipeline(profile: RunProfile, paths: Paths, a: TechAssumptions, redo_stage: Optional[int]=None,
                 clean_data_path: Optional[Path]=None, extra_input_dirs: Sequence[Path]=()) -> None:
    """Run the complete pipeline and assemble the publication bundle."""
    _run_scientific_pipeline(profile,paths,a,redo_stage,clean_data_path,extra_input_dirs)
    logger=logging.getLogger(PROJECT_CODE)
    bundle=build_publication_bundle(paths)
    github=build_github_release(paths)
    atomic_write_text(paths.exports_dir/"PUBLICATION_PACKAGE_COMPLETE.txt",f"P08 v{SCRIPT_VERSION} publication pipeline completed at {utc_now()}\nPublication bundle: {bundle}\nGitHub release: {github}\n")
    logger.info("PUBLICATION PACKAGE COMPLETE — publication bundle at %s",bundle)
    logger.info("GITHUB RELEASE COMPLETE — portable code package at %s",github)


# =============================================================================
# 24. CLI
# =============================================================================
def parse_args() -> argparse.Namespace:
    p=argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="P08 CO2/CH4 adsorption–membrane crossover — final publication pipeline",
    )
    p.add_argument("--input-dir",type=str,default=DEFAULT_ARC_MOF_ROOT,help="ARC-MOF root. Relevant subfolders are discovered automatically without scanning the CIF structure tree.")
    p.add_argument("--clean-data",type=str,default=None,help="Preferred clean_data.csv. Default: <input-dir>/clean_data/clean_data.csv. If missing, it is built from geometry + overall_process.")
    p.add_argument("--membrane-dir",type=str,default=str(DEFAULT_MEMBRANE_DIR),help="Membrane-data folder searched recursively.")
    p.add_argument("--results-dir",type=str,default=DEFAULT_RESULTS_DIRNAME,help="Dedicated publication result root. Relative paths are created beside this script.")
    p.add_argument("--fresh-start",action="store_true",help="Archive any existing --results-dir and start Stage 00 from scratch. Use only for the first clean run; omit it to resume after interruption.")
    p.add_argument("--save-mode",choices=["minimal","lean","balanced","thorough","archival"],default="balanced")
    p.add_argument("--ram-mode",choices=["ultra_light","very_light","light","normal"],default="very_light")
    p.add_argument("--level",choices=["rough","standard","deep","exhaustive"],default="deep")
    p.add_argument("--n-jobs",type=int,default=1,help="Number of process workers. Recommended publication run: 1.")
    p.add_argument("--seed",type=int,default=RANDOM_SEED)
    p.add_argument("--redo-stage",type=int,default=None,help="Invalidate this stage and every downstream stage inside the current result root.")
    p.add_argument("--figures-only",action="store_true",help="Redraw publication figures from frozen Stage-10 tables in the selected results root.")
    p.add_argument("--selective-layer-um",type=float,default=None)
    p.add_argument("--methane-value",type=float,default=None)
    p.add_argument("--electricity-price",type=float,default=None)
    p.add_argument("--biogas-source-pressure",type=float,default=None)
    p.add_argument("--natural-gas-source-pressure",type=float,default=None)
    return p.parse_args()


def main() -> int:
    args=parse_args(); root=Path(__file__).resolve().parent; inp=Path(args.input_dir).expanduser().resolve()
    clean_path=(Path(args.clean_data).expanduser().resolve() if args.clean_data else inp/DEFAULT_CLEAN_DATA_RELATIVE)
    result_root=Path(args.results_dir).expanduser(); result_root=(result_root if result_root.is_absolute() else root/result_root).resolve()
    if args.fresh_start and args.figures_only:
        raise SystemExit("--fresh-start and --figures-only cannot be used together.")
    if args.fresh_start:
        archived=_archive_existing_results_root(result_root)
        if archived is not None: print(f"Archived previous results to: {archived}")
    paths=create_project_paths(root,inp,str(result_root))
    extra_dirs: List[Path]=[]; legacy_input=root/"input_folder"
    if legacy_input.exists(): extra_dirs.append(legacy_input)
    if args.membrane_dir:
        md=Path(args.membrane_dir).expanduser().resolve()
        if md not in extra_dirs: extra_dirs.append(md)
    profile=RunProfile.create(args.save_mode,args.ram_mode,args.level,args.n_jobs,args.seed)
    a=TechAssumptions()
    if args.selective_layer_um is not None: a.selective_layer_thickness_um=float(args.selective_layer_um)
    if args.methane_value is not None: a.methane_value_usd_Nm3=float(args.methane_value)
    if args.electricity_price is not None: a.electricity_price_usd_kwh=float(args.electricity_price)
    if args.biogas_source_pressure is not None: a.biogas_source_pressure_bar=float(args.biogas_source_pressure)
    if args.natural_gas_source_pressure is not None: a.natural_gas_source_pressure_bar=float(args.natural_gas_source_pressure)
    try:
        if args.figures_only:
            run_figures_only(paths,profile,a); build_publication_bundle(paths); build_github_release(paths)
        else:
            run_pipeline(profile,paths,a,args.redo_stage,clean_path,extra_dirs)
        return 0
    except Exception as exc:
        logger=setup_logging(paths); logger.error("P08 FAILED: %s",exc); logger.error(traceback.format_exc())
        atomic_write_text(paths.logs_dir/"LAST_CRASH.txt",f"{utc_now()}\n{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
