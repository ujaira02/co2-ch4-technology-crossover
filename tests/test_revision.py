"""Checks of the revision controls, the case registry and the real-gas diagnostics."""

from __future__ import annotations

import dataclasses
import importlib.util
import logging
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import project08_co2_ch4_adsorption_membrane_crossover as pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "revision" / "scripts"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "revision" / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ads() -> pd.DataFrame:
    return pd.DataFrame({"mof_id": ["A", "B"], "working_capacity_mmol_g": [4.0, 5.5],
                         "co2_ch4_selectivity": [276.0, 205.0], "packed_density_kg_m3": [700.0, 650.0]})


def _scenario(P=40.0, y=0.15, spec=0.02, rec=0.95, src=20.0):
    return {"scenario_id": "T1", "feed_pressure_bar": P, "feed_co2_fraction": y, "feed_flow_kmol_h": 1000.0,
            "product_co2_max": spec, "methane_recovery_target": rec, "source_pressure_bar": src}


class RevisionControls(unittest.TestCase):
    def setUp(self) -> None:
        self.a = pipeline.TechAssumptions()

    def test_defaults_reproduce_v160(self) -> None:
        self.assertEqual(self.a.ads_recovery_penalty_abs, 0.0)
        self.assertEqual(self.a.membrane_two_stage_cap, 0)
        self.assertEqual(self.a.membrane_two_stage_pool, "single_stage_feasible")
        self.assertGreaterEqual(self.a.membrane_permeate_pressure_bar, self.a.membrane_vacuum_discharge_bar)

    def test_recovery_debit_lowers_product_and_raises_loss(self) -> None:
        base = pipeline.adsorption_performance(_ads(), _scenario(), self.a)
        b = dataclasses.replace(self.a, ads_recovery_penalty_abs=0.02)
        pen = pipeline.adsorption_performance(_ads(), _scenario(), b)
        np.testing.assert_allclose(pen.ch4_recovery, np.clip(base.ch4_recovery - 0.02, 0, 1))
        self.assertTrue((pen.methane_loss_Nm3_h > base.methane_loss_Nm3_h).all())
        self.assertTrue((pen.annual_methane_loss_cost_usd_y > base.annual_methane_loss_cost_usd_y).all())

    def test_vacuum_is_charged_only_below_discharge(self) -> None:
        poly = {"polymer_id": "P", "co2_permeance_gpu": 335.0, "co2_ch4_selectivity": 72.8}
        mem = pd.DataFrame([poly])
        sc = _scenario()
        rows = []
        for pp in (1.05, 0.5):
            a = dataclasses.replace(self.a, membrane_permeate_pressure_bar=pp)
            r = pipeline.simulate_crossflow_to_spec(poly, sc["feed_co2_fraction"], sc["feed_pressure_bar"], sc["product_co2_max"], a, n_steps=100)
            r.update({"polymer_id": "P", "architecture": "single_stage", "feed_pressure_bar": sc["feed_pressure_bar"],
                      "feed_co2_fraction": sc["feed_co2_fraction"], "product_co2_max": sc["product_co2_max"],
                      "additional_compression_kwh_per_s_per_mol_s_fresh": 0.0})
            out = pipeline.membrane_performance(mem, pd.DataFrame([r]), sc, a)
            rows.append(out.iloc[0])
        self.assertEqual(float(rows[0].vacuum_pump_kwh_h), 0.0)
        self.assertGreater(float(rows[1].vacuum_pump_kwh_h), 0.0)

    def test_set_override_types(self) -> None:
        a = pipeline.apply_assumption_overrides(pipeline.TechAssumptions(), [
            "plasticization_onset_co2_bar=5", "membrane_two_stage_cap=24", "membrane_two_stage_pool=all"])
        self.assertEqual(a.plasticization_onset_co2_bar, 5.0)
        self.assertEqual(a.membrane_two_stage_cap, 24)
        self.assertEqual(a.membrane_two_stage_pool, "all")
        with self.assertRaises(SystemExit):
            pipeline.apply_assumption_overrides(pipeline.TechAssumptions(), ["not_a_field=1"])

    def test_pool_all_passes_single_stage_failures_to_recycle(self) -> None:
        mem = pd.DataFrame([{"polymer_id": "good", "co2_permeance_gpu": 335.0, "co2_ch4_selectivity": 72.8},
                            {"polymer_id": "weak", "co2_permeance_gpu": 2000.0, "co2_ch4_selectivity": 4.0}])
        sc = pd.DataFrame([_scenario(P=20.0, y=0.40, spec=0.02)])
        prof = pipeline.RunProfile.create("balanced", "very_light", "deep", 1, 1)
        log = logging.getLogger("t")
        a1 = dataclasses.replace(self.a, membrane_two_stage_cap=10)
        a2 = dataclasses.replace(a1, membrane_two_stage_pool="all")
        c1 = pipeline.membrane_base_cache(mem, sc, prof, a1, log)
        c2 = pipeline.membrane_base_cache(mem, sc, prof, a2, log)
        n1 = int((c1.architecture == "two_stage_recycle").sum())
        n2 = int((c2.architecture == "two_stage_recycle").sum())
        feasible_single = int(c1[(c1.architecture == "single_stage")].feasible_module.astype(bool).sum())
        self.assertEqual(n1, feasible_single)
        self.assertEqual(n2, 2)


class RevisionScripts(unittest.TestCase):
    def test_case_registry_uses_real_fields(self) -> None:
        sens = _load("sensitivity")
        fields = {f.name for f in dataclasses.fields(pipeline.TechAssumptions)}
        for name, ov in sens.CASES.items():
            self.assertTrue(set(ov) <= fields, name)
        self.assertIn("base", sens.CASES)
        self.assertFalse(sens.needs_physics({"electricity_price_usd_kwh": 0.1, "membrane_capital_recovery_factor": 0.1}))
        self.assertTrue(sens.needs_physics({"plasticization_onset_co2_bar": 5.0}))
        self.assertTrue(sens.needs_physics({"membrane_permeate_pressure_bar": 0.5}))

    def test_eos_limits_and_two_phase(self) -> None:
        eos = _load("eos_check")
        lp, Z, _ = eos.ln_phi(298.15, 1e5, np.array([0.3, 0.7]), 0.09)
        self.assertAlmostEqual(Z, 1.0, delta=0.01)
        self.assertTrue(np.all(np.abs(lp) < 0.01))
        self.assertGreater(eos.stability(298.15, 40e5, np.array([0.3, 0.7]), 0.09), -1e-8)
        self.assertLess(eos.stability(298.15, 70e5, np.array([0.97, 0.03]), 0.09), -1e-4)

    def test_tex_macro_names_are_letters_only(self) -> None:
        wt = _load("write_tex")
        for name in set(re.findall(r"\\(Rev[A-Za-z0-9]+)", wt.SECTION)) | set(wt.MAIN_TEXT_MACROS):
            self.assertRegex(name, r"^Rev[A-Za-z]+$")


if __name__ == "__main__":
    unittest.main()
