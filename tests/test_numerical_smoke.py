"""Small deterministic checks of the scientific calculations."""

from __future__ import annotations

import unittest

import numpy as np

import project08_co2_ch4_adsorption_membrane_crossover as pipeline


class NumericalSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assumptions = pipeline.TechAssumptions()

    def test_adsorption_recovery_improves_with_selectivity(self) -> None:
        selectivity = np.array([2.0, 10.0, 100.0])
        recovery = pipeline.adsorption_equilibrium_recovery(
            selectivity, yco2=0.20, yco2_product=0.02
        )
        self.assertTrue(np.all((0.0 <= recovery) & (recovery <= 1.0)))
        self.assertTrue(np.all(np.diff(recovery) > 0.0))

    def test_membrane_crossflow_closes_mass_balance(self) -> None:
        polymer = {
            "co2_permeance_gpu": 1000.0,
            "co2_ch4_selectivity": 50.0,
        }
        result = pipeline.simulate_crossflow_to_spec(
            polymer,
            yfeed=0.15,
            Pfeed_bar=20.0,
            product_co2_max=0.02,
            a=self.assumptions,
            n_steps=100,
        )
        self.assertTrue(result["feasible_module"])
        self.assertAlmostEqual(result["retentate_co2_fraction"], 0.02, places=6)
        self.assertLess(result["mass_balance_error"], 1.0e-10)
        self.assertGreater(result["area_m2_per_mol_s_feed"], 0.0)
        self.assertGreater(result["ch4_recovery"], 0.80)

    def test_compression_work_is_positive_only_for_compression(self) -> None:
        work = pipeline.compression_work_from_assumptions_kwh_per_mol(
            1.2, 10.0, self.assumptions
        )
        self.assertGreater(work, 0.0)
        self.assertEqual(
            pipeline.compression_work_from_assumptions_kwh_per_mol(
                10.0, 1.2, self.assumptions
            ),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
