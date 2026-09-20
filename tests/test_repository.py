"""Smoke tests for the public repository inventory."""

from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class RepositoryTests(unittest.TestCase):
    def test_repository_verifier(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "verify_repository.py")],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_pipeline_exposes_documented_options(self) -> None:
        source = (ROOT / "project08_co2_ch4_adsorption_membrane_crossover.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("--figures-only", source)
        self.assertIn("--fresh-start", source)


if __name__ == "__main__":
    unittest.main()
