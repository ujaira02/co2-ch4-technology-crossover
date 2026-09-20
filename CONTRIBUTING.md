# Contributing

Corrections and reproducibility improvements are welcome. Please open an issue before proposing a change that alters the scientific model, default assumptions or reported outputs.

For code changes:

1. Create a focused branch.
2. Explain the scientific or software reason for the change.
3. Keep input provenance and denominator definitions explicit.
4. Run `python scripts/verify_repository.py`,
   `python -m unittest tests.test_repository -v` and, with the scientific
   environment installed, `python -m unittest tests.test_numerical_smoke -v`.
5. State whether the change affects numerical results, figures or tables.

Do not commit licensed upstream datasets, workstation-specific paths, credentials or generated result directories. A contribution that changes a reported value should include enough information to reproduce and review that change.
