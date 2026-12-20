# Changelog

## Unreleased — SPT revision (December 2026)

- Added assumption fields and a `--set FIELD=VALUE` option to the public pipeline for the
  revision sensitivity runs: an absolute adsorption methane-recovery debit, the two-stage
  portfolio size and pool, and a vacuum-pump charge for a sub-atmospheric permeate. The
  defaults reproduce the v1.6.0 calculations; the executed v1.6.0 script is unchanged.
- Added `revision/` with the sensitivity driver, audits, real-gas diagnostics, figure redraws
  and the LaTeX generator used for the response to reviewers.

## 1.6.1 — 2026-09-20

- Consolidated the public pipeline so each top-level function and class has one
  definition, while retaining the exact v1.6.0 executed script for provenance.
- Added explicit source-table mappings, upstream data citations and separate
  licensing guidance for code, research outputs and source datasets.
- Separated optional Parquet support from the core environment and added
  numerical smoke tests to continuous integration.

The archived numerical results, figures and tables were not regenerated for
this repository-maintenance release.

## 1.6.0 — 2026-09-20

Initial public research-software and publication-artifact release.
