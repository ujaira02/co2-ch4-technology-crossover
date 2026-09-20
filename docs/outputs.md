# Outputs

A full run writes a dedicated result directory containing checkpoints, analysis tables, models, logs, figures, source data, manifests and export packages. The repository retains the publication-facing subset.

## Figures

`figures/main/` contains four manuscript figures. `figures/SI/` contains 17 standalone supporting-information figures. Each is available as PDF for publication, SVG for editing and PNG for quick viewing.

## Source data

`source_data/` contains one CSV per reported panel. `SOURCE_DATA_MANIFEST.csv`
and `.json` record the panel, dimensions, units, transformation, caption,
internal source tables and public provenance files. `SOURCE_TABLE_REFERENCE_MAP`
maps every internal analysis-table name to the panel-level files included here;
an internal table name is not a claim that the full table is redistributed.

## Tables

`tables/main/` contains the common system boundary, headline technology-selection summary and clean re-entrant windows. `tables/SI/` contains the input, fidelity, material, numerical, uncertainty, robustness, traceability and negative-control tables.

## Reproducibility records

`reproducibility/` contains the run configuration, input manifests, membrane traceability, summary statistics, figure QC and publication-package QC. These files are intended to make denominators, provenance and interpretation limits visible without requiring a full rerun.
