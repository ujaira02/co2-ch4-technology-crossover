# Reproducibility

The pipeline uses checkpointed stages and atomic writes so an interrupted run can be resumed in the same result directory. `--fresh-start` archives an existing result directory before beginning a clean run, while `--redo-stage N` invalidates stage `N` and every downstream stage.

The archived run configuration is stored in
`reproducibility/run_configuration.json`. The random seed is `20260908`; the
analysis level is `deep`; and the saved profile records the candidate limits,
uncertainty samples, ODE resolution and validation portfolio size. Its script
hash resolves to `reproducibility/executed_pipeline_v1.6.0.py`. The root script
is a consolidated public-maintenance version and is tracked separately in
`reproducibility/CODE_PROVENANCE.json`.

Every source input is fingerprinted with SHA-256. Public manifests retain portable filenames rather than workstation paths. Membrane records preserve source-file and source-row mappings. Optional Parquet files are convenience copies; CSV and pickle outputs remain authoritative inside a full local run.

The repository integrity checker validates the publication inventory,
panel-level source-data mappings and both script hashes. It does not claim
scientific equivalence between different upstream dataset versions. Exact
reproduction requires the input hashes recorded in
`reproducibility/input_manifest.csv` and the archived executed script.
