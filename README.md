# CO₂/CH₄ adsorption–membrane technology crossover

This repository accompanies a process-aware comparison of adsorption and polymer-membrane routes for CO₂/CH₄ separation. The analysis places both technologies on the same feed, product-purity, methane-recovery and economic basis, then maps how the preferred route changes with composition, pressure, throughput and membrane architecture.

![Technology phase diagrams](figures/main/Figure_3_technology_phase_diagrams.png)

## What is included

- A consolidated, checkpointed Python analysis pipeline for reuse.
- Four main-text figures and 17 supporting-information figures in PDF, PNG and SVG formats.
- Panel-level CSV source data for every reported figure.
- Three main-text tables and 20 supporting-information tables.
- The exact script used for the archived v1.6.0 run, input fingerprints, run
  settings, membrane-record lineage and quality-control reports.

The large upstream adsorption and membrane datasets are not redistributed. Their filenames, dimensions and SHA-256 fingerprints are recorded in [`reproducibility/input_manifest.csv`](reproducibility/input_manifest.csv).

## Scientific scope

The adsorption branch is a reduced-order equilibrium/process screening model based on working capacity, selectivity and density. It is not a dynamic PSA/VSA cycle model. The membrane branch uses a solution-diffusion cross-flow calculation with an optional two-stage recycle architecture. The reported crossover pressures are therefore screening-level process boundaries, not validated industrial break-even pressures.

## Installation

Python 3.12 is recommended. The supported core package versions are pinned in
`requirements.txt`. Parquet export is optional and can be enabled with
`requirements-optional.txt`.

After cloning or downloading the repository, open a terminal in its root directory and create an environment:

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For optional Parquet copies:

```bash
python -m pip install -r requirements-optional.txt
```

Conda users can instead create the supplied environment:

```bash
conda env create -f environment.yml
conda activate co2-ch4-crossover
```

## Input data

Place the source data under `input_folder/`, or pass explicit locations with `--input-dir`, `--clean-data` and `--membrane-dir`. A practical layout is:

```text
input_folder/
├── arc_mof/
│   └── clean_data/
│       └── clean_data.csv
└── membrane/
    ├── CO2_permeability_data.csv
    ├── CH4_permeability_data.csv
    └── co2_ch4_selectivity_data.csv
```

The pipeline can also discover the supporting ARC-MOF descriptor and process tables used in the archived run. See [`docs/input-data.md`](docs/input-data.md) for the recognized filenames and provenance requirements.

## Run the analysis

From an activated environment:

```powershell
python .\project08_co2_ch4_adsorption_membrane_crossover.py --fresh-start --results-dir results_P08 --save-mode balanced --ram-mode very_light --level deep --n-jobs 1
```

The same command is available in `run_analysis.ps1`. Omit `--fresh-start` to resume an interrupted run. Use `--help` to see the analysis levels, memory modes and sensitivity overrides.

After a successful full run, figures can be regenerated from the frozen result tables without repeating the scientific stages:

```powershell
python .\project08_co2_ch4_adsorption_membrane_crossover.py --figures-only --results-dir results_P08 --save-mode balanced --ram-mode very_light --level deep --n-jobs 1
```

## Repository map

| Path | Contents |
| --- | --- |
| `project08_co2_ch4_adsorption_membrane_crossover.py` | Complete analysis and figure pipeline |
| `figures/main/` | Main-text figures in PDF, PNG and SVG |
| `figures/SI/` | Standalone supporting-information figures |
| `source_data/` | Panel-level figure data and manifests |
| `tables/main/` | Main-text tables |
| `tables/SI/` | Supporting-information tables |
| `reproducibility/` | Exact executed script, run configuration, input hashes, traceability and QC |
| `docs/` | Input, method, output and reproducibility notes |
| `scripts/verify_repository.py` | Standard-library integrity check |
| `CHANGELOG.md` | Concise release history |
| `GITHUB_REPOSITORY_METADATA.md` | Suggested repository name, description and topics |

## Validate the repository

The repository-structure checks do not require the scientific dependencies:

```bash
python scripts/verify_repository.py
python -m unittest tests.test_repository -v
```

After installing `requirements.txt`, run the numerical smoke tests with:

```bash
python -m unittest tests.test_numerical_smoke -v
```

The checks confirm the figure and table inventory, source-data mappings, code
provenance, absence of duplicate public definitions and the recorded
publication QC results. The scientific test also exercises the adsorption,
membrane and compression calculations with small deterministic inputs.

## Reproducibility and traceability

The archived analysis used random seed `20260908`. Full settings are stored in
[`reproducibility/run_configuration.json`](reproducibility/run_configuration.json),
while headline result counts and interpretation limits are summarized in
[`reproducibility/P08_summary.json`](reproducibility/P08_summary.json). The exact
executed v1.6.0 script is retained as
[`reproducibility/executed_pipeline_v1.6.0.py`](reproducibility/executed_pipeline_v1.6.0.py).
The root script is the maintained, consolidated version for public reuse; the
relationship and hashes are recorded in
[`reproducibility/CODE_PROVENANCE.md`](reproducibility/CODE_PROVENANCE.md).

Membrane records retain source filenames, source-row mappings and source-file
hashes. Article-level references are reported only when present in the source
dataset; none are inferred. See [`docs/input-data.md`](docs/input-data.md) for
the upstream dataset citations and access notes.

## Citation

Please cite the accompanying paper and the archived software release. GitHub
can read the software metadata from [`CITATION.cff`](CITATION.cff). The file
describes the software release only; [`CITATION_NOTES.md`](CITATION_NOTES.md)
records what should be added when the paper DOI is available.

## License

The analysis code and repository documentation are released under the MIT
License. Figures, tables, panel-level data and upstream datasets have separate
reuse considerations described in [`LICENSES.md`](LICENSES.md).
