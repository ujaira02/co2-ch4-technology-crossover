# Input data

The upstream datasets are not bundled with this repository because of their size and source-specific distribution terms. The pipeline records a SHA-256 fingerprint for every input used in a run.

## Minimum practical inputs

The usual entry point is an ARC-MOF `clean_data.csv` containing a structure identifier, CO₂ working capacity, CO₂/CH₄ selectivity and density or packed density. Membrane transport data can be supplied as one master table or as the following split files:

- `CO2_permeability_data.csv`
- `CH4_permeability_data.csv`
- `co2_ch4_selectivity_data.csv`

The command-line options `--input-dir`, `--clean-data` and `--membrane-dir` take precedence over the default locations.

## Inputs used for the archived analysis

The complete filenames, sizes, row counts and hashes are listed in `reproducibility/input_manifest.csv`. The run used ARC-MOF geometry, adsorption/process, RAC, topology, cluster and dimensionality tables together with the three split membrane files. To reproduce the archived numerical results exactly, use files with the recorded hashes.

Recognized ARC-MOF filenames include:

- `clean_data.csv`
- `geometric_properties.csv`
- `overall_process.csv`
- `methane_purification-CO2.csv` or `methane_purification_CO2.csv`
- `methane_purification-CH4.csv` or `methane_purification_CH4.csv`
- `landfill-CO2.csv` and `landfill-CH4.csv`
- `RACs.csv`
- `all_topology_lists.csv`
- `geo-clusters.csv`, `mc-clusters.csv`, `func-clusters.csv`, `flig-clusters.csv`
- `ARC-MOF_Dim.csv`

The input discovery is case-insensitive and accepts the underscore variants defined near the top of the pipeline.

## Upstream dataset records

The adsorption inputs are associated with the ARC-MOF dataset:

- *ARC–MOF: A Diverse Database of Metal-Organic Frameworks with DFT-Derived
  Partial Atomic Charges and Descriptors for Machine Learning*,
  [doi:10.1021/acs.chemmater.2c02485](https://doi.org/10.1021/acs.chemmater.2c02485).
- ARC-MOF data record, [doi:10.5281/zenodo.6908728](https://doi.org/10.5281/zenodo.6908728).

The names and schema of the three frozen membrane inputs are consistent with
the polymer dataset described in Tiwari et al., *Creation of Polymer Datasets
with Targeted Backbones for Screening of High-Performance Membranes for Gas
Separation*, [doi:10.1021/acs.jcim.3c01232](https://doi.org/10.1021/acs.jcim.3c01232)
([preprint](https://doi.org/10.26434/chemrxiv-2023-qs4jw)). The split CSV files
used here do not contain an embedded dataset citation or release identifier, so
this repository does not assert exact record-level equivalence to that
publication. Exact reproduction is tied to the filenames and SHA-256 hashes in
the archived input manifest.

The upstream files are not covered by this repository's MIT License. Check the
terms shown on each source record before downloading, redistributing or reusing
them.

## Provenance

Do not infer missing article citations or polymer families. The pipeline retains canonical material identifiers, source filenames, source rows and file hashes. The limitations of the split membrane files are documented in `reproducibility/METHODS_membrane_traceability_statement.txt`.
