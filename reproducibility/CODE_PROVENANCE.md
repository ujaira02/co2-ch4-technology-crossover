# Code provenance

The reported v1.6.0 results were produced with
`executed_pipeline_v1.6.0.py`. Its SHA-256 hash is
`50a22e83b9b26f8cbf801079f4e17f2071ec396848d0cd7ab268f33329f480d1`,
which is the value recorded in `run_configuration.json`.

The script at the repository root is the v1.6.1 public-maintenance copy. Its
iterative layers were consolidated so that each public function or class is
defined once; historical implementations still needed by the wrapper chain
have explicit private names. This cleanup does not replace the exact executed
artifact and is not presented as the code file used to create the archived
figures and tables.

`CODE_PROVENANCE.json` records both filenames and hashes in a machine-readable
form. `requirements-executed.txt` similarly records the archived environment,
while the root requirement files describe the supported public environment.
