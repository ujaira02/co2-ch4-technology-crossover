$ErrorActionPreference = "Stop"

$RepositoryRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $RepositoryRoot
try {
    python .\project08_co2_ch4_adsorption_membrane_crossover.py `
        --fresh-start `
        --results-dir results_P08 `
        --save-mode balanced `
        --ram-mode very_light `
        --level deep `
        --n-jobs 1
    if ($LASTEXITCODE -ne 0) {
        throw "The analysis exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
