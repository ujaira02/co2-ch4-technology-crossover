#!/usr/bin/env python3
"""Check the publication repository without scientific dependencies."""

from __future__ import annotations

import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "project08_co2_ch4_adsorption_membrane_crossover.py"
EXECUTED_PIPELINE = ROOT / "reproducibility" / "executed_pipeline_v1.6.0.py"
FIGURE_FORMATS = ("pdf", "png", "svg")
MAIN_FIGURES = (
    "Figure_1_common_basis",
    "Figure_2_material_to_process_rank_reversal",
    "Figure_3_technology_phase_diagrams",
    "Figure_4_mechanisms_and_tradeoffs",
)
SI_FIGURES = (
    "Figure_S01_input_completeness",
    "Figure_S02_adsorption_shortlist_landscape",
    "Figure_S03_membrane_winner_concentration",
    "Figure_S04_composition_dependence",
    "Figure_S05_membrane_numerical_qc",
    "Figure_S06_membrane_feasibility_map",
    "Figure_S07_architecture_recovery_area_tradeoff",
    "Figure_S08_architecture_flips_vs_composition",
    "Figure_S09_boundary_drivers",
    "Figure_S10_observed_cost_ratio_structure",
    "Figure_S11_probabilistic_decision_confidence",
    "Figure_S12_uncertainty_interval_width",
    "Figure_S13_uncertainty_drivers",
    "Figure_S14_boundary_uncertainty_samples",
    "Figure_S15_scale_robustness",
    "Figure_S16_material_portfolio_convergence",
    "Figure_S17_carbon_policy_sensitivity",
)
MAIN_TABLES = (
    "Table_1_common_system_boundary.csv",
    "Table_2_headline_technology_selection.csv",
    "Table_3_clean_reentrant_windows.csv",
)
SI_TABLE_PREFIXES = tuple(f"Table_S{index:02d}_" for index in range(1, 21))


def csv_shape(path: Path) -> tuple[int, list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return 0, []
        return sum(1 for _ in reader), header


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_source_manifest(errors: list[str]) -> int:
    manifest_path = ROOT / "source_data" / "SOURCE_DATA_MANIFEST.csv"
    mapping_path = ROOT / "source_data" / "SOURCE_TABLE_REFERENCE_MAP.csv"
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            records = list(csv.DictReader(handle))
        with mapping_path.open("r", encoding="utf-8-sig", newline="") as handle:
            mappings = list(csv.DictReader(handle))
    except OSError as exc:
        errors.append(f"Could not read source-data provenance files: {exc}")
        return 0

    required_fields = {
        "internal_source_tables",
        "public_provenance_files",
        "provenance_status",
    }
    missing_fields = required_fields.difference(records[0] if records else {})
    if missing_fields:
        errors.append("Source-data manifest is missing: " + ", ".join(sorted(missing_fields)))

    mapped_tables = {row["internal_source_table"] for row in mappings}

    for mapping in mappings:
        for filename in filter(None, mapping["public_provenance_files"].split(";")):
            if not (ROOT / "source_data" / filename).is_file():
                errors.append(
                    f"Reference map points to a missing public file: {filename}"
                )

    for record in records:
        path = ROOT / "source_data" / record["source_data_file"]
        if not path.is_file():
            errors.append(f"Missing source-data file: {path.relative_to(ROOT)}")
            continue
        rows, columns = csv_shape(path)
        expected_rows = int(record["rows"])
        expected_columns = record["columns"].split("|")
        if rows != expected_rows:
            errors.append(
                f"{path.name}: manifest has {expected_rows} rows; file has {rows}"
            )
        if columns != expected_columns:
            errors.append(f"{path.name}: columns do not match the manifest")
        if record.get("provenance_status") != "public_panel_data_included":
            errors.append(f"{path.name}: unexpected provenance status")
        for filename in filter(None, record.get("public_provenance_files", "").split(";")):
            if not (ROOT / "source_data" / filename).is_file():
                errors.append(f"{path.name}: missing public provenance file {filename}")
        for table in filter(None, record.get("internal_source_tables", "").split(";")):
            if table not in mapped_tables:
                errors.append(f"{path.name}: internal table is not mapped: {table}")

    try:
        json_records = json.loads(
            (ROOT / "source_data" / "SOURCE_DATA_MANIFEST.json").read_text(
                encoding="utf-8"
            )
        )
        csv_keys = {
            (row["figure"], row["panel"], row["source_data_file"]) for row in records
        }
        json_keys = {
            (str(row["figure"]), str(row["panel"]), str(row["source_data_file"]))
            for row in json_records
        }
        if csv_keys != json_keys:
            errors.append("CSV and JSON source-data manifests describe different panels")
        json_mappings = json.loads(
            (ROOT / "source_data" / "SOURCE_TABLE_REFERENCE_MAP.json").read_text(
                encoding="utf-8"
            )
        )
        if mapped_tables != {
            str(row["internal_source_table"]) for row in json_mappings
        }:
            errors.append("CSV and JSON source-table maps describe different tables")
    except (OSError, json.JSONDecodeError, TypeError, KeyError) as exc:
        errors.append(f"Could not compare source-data manifests: {exc}")
    return len(records)


def check_code_provenance(errors: list[str]) -> None:
    try:
        configuration = json.loads(
            (ROOT / "reproducibility" / "run_configuration.json").read_text(
                encoding="utf-8"
            )
        )
        provenance = json.loads(
            (ROOT / "reproducibility" / "CODE_PROVENANCE.json").read_text(
                encoding="utf-8"
            )
        )
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Could not read code-provenance records: {exc}")
        return

    executed_hash = sha256(EXECUTED_PIPELINE)
    public_hash = sha256(PIPELINE)
    if configuration.get("script_sha256") != executed_hash:
        errors.append("Archived executed script does not match run_configuration.json")
    if provenance.get("executed_pipeline_sha256") != executed_hash:
        errors.append("CODE_PROVENANCE.json has the wrong executed-script hash")
    if provenance.get("public_pipeline_sha256") != public_hash:
        errors.append("CODE_PROVENANCE.json has the wrong public-script hash")


def check_unique_definitions(tree: ast.Module, errors: list[str]) -> None:
    names = Counter(
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )
    duplicates = sorted(name for name, count in names.items() if count > 1)
    if duplicates:
        errors.append("Duplicate top-level definitions: " + ", ".join(duplicates))
    constants = {
        node.targets[0].id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    if constants.get("SCRIPT_VERSION") != "1.6.0":
        errors.append("The scientific pipeline version must remain 1.6.0")
    if constants.get("REPOSITORY_RELEASE_VERSION") != "1.6.1":
        errors.append("The repository release version must be 1.6.1")


def check_qc(errors: list[str]) -> int:
    path = ROOT / "reproducibility" / "publication_package_qc.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    failed = [row["item"] for row in records if row.get("exists", "").lower() != "true"]
    if failed:
        errors.append("Recorded publication QC failures: " + ", ".join(failed))
    return len(records)


def verify() -> tuple[list[str], dict[str, int]]:
    errors: list[str] = []
    required = (
        "README.md",
        "CHANGELOG.md",
        "GITHUB_REPOSITORY_METADATA.md",
        "CITATION.cff",
        "LICENSE",
        "LICENSES.md",
        "CITATION_NOTES.md",
        "requirements.txt",
        "requirements-optional.txt",
        "environment.yml",
        "run_analysis.ps1",
        "reproducibility/run_configuration.json",
        "reproducibility/P08_summary.json",
        "reproducibility/requirements-executed.txt",
        "reproducibility/CODE_PROVENANCE.json",
        "reproducibility/CODE_PROVENANCE.md",
        "reproducibility/executed_pipeline_v1.6.0.py",
        "source_data/SOURCE_TABLE_REFERENCE_MAP.csv",
        "source_data/SOURCE_TABLE_REFERENCE_MAP.json",
    )
    for relative in required:
        path = ROOT / relative
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty required file: {relative}")

    try:
        tree = ast.parse(PIPELINE.read_text(encoding="utf-8"), filename=str(PIPELINE))
        check_unique_definitions(tree, errors)
        ast.parse(
            EXECUTED_PIPELINE.read_text(encoding="utf-8"),
            filename=str(EXECUTED_PIPELINE),
        )
    except (OSError, SyntaxError) as exc:
        errors.append(f"Pipeline parse failed: {exc}")

    for stem in MAIN_FIGURES:
        for extension in FIGURE_FORMATS:
            path = ROOT / "figures" / "main" / f"{stem}.{extension}"
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"Missing main figure: {path.relative_to(ROOT)}")

    for stem in SI_FIGURES:
        for extension in FIGURE_FORMATS:
            path = ROOT / "figures" / "SI" / f"{stem}.{extension}"
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"Missing SI figure: {path.relative_to(ROOT)}")

    for filename in MAIN_TABLES:
        path = ROOT / "tables" / "main" / filename
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing main table: {path.relative_to(ROOT)}")

    si_table_files = sorted((ROOT / "tables" / "SI").glob("Table_S*.csv"))
    for prefix in SI_TABLE_PREFIXES:
        matches = [path for path in si_table_files if path.name.startswith(prefix)]
        if len(matches) != 1:
            errors.append(f"Expected one SI table beginning with {prefix}; found {len(matches)}")

    source_panels = check_source_manifest(errors)
    qc_items = check_qc(errors)
    check_code_provenance(errors)

    core_requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    optional_requirements = (ROOT / "requirements-optional.txt").read_text(
        encoding="utf-8"
    )
    if "pyarrow" in core_requirements.lower():
        errors.append("PyArrow must remain an optional dependency")
    if "pyarrow==25.0.1" not in optional_requirements:
        errors.append("Optional requirements do not pin the supported PyArrow release")

    try:
        summary = json.loads(
            (ROOT / "reproducibility" / "P08_summary.json").read_text(encoding="utf-8")
        )
        if summary.get("script_version") != "1.6.0":
            errors.append("P08_summary.json does not record script version 1.6.0")
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Could not read P08_summary.json: {exc}")

    metrics = {
        "main_figures": len(MAIN_FIGURES),
        "si_figures": len(SI_FIGURES),
        "main_tables": len(MAIN_TABLES),
        "si_tables": len(si_table_files),
        "source_panels": source_panels,
        "qc_items": qc_items,
    }
    return errors, metrics


def main() -> int:
    errors, metrics = verify()
    if errors:
        print("Repository validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(
        "Repository validation passed: "
        f"{metrics['main_figures']} main figures, "
        f"{metrics['si_figures']} SI figures, "
        f"{metrics['main_tables']} main tables, "
        f"{metrics['si_tables']} SI tables, "
        f"{metrics['source_panels']} source-data panels and "
        f"{metrics['qc_items']} publication QC checks."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
