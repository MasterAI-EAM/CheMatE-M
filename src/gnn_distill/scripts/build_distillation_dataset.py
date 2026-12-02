#!/usr/bin/env python3
"""Build a structure-text distillation dataset for GNN/MLIP -> ModernBERT KD.

This script covers Step A-E of the plan:

A. Collect structures from local CIF files or a manifest.
B. Parse structures with pymatgen.
C. Clean, validate, canonicalize, and hash each structure.
D. Generate teacher-native atom information, suitable for ASE/graph MLIP inputs.
E. Generate student-native text inputs: compact structure text, sanitized CIF, and
   a Robocrystallographer description.

It intentionally does not run the teacher model. The output is the dataset that
can later be teacher-labeled and cached.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
import sys
import traceback
import warnings
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable


# Robocrys imports matplotlib through dependencies. In the managed sandbox the
# user's ~/.config/matplotlib may be read-only, so use a writable cache.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")


DATASET_SCHEMA_VERSION = "distill-structure-text-v1"

_WORKER_ARGS: argparse.Namespace | None = None
_WORKER_DEPS: "Deps | None" = None
_WORKER_CONDENSER: Any = None
_WORKER_DESCRIBER: Any = None
_WORKER_OUTPUT_DIR: Path | None = None


@dataclass(frozen=True)
class InputRecord:
    record_id: str
    structure_path: Path
    source_dataset: str
    source_version: str
    source_url: str
    source_license: str
    extra: dict[str, Any]


@dataclass
class Deps:
    Structure: Any
    Lattice: Any
    CifWriter: Any
    AseAtomsAdaptor: Any
    SpacegroupAnalyzer: Any
    BVAnalyzer: Any
    StructureCondenser: Any
    StructureDescriber: Any


def load_deps() -> Deps:
    """Import heavy dependencies with a clear error message if missing."""

    try:
        from pymatgen.analysis.bond_valence import BVAnalyzer
        from pymatgen.core import Lattice, Structure
        from pymatgen.io.ase import AseAtomsAdaptor
        from pymatgen.io.cif import CifWriter
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        from robocrys import StructureCondenser, StructureDescriber
    except Exception as exc:  # pragma: no cover - exercised by environment
        raise SystemExit(
            "Missing required materials packages. Install them in py313 with:\n"
            "  /home/AGNDM/miniconda3/bin/conda run -n py313 "
            "python -m pip install pymatgen ase spglib monty robocrys\n"
            f"Original import error: {exc}"
        ) from exc

    return Deps(
        Structure=Structure,
        Lattice=Lattice,
        CifWriter=CifWriter,
        AseAtomsAdaptor=AseAtomsAdaptor,
        SpacegroupAnalyzer=SpacegroupAnalyzer,
        BVAnalyzer=BVAnalyzer,
        StructureCondenser=StructureCondenser,
        StructureDescriber=StructureDescriber,
    )


def package_versions() -> dict[str, str | None]:
    packages = [
        "pymatgen",
        "pymatgen-core",
        "ase",
        "spglib",
        "monty",
        "robocrys",
        "matminer",
        "pandas",
        "pyarrow",
    ]
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def stable_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            count += 1
    tmp_path.replace(path)
    return count


def safe_record_id(value: str) -> str:
    value = value.strip()
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"[^A-Za-z0-9_.:=+\-]+", "_", value)
    return value.strip("_") or "record"


def fmt_float(value: float, places: int = 6) -> str:
    return f"{float(value):.{places}f}"


def float_or_none(value: Any) -> float | None:
    if value in (None, "", "None", "nan", "NaN"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def finite_matrix(values: Iterable[Iterable[float]]) -> bool:
    return all(math.isfinite(float(x)) for row in values for x in row)


def finite_vector(values: Iterable[float]) -> bool:
    return all(math.isfinite(float(x)) for x in values)


def vector_to_list(values: Any, places: int | None = None) -> list[float]:
    out = []
    for value in list(values):
        x = float(value)
        if places is not None:
            x = round(x, places)
        out.append(x)
    return out


def matrix_to_list(values: Any, places: int | None = None) -> list[list[float]]:
    return [vector_to_list(row, places=places) for row in list(values)]


def read_manifest(path: Path, args: argparse.Namespace) -> list[InputRecord]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise SystemExit(f"Unsupported manifest format for {path}; use .jsonl or .csv")

    records: list[InputRecord] = []
    for idx, row in enumerate(rows):
        structure_value = (
            row.get("structure_path")
            or row.get("cif_path")
            or row.get("path")
            or row.get("filename")
        )
        if not structure_value:
            raise SystemExit(
                f"Manifest row {idx} has no structure_path/cif_path/path/filename field."
            )
        structure_path = Path(structure_value)
        if not structure_path.is_absolute():
            structure_path = (path.parent / structure_path).resolve()

        record_id = safe_record_id(row.get("record_id") or row.get("material_id") or structure_path.stem)
        records.append(
            InputRecord(
                record_id=record_id,
                structure_path=structure_path,
                source_dataset=row.get("source_dataset") or args.source_dataset,
                source_version=row.get("source_version") or args.source_version,
                source_url=row.get("source_url") or args.source_url,
                source_license=row.get("source_license") or args.source_license,
                extra={
                    key: value
                    for key, value in row.items()
                    if key
                    not in {
                        "record_id",
                        "material_id",
                        "structure_path",
                        "cif_path",
                        "path",
                        "filename",
                        "source_dataset",
                        "source_version",
                        "source_url",
                        "source_license",
                    }
                },
            )
        )
    return records


def discover_input_records(args: argparse.Namespace) -> list[InputRecord]:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise SystemExit(f"Input path does not exist: {input_path}")

    if input_path.is_file() and input_path.suffix.lower() in {".jsonl", ".csv"}:
        records = read_manifest(input_path, args)
    elif input_path.is_file():
        records = [
            InputRecord(
                record_id=safe_record_id(input_path.stem),
                structure_path=input_path,
                source_dataset=args.source_dataset,
                source_version=args.source_version,
                source_url=args.source_url,
                source_license=args.source_license,
                extra={},
            )
        ]
    else:
        pattern = "**/*" if args.recursive else "*"
        suffixes = {".cif", ".mcif", ".json", ".yaml", ".yml"}
        files = sorted(p for p in input_path.glob(pattern) if p.is_file() and p.suffix.lower() in suffixes)
        records = [
            InputRecord(
                record_id=safe_record_id(p.relative_to(input_path).with_suffix("").as_posix()),
                structure_path=p.resolve(),
                source_dataset=args.source_dataset,
                source_version=args.source_version,
                source_url=args.source_url,
                source_license=args.source_license,
                extra={},
            )
            for p in files
        ]

    if args.limit is not None:
        records = records[: args.limit]
    return records


def load_structure(path: Path, deps: Deps) -> Any:
    suffix = path.suffix.lower()
    if suffix in {".json", ".yaml", ".yml"}:
        # pymatgen Structure.from_file supports its own JSON/YAML serialized
        # structure dictionaries through monty.
        return deps.Structure.from_file(str(path))
    return deps.Structure.from_file(str(path))


def ordered_structure(structure: Any, deps: Deps, on_disordered: str) -> tuple[Any, list[str]]:
    notes: list[str] = []
    if structure.is_ordered:
        return structure, notes

    if on_disordered == "reject":
        raise ValueError("Structure contains disorder or partial occupancies; set --on-disordered order to coerce.")

    species = []
    for site in structure:
        majority_species = max(site.species.items(), key=lambda item: float(item[1]))[0]
        species.append(majority_species)
    coerced = deps.Structure(
        structure.lattice,
        species,
        [site.frac_coords for site in structure],
        coords_are_cartesian=False,
        to_unit_cell=True,
    )
    notes.append("disordered_structure_coerced_to_majority_species")
    return coerced, notes


def validate_structure(structure: Any, max_sites: int, min_distance: float) -> dict[str, Any]:
    if len(structure) == 0:
        raise ValueError("Structure has zero sites.")
    if len(structure) > max_sites:
        raise ValueError(f"Structure has {len(structure)} sites, above --max-sites={max_sites}.")
    if not math.isfinite(float(structure.volume)) or float(structure.volume) <= 0:
        raise ValueError(f"Invalid cell volume: {structure.volume}")
    if not finite_matrix(structure.lattice.matrix):
        raise ValueError("Non-finite lattice matrix.")
    for site in structure:
        if not finite_vector(site.frac_coords) or not finite_vector(site.coords):
            raise ValueError("Non-finite site coordinates.")

    min_pair_distance = None
    if len(structure) > 1:
        distances = structure.distance_matrix
        best = math.inf
        for i in range(len(structure)):
            for j in range(len(structure)):
                if i != j:
                    best = min(best, float(distances[i][j]))
        min_pair_distance = best
        if best < min_distance:
            raise ValueError(
                f"Minimum interatomic distance {best:.4f} Å is below --min-distance={min_distance} Å."
            )

    return {
        "n_sites": len(structure),
        "volume": float(structure.volume),
        "min_pair_distance_angstrom": min_pair_distance,
    }


def sort_structure(structure: Any, deps: Deps) -> Any:
    sorted_sites = sorted(
        structure,
        key=lambda site: (
            int(site.specie.Z),
            round(float(site.frac_coords[0] % 1), 10),
            round(float(site.frac_coords[1] % 1), 10),
            round(float(site.frac_coords[2] % 1), 10),
        ),
    )
    return deps.Structure(
        structure.lattice,
        [site.specie for site in sorted_sites],
        [site.frac_coords for site in sorted_sites],
        coords_are_cartesian=False,
        to_unit_cell=True,
    )


def canonicalize_structure(
    structure: Any,
    deps: Deps,
    cell_mode: str,
    symprec: float,
    angle_tolerance: float,
) -> tuple[Any, dict[str, Any]]:
    info: dict[str, Any] = {
        "cell_mode_requested": cell_mode,
        "cell_mode_used": "input",
        "symprec": symprec,
        "angle_tolerance": angle_tolerance,
        "warnings": [],
    }
    working = structure.copy()

    if cell_mode != "input":
        try:
            analyzer = deps.SpacegroupAnalyzer(
                working,
                symprec=symprec,
                angle_tolerance=angle_tolerance,
            )
            if cell_mode == "primitive":
                working = analyzer.get_primitive_standard_structure()
            elif cell_mode == "conventional":
                working = analyzer.get_conventional_standard_structure()
            else:
                raise ValueError(f"Unknown cell mode: {cell_mode}")
            info["cell_mode_used"] = cell_mode
        except Exception as exc:
            info["warnings"].append(f"standardization_failed:{type(exc).__name__}:{exc}")
            working = structure.copy()

    working = sort_structure(working, deps)
    return working, info


def symmetry_info(structure: Any, deps: Deps, symprec: float, angle_tolerance: float) -> dict[str, Any]:
    info: dict[str, Any] = {
        "spacegroup_number": None,
        "spacegroup_symbol": None,
        "crystal_system": None,
        "wyckoffs": [None for _ in structure],
        "equivalent_atoms": [None for _ in structure],
        "symprec": symprec,
        "angle_tolerance": angle_tolerance,
        "error": None,
    }
    try:
        analyzer = deps.SpacegroupAnalyzer(
            structure,
            symprec=symprec,
            angle_tolerance=angle_tolerance,
        )
        info["spacegroup_number"] = int(analyzer.get_space_group_number())
        info["spacegroup_symbol"] = analyzer.get_space_group_symbol()
        info["crystal_system"] = analyzer.get_crystal_system()
        dataset = analyzer.get_symmetry_dataset()
        wyckoffs = getattr(dataset, "wyckoffs", None)
        equivalent_atoms = getattr(dataset, "equivalent_atoms", None)
        if wyckoffs is None and isinstance(dataset, dict):
            wyckoffs = dataset.get("wyckoffs")
            equivalent_atoms = dataset.get("equivalent_atoms")
        if wyckoffs is not None:
            info["wyckoffs"] = [str(x) for x in list(wyckoffs)]
        if equivalent_atoms is not None:
            info["equivalent_atoms"] = [int(x) for x in list(equivalent_atoms)]
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def structure_hash(structure: Any) -> str:
    payload = {
        "lattice": [[fmt_float(x, 10) for x in row] for row in structure.lattice.matrix],
        "sites": [
            {
                "species": site.specie.symbol,
                "frac": [fmt_float(float(x) % 1.0, 10) for x in site.frac_coords],
            }
            for site in structure
        ],
    }
    return hashlib.sha256(stable_json(payload).encode("utf-8")).hexdigest()


def ase_teacher_input(structure: Any, deps: Deps) -> dict[str, Any]:
    atoms = deps.AseAtomsAdaptor.get_atoms(structure)
    return {
        "format": "ase_atoms_json_v1",
        "n_atoms": int(len(atoms)),
        "atomic_numbers": [int(x) for x in atoms.get_atomic_numbers()],
        "chemical_symbols": list(atoms.get_chemical_symbols()),
        "positions_cartesian_angstrom": matrix_to_list(atoms.get_positions(), places=10),
        "scaled_positions": matrix_to_list(atoms.get_scaled_positions(wrap=True), places=10),
        "cell_angstrom": matrix_to_list(atoms.cell.array, places=10),
        "pbc": [bool(x) for x in atoms.pbc],
        "volume_angstrom3": float(atoms.get_volume()),
    }


def reduced_formula_tokens(structure: Any) -> str:
    composition = structure.composition.get_reduced_composition_and_factor()[0]
    pieces = []
    for element, amount in sorted(composition.items(), key=lambda item: item[0].X):
        amount_float = float(amount)
        if amount_float.is_integer():
            amount_str = str(int(amount_float))
        else:
            amount_str = fmt_float(amount_float, 4)
        pieces.append(f"{element.symbol}{amount_str}")
    return " ".join(pieces)


def compact_structure_text(
    structure: Any,
    symm: dict[str, Any],
    record_id: str,
    decimal_places: int,
) -> str:
    lattice = structure.lattice
    lengths = lattice.abc
    angles = lattice.angles
    sg_number = symm.get("spacegroup_number")
    sg_symbol = symm.get("spacegroup_symbol")
    wyckoffs = symm.get("wyckoffs") or [None for _ in structure]

    lines = [
        "<STRUCTURE>",
        f"<ID> {record_id}",
        f"<FORMULA> {reduced_formula_tokens(structure)}",
        (
            "<CELL> "
            f"a {fmt_float(lengths[0], decimal_places)} "
            f"b {fmt_float(lengths[1], decimal_places)} "
            f"c {fmt_float(lengths[2], decimal_places)} "
            f"alpha {fmt_float(angles[0], decimal_places)} "
            f"beta {fmt_float(angles[1], decimal_places)} "
            f"gamma {fmt_float(angles[2], decimal_places)}"
        ),
        f"<SYMMETRY> number {sg_number or 'unknown'} symbol {sg_symbol or 'unknown'}",
        "<SITES>",
    ]
    for idx, site in enumerate(structure):
        frac = [float(x) % 1.0 for x in site.frac_coords]
        wyckoff = wyckoffs[idx] if idx < len(wyckoffs) else None
        lines.append(
            f"{idx:04d} {site.specie.symbol} "
            f"wyckoff {wyckoff or 'unknown'} "
            f"x {fmt_float(frac[0], decimal_places)} "
            f"y {fmt_float(frac[1], decimal_places)} "
            f"z {fmt_float(frac[2], decimal_places)} "
            "occupancy 1.000"
        )
    lines.extend(["</SITES>", "</STRUCTURE>"])
    return "\n".join(lines)


def sanitized_cif_text(structure: Any, deps: Deps) -> str:
    return str(deps.CifWriter(structure, symprec=None))


def fallback_description(structure: Any, symm: dict[str, Any]) -> str:
    formula = structure.composition.reduced_formula
    sg_symbol = symm.get("spacegroup_symbol") or "unknown"
    sg_number = symm.get("spacegroup_number") or "unknown"
    crystal_system = symm.get("crystal_system") or "unknown"
    lengths = structure.lattice.abc
    angles = structure.lattice.angles
    species = ", ".join(sorted({site.specie.symbol for site in structure}))
    return (
        f"{formula} is an inorganic crystal structure with {len(structure)} sites "
        f"containing {species}. It crystallizes in the {crystal_system} crystal system "
        f"with space group {sg_symbol} ({sg_number}). The lattice parameters are "
        f"a={lengths[0]:.3f} Å, b={lengths[1]:.3f} Å, c={lengths[2]:.3f} Å, "
        f"alpha={angles[0]:.2f}°, beta={angles[1]:.2f}°, gamma={angles[2]:.2f}°."
    )


def robocrys_description(
    structure: Any,
    deps: Deps,
    condenser: Any,
    describer: Any,
    guess_oxidation_states: bool,
) -> tuple[str, list[str]]:
    description_structure = structure
    notes: list[str] = []
    if guess_oxidation_states:
        try:
            description_structure = deps.BVAnalyzer().get_oxi_state_decorated_structure(structure)
            notes.append("oxidation_states_guessed_for_description")
        except Exception as exc:
            notes.append(f"oxidation_state_guess_failed:{type(exc).__name__}:{exc}")
            description_structure = structure

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        condensed = condenser.condense_structure(description_structure)
        description = describer.describe(condensed)
    for warning in caught:
        notes.append(f"{warning.category.__name__}:{warning.message}")
    return description.strip(), notes


def sidecar_path(root: Path, folder: str, record_id: str, suffix: str) -> Path:
    return root / folder / f"{safe_record_id(record_id)}{suffix}"


def ensure_sidecar_dirs(output_dir: Path) -> None:
    for folder in [
        "teacher_inputs",
        "compact_structures",
        "sanitized_cifs",
        "robocrys_descriptions",
    ]:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)


def collect_labels(extra: dict[str, Any]) -> dict[str, Any]:
    label_keys = {
        "dft_energy_per_atom",
        "formation_energy_per_atom",
        "energy_above_hull",
        "band_gap",
        "is_stable",
        "split",
    }
    labels: dict[str, Any] = {}
    for key in label_keys:
        if key in extra and extra[key] not in (None, ""):
            value = extra[key]
            if key == "is_stable":
                labels[key] = str(value).lower() in {"1", "true", "yes", "stable"}
            elif key == "split":
                labels[key] = value
            else:
                labels[key] = float_or_none(value)
    return labels


def build_record(
    input_record: InputRecord,
    args: argparse.Namespace,
    deps: Deps,
    condenser: Any,
    describer: Any,
    output_dir: Path,
) -> dict[str, Any]:
    raw_structure = load_structure(input_record.structure_path, deps)
    raw_structure, ordering_notes = ordered_structure(raw_structure, deps, args.on_disordered)
    raw_validation = validate_structure(raw_structure, args.max_sites, args.min_distance)
    canonical_structure, canonical_info = canonicalize_structure(
        raw_structure,
        deps,
        args.cell_mode,
        args.symprec,
        args.angle_tolerance,
    )
    canonical_validation = validate_structure(
        canonical_structure,
        args.max_sites,
        args.min_distance,
    )
    symm = symmetry_info(canonical_structure, deps, args.symprec, args.angle_tolerance)
    canonical_hash = structure_hash(canonical_structure)

    teacher_input = ase_teacher_input(canonical_structure, deps)
    compact_text = compact_structure_text(
        canonical_structure,
        symm,
        input_record.record_id,
        args.decimal_places,
    )
    cif_text = sanitized_cif_text(canonical_structure, deps)
    fallback_text = fallback_description(canonical_structure, symm)

    description = ""
    description_method = "none"
    robocrys_notes: list[str] = []
    robocrys_error = None
    if args.robocrys_mode == "skip":
        description = fallback_text if args.on_robocrys_error == "fallback" else ""
        description_method = "fallback" if description else "skipped"
    else:
        try:
            description, robocrys_notes = robocrys_description(
                canonical_structure,
                deps,
                condenser,
                describer,
                args.guess_oxidation_states,
            )
            description_method = "robocrys"
        except Exception as exc:
            robocrys_error = f"{type(exc).__name__}: {exc}"
            if args.on_robocrys_error == "fail":
                raise
            if args.on_robocrys_error == "fallback":
                description = fallback_text
                description_method = "fallback_after_robocrys_error"
            else:
                description = ""
                description_method = "empty_after_robocrys_error"

    record = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "record_id": input_record.record_id,
        "source": {
            "source_dataset": input_record.source_dataset,
            "source_version": input_record.source_version,
            "source_url": input_record.source_url,
            "source_license": input_record.source_license,
            "original_path": str(input_record.structure_path),
        },
        "provenance": {
            "builder": Path(__file__).name,
            "builder_schema_version": DATASET_SCHEMA_VERSION,
            "package_versions": package_versions(),
        },
        "structure": {
            "structure_hash": canonical_hash,
            "formula_reduced": canonical_structure.composition.reduced_formula,
            "formula_anonymous": canonical_structure.composition.anonymized_formula,
            "chemical_system": "-".join(sorted({site.specie.symbol for site in canonical_structure})),
            "n_sites": len(canonical_structure),
            "volume_angstrom3": float(canonical_structure.volume),
            "density_g_cm3": float(canonical_structure.density),
            "is_ordered": bool(canonical_structure.is_ordered),
            "raw_validation": raw_validation,
            "canonical_validation": canonical_validation,
            "canonicalization": canonical_info,
            "ordering_notes": ordering_notes,
            "symmetry": symm,
        },
        "teacher_input": teacher_input,
        "student_input": {
            "compact_structure": compact_text,
            "sanitized_cif": cif_text,
            "robocrys_description": description,
            "description_method": description_method,
            "description_notes": robocrys_notes,
            "robocrys_error": robocrys_error,
            "fallback_description": fallback_text,
        },
        "labels": collect_labels(input_record.extra),
        "extra": {
            key: value
            for key, value in input_record.extra.items()
            if key not in collect_labels(input_record.extra)
        },
    }

    if args.write_sidecars:
        ensure_sidecar_dirs(output_dir)
        teacher_path = sidecar_path(output_dir, "teacher_inputs", input_record.record_id, ".json")
        compact_path = sidecar_path(output_dir, "compact_structures", input_record.record_id, ".txt")
        cif_path = sidecar_path(output_dir, "sanitized_cifs", input_record.record_id, ".cif")
        desc_path = sidecar_path(output_dir, "robocrys_descriptions", input_record.record_id, ".txt")

        teacher_path.write_text(
            json.dumps(teacher_input, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        compact_path.write_text(compact_text + "\n", encoding="utf-8")
        cif_path.write_text(cif_text, encoding="utf-8")
        desc_path.write_text(description + "\n", encoding="utf-8")

        record["sidecar_paths"] = {
            "teacher_input_json": str(teacher_path),
            "compact_structure_txt": str(compact_path),
            "sanitized_cif": str(cif_path),
            "robocrys_description_txt": str(desc_path),
        }

    return record


def init_worker(args: argparse.Namespace, output_dir: str) -> None:
    global _WORKER_ARGS, _WORKER_DEPS, _WORKER_CONDENSER, _WORKER_DESCRIBER, _WORKER_OUTPUT_DIR
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    _WORKER_ARGS = args
    _WORKER_OUTPUT_DIR = Path(output_dir)
    _WORKER_DEPS = load_deps()
    _WORKER_CONDENSER = _WORKER_DEPS.StructureCondenser()
    _WORKER_DESCRIBER = _WORKER_DEPS.StructureDescriber()


def build_record_worker(input_record: InputRecord) -> dict[str, Any]:
    if (
        _WORKER_ARGS is None
        or _WORKER_DEPS is None
        or _WORKER_CONDENSER is None
        or _WORKER_DESCRIBER is None
        or _WORKER_OUTPUT_DIR is None
    ):
        raise RuntimeError("Worker was not initialized.")
    return build_record(
        input_record,
        _WORKER_ARGS,
        _WORKER_DEPS,
        _WORKER_CONDENSER,
        _WORKER_DESCRIBER,
        _WORKER_OUTPUT_DIR,
    )


def make_example_input(output_dir: Path, deps: Deps) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    examples = {
        "NaCl.cif": deps.Structure(
            deps.Lattice.cubic(5.6402),
            ["Na", "Cl"],
            [[0, 0, 0], [0.5, 0.5, 0.5]],
        ),
        "Si.cif": deps.Structure(
            deps.Lattice.cubic(5.431),
            ["Si", "Si"],
            [[0, 0, 0], [0.25, 0.25, 0.25]],
        ),
        "LiFePO4.cif": deps.Structure(
            deps.Lattice.orthorhombic(10.334, 6.011, 4.693),
            ["Li", "Fe", "P", "O", "O", "O", "O"],
            [
                [0.0000, 0.0000, 0.0000],
                [0.2500, 0.2500, 0.2500],
                [0.0940, 0.2500, 0.4180],
                [0.0960, 0.2500, 0.7440],
                [0.4540, 0.2500, 0.2070],
                [0.1650, 0.0460, 0.2850],
                [0.1650, 0.4540, 0.2850],
            ],
        ),
    }
    for filename, structure in examples.items():
        (output_dir / filename).write_text(str(deps.CifWriter(structure, symprec=None)), encoding="utf-8")

    manifest_path = output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for filename in examples:
            row = {
                "record_id": Path(filename).stem,
                "structure_path": filename,
                "source_dataset": "example_generated",
                "source_version": "v1",
                "source_license": "CC0-1.0",
            }
            handle.write(json.dumps(row, sort_keys=True))
            handle.write("\n")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a GNN/MLIP-to-ModernBERT distillation dataset from crystal structures.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", help="CIF file, structure directory, or .jsonl/.csv manifest.")
    parser.add_argument("--output-dir", default="data/distillation_dataset", help="Output directory.")
    parser.add_argument("--recursive", action="store_true", help="Recursively scan input directories.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of records.")
    parser.add_argument("--source-dataset", default="unknown", help="Default source dataset name.")
    parser.add_argument("--source-version", default="unknown", help="Default source dataset version.")
    parser.add_argument("--source-url", default="", help="Default source URL.")
    parser.add_argument("--source-license", default="unknown", help="Default source license.")
    parser.add_argument("--max-sites", type=int, default=256, help="Reject structures above this site count.")
    parser.add_argument("--min-distance", type=float, default=0.5, help="Reject structures with closer atom pairs in Å.")
    parser.add_argument("--cell-mode", choices=["primitive", "conventional", "input"], default="primitive")
    parser.add_argument("--symprec", type=float, default=0.01, help="Symmetry tolerance for spglib/pymatgen.")
    parser.add_argument("--angle-tolerance", type=float, default=5.0, help="Angle tolerance for symmetry detection.")
    parser.add_argument("--decimal-places", type=int, default=4, help="Decimals for compact structure text.")
    parser.add_argument(
        "--on-disordered",
        choices=["reject", "order"],
        default="reject",
        help="How to handle partial occupancy/disordered structures.",
    )
    parser.add_argument(
        "--robocrys-mode",
        choices=["real", "skip"],
        default="real",
        help="Use real Robocrystallographer descriptions or skip them.",
    )
    parser.add_argument(
        "--on-robocrys-error",
        choices=["fallback", "empty", "fail"],
        default="fallback",
        help="Behavior when Robocrystallographer fails for a structure.",
    )
    parser.add_argument(
        "--guess-oxidation-states",
        action="store_true",
        help="Try bond-valence oxidation-state decoration before Robocrystallographer.",
    )
    parser.add_argument(
        "--write-sidecars",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write teacher input, compact text, CIF, and description sidecar files.",
    )
    parser.add_argument(
        "--make-example-input",
        help="Create a small example CIF directory and manifest, then exit.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop at the first invalid structure instead of writing invalid_records.jsonl.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for record generation. Use >1 for large Robocrystallographer runs.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress every N completed records. Set to 1 for verbose per-record logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    deps = load_deps()

    if args.make_example_input:
        make_example_input(Path(args.make_example_input).expanduser().resolve(), deps)
        print(f"Wrote example CIFs and manifest to {args.make_example_input}")
        return 0

    if not args.input:
        raise SystemExit("--input is required unless --make-example-input is used.")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records_in = discover_input_records(args)
    valid_records: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []

    if args.workers <= 1:
        condenser = deps.StructureCondenser()
        describer = deps.StructureDescriber()
        for idx, input_record in enumerate(records_in, start=1):
            try:
                record = build_record(input_record, args, deps, condenser, describer, output_dir)
                valid_records.append(record)
                if args.progress_every <= 1 or idx % args.progress_every == 0 or idx == len(records_in):
                    print(
                        f"[{idx}/{len(records_in)}] ok={len(valid_records)} invalid={len(invalid_records)} latest={input_record.record_id}",
                        file=sys.stderr,
                    )
            except Exception as exc:
                invalid = {
                    "record_id": input_record.record_id,
                    "structure_path": str(input_record.structure_path),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(limit=8),
                }
                invalid_records.append(invalid)
                print(f"[{idx}/{len(records_in)}] invalid: {input_record.record_id}: {exc}", file=sys.stderr)
                if args.fail_fast:
                    raise
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=init_worker,
            initargs=(args, str(output_dir)),
        ) as executor:
            futures = {
                executor.submit(build_record_worker, input_record): input_record
                for input_record in records_in
            }
            for idx, future in enumerate(as_completed(futures), start=1):
                input_record = futures[future]
                try:
                    record = future.result()
                    valid_records.append(record)
                    if args.progress_every <= 1 or idx % args.progress_every == 0 or idx == len(records_in):
                        print(
                            f"[{idx}/{len(records_in)}] ok={len(valid_records)} invalid={len(invalid_records)} latest={input_record.record_id}",
                            file=sys.stderr,
                        )
                except Exception as exc:
                    invalid = {
                        "record_id": input_record.record_id,
                        "structure_path": str(input_record.structure_path),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(limit=8),
                    }
                    invalid_records.append(invalid)
                    print(f"[{idx}/{len(records_in)}] invalid: {input_record.record_id}: {exc}", file=sys.stderr)
                    if args.fail_fast:
                        raise

    records_path = output_dir / "records.jsonl"
    invalid_path = output_dir / "invalid_records.jsonl"
    write_jsonl(records_path, valid_records)
    write_jsonl(invalid_path, invalid_records)

    manifest = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "output_dir": str(output_dir),
        "records_jsonl": str(records_path),
        "invalid_records_jsonl": str(invalid_path),
        "n_input_records": len(records_in),
        "n_valid_records": len(valid_records),
        "n_invalid_records": len(invalid_records),
        "args": vars(args),
        "package_versions": package_versions(),
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0 if valid_records else 2


if __name__ == "__main__":
    raise SystemExit(main())
