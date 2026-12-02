#!/usr/bin/env python3
"""Extract a high-precision inorganic-materials subset from an MLM corpus."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

from datasets import DatasetDict, load_dataset, load_from_disk


CATEGORY_PATTERNS = {
    "crystal": re.compile(
        r"\b(?:crystal(?:s|line|linity|lization|lisation|lograph\w*)?"
        r"|single[- ]crystal|polycrystal\w*|space group|unit cell|crystal lattice)\b",
        re.I,
    ),
    "inorganic": re.compile(r"\binorganic\b", re.I),
    "oxide": re.compile(
        r"\b(?:oxide|hydroxide|oxyhydroxide|perovskite|spinel|ferrite|titanate|zirconate|aluminate"
        r"|silicate|zirconia|alumina|ceria)\w*\b",
        re.I,
    ),
    "nonoxide": re.compile(
        r"\b(?:nitride|carbide|boride|phosphide|sulfide|selenide|telluride"
        r"|arsenide|antimonide|bismuthide|hydride|chalcogenide|halide|pnictide)\w*\b",
        re.I,
    ),
    "ceramic_glass": re.compile(
        r"\b(?:ceramic|glass[- ]ceramic|zeolite|mesoporous silica)\w*\b", re.I
    ),
    "metal_alloy": re.compile(
        r"\b(?:alloy|intermetallic|metallurg\w*|stainless steel|metallic glass)\w*\b",
        re.I,
    ),
    "mineral_cement": re.compile(
        r"\b(?:mineralogy|mineralogical|geopolymer\w*|cementitious"
        r"|cement clinker|portland cement|calcium silicate hydrate|hydroxyapatite"
        r"|apatite|borate glass|phosphate ceramic)\b",
        re.I,
    ),
    "solid_state": re.compile(
        r"\b(?:solid[- ]state|semiconductor|band[ -]gap|x-ray diffraction"
        r"|neutron diffraction|density functional theory|first[- ]principles)\b|\bDFT\b",
        re.I,
    ),
    "inorganic_energy": re.compile(
        r"\b(?:cathode material|anode material|solid electrolyte|ionic conductor"
        r"|photocatal\w*|electrocatal\w*)\b",
        re.I,
    ),
}

CORE_CATEGORIES = {
    "inorganic",
    "oxide",
    "nonoxide",
    "ceramic_glass",
    "metal_alloy",
    "mineral_cement",
    "inorganic_energy",
}
MATERIAL_FORM_PATTERN = re.compile(
    r"\b(?:thin film|nanoparticle|nanocrystal|catalyst|electrode|coating|ceramic"
    r"|powder|layer|photocatalyst|semiconductor|epitaxial film|epitaxial layer)s?\b",
    re.I,
)
STRONG_OXIDE_PATTERN = re.compile(
    r"\b(?:hydroxide|oxyhydroxide|perovskite|spinel|ferrite|titanate|zirconate"
    r"|aluminate|silicate|zirconia|alumina|ceria)\w*\b",
    re.I,
)
SOLID_OXIDE_CONTEXT = re.compile(
    r"\b(?:synthesi[sz]|deposition|cataly\w*|electrochem\w*|adsorption|combustion"
    r"|solid[- ]state|nanomaterial|photovoltaic|battery)\w*\b",
    re.I,
)
ELEMENTS = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
    "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
    "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo",
    "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
}
FORMULA_TOKEN = re.compile(r"(?<![A-Za-z])([A-Z][A-Za-z0-9.]{0,24})(?![A-Za-z])")
FORMULA_PART = re.compile(r"([A-Z][a-z]?)(?:\d+(?:\.\d+)?)?")
FORMULA_STOPWORDS = {"A", "As", "At", "He", "I", "In", "No"}
FORMULA_ACRONYMS = {"UV", "US"}


def has_chemical_formula(text: str) -> bool:
    for candidate in FORMULA_TOKEN.findall(text):
        if candidate in FORMULA_ACRONYMS:
            continue
        parts = FORMULA_PART.findall(candidate)
        if not parts:
            continue
        rebuilt = "".join(match.group(0) for match in FORMULA_PART.finditer(candidate))
        if rebuilt != candidate or any(element not in ELEMENTS for element in parts):
            continue
        if any(char.isdigit() for char in candidate):
            return True
        if any(len(element) == 2 for element in parts) and candidate not in FORMULA_STOPWORDS:
            return True
    return False


def evidence(text: str) -> dict[str, int]:
    return {
        category: len(pattern.findall(text))
        for category, pattern in CATEGORY_PATTERNS.items()
        if pattern.search(text)
    }


def selection_reasons(text: str) -> list[str]:
    title_region = text.split("\n", 1)[0][:300]
    title_hits = evidence(title_region)
    title_core = CORE_CATEGORIES.intersection(title_hits)
    formula = has_chemical_formula(title_region)

    if "oxide" in title_core and not (
        STRONG_OXIDE_PATTERN.search(title_region)
        or MATERIAL_FORM_PATTERN.search(title_region)
        or SOLID_OXIDE_CONTEXT.search(title_region)
        or formula
    ):
        title_core.remove("oxide")

    reasons = [f"title:{category}" for category in sorted(title_core)]
    if formula and MATERIAL_FORM_PATTERN.search(title_region):
        reasons.append("title:formula_plus_material_form")
    return sorted(set(reasons))


def iter_documents(dataset):
    document_id = None
    rows = []
    for row in dataset:
        row_document_id = str(row["document_id"])
        if document_id is not None and row_document_id != document_id:
            yield rows
            rows = []
        document_id = row_document_id
        rows.append(row)
    if rows:
        yield rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=12)
    args = parser.parse_args()

    loaded = load_from_disk(str(args.input_dataset))
    if not isinstance(loaded, DatasetDict):
        raise ValueError("Input must be a DatasetDict with train and validation splits")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")

    jsonl_dir = args.output_dir / "jsonl"
    jsonl_dir.mkdir(parents=True)
    stats = Counter()
    reason_counts = Counter()
    samples = []

    for split in ("train", "validation"):
        output_path = jsonl_dir / f"{split}.jsonl.gz"
        with gzip.open(output_path, "wt", encoding="utf-8") as handle:
            for rows in iter_documents(loaded[split]):
                stats[f"{split}_documents_seen"] += 1
                document_text = "\n\n".join(row["text"] for row in rows)
                reasons = selection_reasons(document_text)
                if not reasons:
                    continue
                stats[f"{split}_documents"] += 1
                for reason in reasons:
                    reason_counts[reason] += 1
                for row in rows:
                    output = dict(row)
                    output["selection_reasons"] = reasons
                    handle.write(json.dumps(output, ensure_ascii=False) + "\n")
                    stats[f"{split}_chunks"] += 1
                    stats[f"{split}_tokens"] += int(row["token_count"])
                if len(samples) < args.sample_count:
                    samples.append(
                        {
                            "split": split,
                            "document_id": str(rows[0]["document_id"]),
                            "reasons": reasons,
                            "text": " ".join(rows[0]["text"].split())[:500],
                        }
                    )

    dataset = DatasetDict(
        {
            split: load_dataset(
                "json",
                data_files=str(jsonl_dir / f"{split}.jsonl.gz"),
                split="train",
            )
            for split in ("train", "validation")
        }
    )
    dataset.save_to_disk(str(args.output_dir / "hf_dataset"))
    manifest = {
        "input_dataset": str(args.input_dataset),
        "selection_policy": {
            "title_region": "first line, truncated to 300 characters",
            "accept_if": [
                "the title contains an inorganic material-family category",
                "the title contains both a chemical formula and a material-form term",
            ],
            "categories": sorted(CATEGORY_PATTERNS),
        },
        "stats": dict(stats),
        "selection_reason_document_counts": dict(reason_counts.most_common()),
        "samples": samples,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
