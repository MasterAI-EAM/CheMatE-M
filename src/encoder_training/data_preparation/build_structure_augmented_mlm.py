#!/usr/bin/env python3
"""Build SLICES, Robocrys, or graph companion MLM rows from audited links."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

from datasets import Dataset
from pymatgen.core import Structure
from transformers import AutoTokenizer

from crystal_graph_bpe import Edge, LabeledGraph, collect_pattern_frequencies, decode_bpe, deserialize, serialize, train_bpe


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=("slices", "robocrys", "graph", "graph_official"))
    p.add_argument("--links-jsonl", required=True)
    p.add_argument("--records-jsonl", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--graph-cutoff", type=float, default=5.0)
    p.add_argument("--graph-distance-bin", type=float, default=0.1)
    p.add_argument("--bpe-merges", type=int, default=2000)
    p.add_argument("--official-tokenizer-source", choices=("linked", "matbench_fold0"), default="linked")
    p.add_argument("--official-tokenizer-max-structures", type=int)
    p.add_argument("--official-bpe-backend", choices=("cpp", "numba", "python"), default="cpp")
    p.add_argument("--official-tokenizer-artifact", help="Reuse a completed official tokenizer artifact")
    p.add_argument("--max-records", type=int)
    return p.parse_args()


def load_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


def structure_from_record(record):
    structure_dict = record.get("structure", {}).get("pymatgen_dict")
    if structure_dict:
        return Structure.from_dict(structure_dict)
    return Structure.from_str(record["student_input"]["sanitized_cif"], fmt="cif")


def periodic_graph(structure: Structure, cutoff: float, distance_bin: float) -> LabeledGraph:
    order = sorted(
        range(len(structure)),
        key=lambda i: (str(structure[i].specie),) + tuple(round(float(x), 8) for x in structure[i].frac_coords),
    )
    old_to_new = {old: new for new, old in enumerate(order)}
    labels = [str(structure[old].specie) for old in order]
    centers, points, images, distances = structure.get_neighbor_list(cutoff)
    raw = []
    for center, point, image, distance in zip(centers, points, images, distances):
        src, dst = old_to_new[int(center)], old_to_new[int(point)]
        image_text = ",".join(str(int(x)) for x in image)
        dist_bin = int(round(float(distance) / distance_bin))
        raw.append((src, dst, f"d{dist_bin}:i{image_text}"))
    raw.sort()
    edges = [Edge(i, src, dst, label) for i, (src, dst, label) in enumerate(raw)]
    if not edges:
        raise ValueError("periodic neighbour graph has no edges")
    return LabeledGraph(labels, edges)


def matbench_fold0_tokenizer_structures(max_structures=None):
    """Official fold-0 train/val union, excluding both tasks' fold-0 test IDs."""
    from matbench.bench import MatbenchBenchmark

    bench = MatbenchBenchmark(autoload=False, subset=["matbench_mp_e_form", "matbench_mp_gap"])
    tasks = [bench.matbench_mp_e_form, bench.matbench_mp_gap]
    for task in tasks:
        task.load()
    excluded_ids = set()
    for task in tasks:
        test = task.get_test_data(0, include_target=False)
        excluded_ids.update(str(idx) for idx in test.index)
    structures = {}
    for task in tasks:
        x_train, _ = task.get_train_and_val_data(0, as_type="tuple")
        for idx, structure in x_train.items():
            key = str(idx)
            if key not in excluded_ids:
                structures.setdefault(key, structure)
    rows = sorted(structures.items())
    if max_structures:
        rows = rows[: int(max_structures)]
    if not rows:
        raise RuntimeError("Matbench fold-0 tokenizer training pool is empty")
    return rows, {
        "source": "matbench_mp_e_form+matbench_mp_gap fold-0 train+validation",
        "num_excluded_test_ids": len(excluded_ids),
        "num_unique_train_ids": len(structures),
        "num_selected": len(rows),
    }


def main():
    cfg = parse_args()
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    links = load_jsonl(cfg.links_jsonl)
    if cfg.max_records:
        links = links[: cfg.max_records]
    wanted = {row["record_id"] for row in links}
    records = {row["record_id"]: row for row in load_jsonl(cfg.records_jsonl) if row["record_id"] in wanted}
    from datasets import load_from_disk
    corpus = load_from_disk(cfg.corpus)
    linked_document_ids = {str(link["document_id"]) for link in links}
    chunks_by_document = {}
    for row in corpus:
        document_id = str(row["document_id"])
        if document_id in linked_document_ids:
            chunks_by_document.setdefault(document_id, []).append(row)
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer)
    stats = Counter()
    payloads = {}
    bpe_rules = []

    if cfg.mode == "graph_official":
        from official_crystal_graph_tokenizer import (
            OfficialCrystalTokenizer,
            crystal_relation_spec,
            save_artifact,
            spec_to_graph_data,
            train_official_tokenizer,
        )

        specs, graph_record_ids = [], []
        unique_record_ids = list(dict.fromkeys(link["record_id"] for link in links))
        for record_id in unique_record_ids:
            try:
                specs.append(crystal_relation_spec(
                    structure_from_record(records[record_id]), cfg.graph_cutoff, cfg.graph_distance_bin
                ))
                graph_record_ids.append(record_id)
            except Exception as exc:
                stats[f"official_graph_error:{type(exc).__name__}"] += 1
        if not specs:
            raise RuntimeError("no periodic graph passed official adapter construction")
        augmentation_specs = specs
        if cfg.official_tokenizer_artifact:
            artifact_path = Path(cfg.official_tokenizer_artifact)
            artifact = json.loads(artifact_path.read_text())
            if artifact.get("schema_version") != "official-graph-tokenizer-crystal-v1":
                raise ValueError(f"unsupported official tokenizer artifact: {artifact_path}")
            for key, expected in (
                ("graph_cutoff_angstrom", cfg.graph_cutoff),
                ("distance_bin_angstrom", cfg.graph_distance_bin),
            ):
                if float(artifact[key]) != float(expected):
                    raise ValueError(f"artifact {key}={artifact[key]} does not match requested {expected}")
            tokenizer_source = dict(artifact.get("tokenizer_training_source", {}))
            tokenizer_source["resumed_from_artifact"] = str(artifact_path.resolve())
        elif cfg.official_tokenizer_source == "matbench_fold0":
            tokenizer_specs = []
            source_rows, tokenizer_source = matbench_fold0_tokenizer_structures(
                cfg.official_tokenizer_max_structures
            )
            for source_id, structure in source_rows:
                try:
                    tokenizer_specs.append(crystal_relation_spec(
                        structure, cfg.graph_cutoff, cfg.graph_distance_bin
                    ))
                except Exception as exc:
                    stats[f"official_tokenizer_graph_error:{type(exc).__name__}"] += 1
            tokenizer_source["num_valid_graphs"] = len(tokenizer_specs)
        else:
            tokenizer_specs = augmentation_specs
            tokenizer_source = {
                "source": "linked peS2o augmentation structures",
                "num_selected": len(tokenizer_specs),
                "num_valid_graphs": len(tokenizer_specs),
            }
        if not cfg.official_tokenizer_artifact:
            artifact, _ = train_official_tokenizer(
                tokenizer_specs, cfg.bpe_merges, bpe_backend=cfg.official_bpe_backend
            )
        frozen = OfficialCrystalTokenizer(artifact)
        encoded = []
        for spec in augmentation_specs:
            graph_data = spec_to_graph_data(spec, frozen.loader)
            raw_tokens = frozen.serializer.serialize(graph_data).token_sequences[0]
            encoded.append(frozen.engine.encode(raw_tokens))
        artifact["tokenizer_training_source"] = tokenizer_source
        artifact["graph_cutoff_angstrom"] = cfg.graph_cutoff
        artifact["distance_bin_angstrom"] = cfg.graph_distance_bin
        save_artifact(output / "official_graph_tokenizer.json", artifact)
        # Upstream's codebook calls the largest assigned ID ``vocab_size``;
        # it is an inclusive upper bound rather than a token count.
        max_token_id = max(
            int(artifact["component_sep_token_id"]),
            len(artifact["labels"]) - 1,
            *(int(value) for rule in artifact["bpe"]["merge_rules"] for value in rule),
        )
        official_tokens = [f"§OGT{idx:06d}§" for idx in range(max_token_id + 1)]
        tokenizer.add_tokens(official_tokens, special_tokens=False)
        for record_id, token_ids in zip(graph_record_ids, encoded):
            payloads[record_id] = " ".join(official_tokens[int(token_id)] for token_id in token_ids)
        (output / "added_tokens.json").write_text(json.dumps(official_tokens, indent=2) + "\n")

    if cfg.mode == "graph":
        graphs, graph_record_ids = [], []
        unique_record_ids = list(dict.fromkeys(link["record_id"] for link in links))
        for record_id in unique_record_ids:
            try:
                graph = periodic_graph(structure_from_record(records[record_id]), cfg.graph_cutoff, cfg.graph_distance_bin)
                graphs.append(graph)
                graph_record_ids.append(record_id)
            except Exception as exc:
                stats[f"graph_error:{type(exc).__name__}"] += 1
        frequencies = collect_pattern_frequencies(graphs)
        valid_graphs, valid_record_ids, raw_sequences = [], [], []
        for graph, record_id in zip(graphs, graph_record_ids):
            try:
                raw = serialize(graph, frequencies)
                restored = deserialize(raw)
                if restored.node_labels != graph.node_labels or sorted(
                    (edge.src, edge.dst, edge.label) for edge in restored.edges
                ) != sorted((edge.src, edge.dst, edge.label) for edge in graph.edges):
                    raise AssertionError("graph serialization inverse validation failed")
                valid_graphs.append(graph)
                valid_record_ids.append(record_id)
                raw_sequences.append(raw)
            except Exception as exc:
                stats[f"graph_serialization_error:{type(exc).__name__}"] += 1
        if not raw_sequences:
            raise RuntimeError("no graph passed reversible serialization")
        bpe_rules, encoded = train_bpe(raw_sequences, cfg.bpe_merges)
        if any(decode_bpe(tokens, bpe_rules) != raw for tokens, raw in zip(encoded, raw_sequences)):
            raise AssertionError("graph BPE round-trip validation failed")
        tokenizer.add_tokens([rule[2] for rule in bpe_rules], special_tokens=False)
        for record_id, tokens in zip(valid_record_ids, encoded):
            payloads[record_id] = " ".join(tokens)
        codebook = {
            "schema_version": "crystal-graph-bpe-v1",
            "algorithm": "frequency-guided directed Eulerian serialization plus BPE",
            "graph_cutoff_angstrom": cfg.graph_cutoff,
            "distance_bin_angstrom": cfg.graph_distance_bin,
            "rules": bpe_rules,
        }
        (output / "graph_bpe_codebook.json").write_text(json.dumps(codebook, indent=2) + "\n")
        (output / "added_tokens.json").write_text(json.dumps([rule[2] for rule in bpe_rules], indent=2) + "\n")

    slices_backend = None
    if cfg.mode == "slices":
        from slices.core import SLICES
        # Encoding does not require energy relaxation. Disabling the relaxer
        # also avoids loading m3gnet's legacy TensorFlow checkpoint under
        # modern Keras, which is unrelated to structure2SLICES.
        slices_backend = SLICES(graph_method="econnn", relax_model=None)

    robocrys_condenser = None
    robocrys_describer = None
    if cfg.mode == "robocrys":
        from robocrys import StructureCondenser, StructureDescriber
        robocrys_condenser = StructureCondenser()
        robocrys_describer = StructureDescriber()

    representation_cache = {}

    rows = []
    for index, link in enumerate(links):
        record = records.get(link["record_id"])
        if not record:
            stats["missing_record"] += 1
            continue
        try:
            if cfg.mode == "robocrys":
                payload = representation_cache.get(link["record_id"])
                if payload is None:
                    existing = record["student_input"].get("robocrys_description")
                    if existing:
                        if link["description_quality"] not in {"high_confidence", "medium_confidence"}:
                            stats["excluded_fallback_description"] += 1
                            continue
                        payload = existing
                    else:
                        condensed = robocrys_condenser.condense_structure(structure_from_record(record))
                        payload = robocrys_describer.describe(condensed)
                        stats["robocrys_generated_on_demand"] += 1
                    representation_cache[link["record_id"]] = payload
            elif cfg.mode == "slices":
                payload = representation_cache.get(link["record_id"])
                if payload is None:
                    raw_slices = slices_backend.structure2SLICES(structure_from_record(record))
                    payload = slices_backend.get_canonical_SLICES(raw_slices)
                    representation_cache[link["record_id"]] = payload
            else:
                payload = payloads.get(link["record_id"])
                if not payload:
                    stats["missing_graph_payload"] += 1
                    continue
            if link.get("link_type") == "contextual_formula_candidate_polymorph":
                prefix = (
                    f"The linked paper mentions a solid material with reduced formula {link['formula_reduced']}. "
                    "The following is an evaluation-safe candidate polymorph with the same composition, "
                    "not an exact assignment of the paper's structure. "
                )
            else:
                prefix = (
                    f"The linked paper explicitly identifies material {link['mp_id']} with reduced formula "
                    f"{link['formula_reduced']}. "
                )
            representation_name = "graph" if cfg.mode == "graph_official" else cfg.mode
            structure_text = f"{prefix}Its {representation_name} representation is: {payload}"
            structure_ids = tokenizer(structure_text, add_special_tokens=False)["input_ids"]
            if len(structure_ids) + 8 > 4096:
                stats["excluded_structure_over_4096_tokens"] += 1
                continue
            for paper_chunk in chunks_by_document.get(str(link["document_id"]), []):
                heading = "Paper excerpt:\n"
                separator = "\n\nCandidate structure augmentation:\n"
                fixed_ids = tokenizer(heading + separator + structure_text, add_special_tokens=True)["input_ids"]
                # Tokenization at concatenation boundaries can differ by a few
                # tokens from tokenizing the fixed and paper pieces separately.
                # Reserve a small deterministic margin instead of risking an
                # overlength training example.
                budget = 4096 - len(fixed_ids) - 16
                if budget <= 0:
                    stats["excluded_no_paper_token_budget"] += 1
                    continue
                paper_ids = tokenizer(paper_chunk["text"], add_special_tokens=False)["input_ids"][:max(0, budget)]
                paper_text = tokenizer.decode(paper_ids, skip_special_tokens=True)
                if not paper_text.strip():
                    stats["excluded_empty_paper_excerpt"] += 1
                    continue
                text = heading + paper_text + separator + structure_text
                token_count = len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
                if token_count > 4096:
                    stats["excluded_over_4096_tokens"] += 1
                    continue
                rows.append({
                    "document_id": f"augmentation::{cfg.mode}::{link['document_id']}::{link['record_id']}",
                    "source": f"peS2o-paper-link+{link['structure_source_dataset']}",
                    "license": f"{link['paper_license']} AND {link['structure_source_license']}",
                    "created": date.today().isoformat(),
                    "fields": ["Materials Science", f"augmentation:{cfg.mode}"],
                    "text": text,
                    "token_count": token_count,
                    "chunk_id": int(paper_chunk["chunk_id"]),
                })
                stats["written"] += 1
        except Exception as exc:
            stats[f"generation_error:{type(exc).__name__}"] += 1

    if not rows:
        raise RuntimeError(f"No {cfg.mode} rows generated: {dict(stats)}")
    Dataset.from_list(rows).save_to_disk(str(output / "hf_dataset"))
    manifest = {
        "schema_version": "materials-mlm-structure-augmentation-v1",
        "mode": cfg.mode,
        "links_jsonl": str(Path(cfg.links_jsonl).resolve()),
        "records_jsonl": str(Path(cfg.records_jsonl).resolve()),
        "corpus": str(Path(cfg.corpus).resolve()),
        "output_dataset": str((output / "hf_dataset").resolve()),
        "num_input_links": len(links),
        "num_rows": len(rows),
        "num_tokens": sum(row["token_count"] for row in rows),
        "token_min": min(row["token_count"] for row in rows),
        "token_max": max(row["token_count"] for row in rows),
        "stats": dict(stats),
        "bpe_merges_learned": (
            len(artifact["bpe"]["merge_rules"]) if cfg.mode == "graph_official" else len(bpe_rules)
        ),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
