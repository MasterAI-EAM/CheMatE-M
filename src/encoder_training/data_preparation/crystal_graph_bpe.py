"""Deterministic frequency-guided serialization and BPE for periodic graphs.

This is an independent implementation of the algorithmic description in
arXiv:2603.11099v1. It does not contain source from the authors' unlicensed
repository. Reversibility is with respect to the discretized finite multigraph.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, order=True)
class Edge:
    edge_id: int
    src: int
    dst: int
    label: str


@dataclass
class LabeledGraph:
    node_labels: list[str]
    edges: list[Edge]  # directed arcs; every arc is serialized exactly once


def pattern(graph: LabeledGraph, edge: Edge) -> tuple[str, str, str]:
    return graph.node_labels[edge.src], edge.label, graph.node_labels[edge.dst]


def collect_pattern_frequencies(graphs: Iterable[LabeledGraph]) -> Counter:
    frequencies = Counter()
    for graph in graphs:
        frequencies.update(pattern(graph, edge) for edge in graph.edges)
    return frequencies


def serialize(graph: LabeledGraph, frequencies: Counter) -> list[str]:
    """Frequency-guided deterministic Hierholzer traversal.

    Canonical node IDs are emitted to make the discrete multigraph exactly
    reconstructable. They are assigned before this function by sorting sites on
    element and rounded fractional coordinates.
    """
    if not graph.node_labels:
        raise ValueError("graph has no nodes")
    adjacency: dict[int, list[Edge]] = defaultdict(list)
    for edge in graph.edges:
        adjacency[edge.src].append(edge)
    for src in adjacency:
        adjacency[src].sort(
            key=lambda edge: (
                -frequencies[pattern(graph, edge)],
                graph.node_labels[edge.dst], edge.label, edge.dst, edge.edge_id,
            )
        )
    start = min(range(len(graph.node_labels)), key=lambda i: (graph.node_labels[i], i))
    stack: list[tuple[int, Edge | None]] = [(start, None)]
    circuit: list[tuple[int, Edge | None]] = []
    positions = Counter()
    while stack:
        node, incoming = stack[-1]
        pos = positions[node]
        if pos < len(adjacency[node]):
            edge = adjacency[node][pos]
            positions[node] += 1
            stack.append((edge.dst, edge))
        else:
            circuit.append(stack.pop())
    circuit.reverse()
    if len(circuit) != len(graph.edges) + 1:
        raise ValueError("directed graph is not Eulerian from the canonical start node")
    # Node IDs are required for exact reconstruction. Edge IDs are not: each
    # traversed edge occurrence is already represented once by its position in
    # the sequence, and embedding a globally unique edge ID prevents BPE from
    # discovering recurrent chemistry/topology patterns.
    tokens = ["N", str(circuit[0][0]), graph.node_labels[circuit[0][0]]]
    for node, incoming in circuit[1:]:
        assert incoming is not None
        tokens.extend(("E", incoming.label, "N", str(node), graph.node_labels[node]))
    return tokens


def serialize_components(graph: LabeledGraph, frequencies: Counter) -> list[list[str]]:
    """Deterministically serialize every weak component of a cutoff graph."""
    if not graph.node_labels:
        raise ValueError("graph has no nodes")
    neighbours: dict[int, set[int]] = defaultdict(set)
    for edge in graph.edges:
        neighbours[edge.src].add(edge.dst)
        neighbours[edge.dst].add(edge.src)
    remaining = set(range(len(graph.node_labels)))
    components: list[list[int]] = []
    while remaining:
        start = min(remaining)
        stack = [start]
        component = []
        remaining.remove(start)
        while stack:
            node = stack.pop()
            component.append(node)
            for other in sorted(neighbours[node], reverse=True):
                if other in remaining:
                    remaining.remove(other)
                    stack.append(other)
        components.append(sorted(component))
    components.sort(key=lambda nodes: tuple((graph.node_labels[node], node) for node in nodes))
    if len(components) == 1:
        return [serialize(graph, frequencies)]
    serialized = []
    for nodes in components:
        old_to_new = {old: new for new, old in enumerate(nodes)}
        node_set = set(nodes)
        edges = [
            Edge(i, old_to_new[edge.src], old_to_new[edge.dst], edge.label)
            for i, edge in enumerate(graph.edges)
            if edge.src in node_set and edge.dst in node_set
        ]
        subgraph = LabeledGraph([graph.node_labels[node] for node in nodes], edges)
        serialized.append(serialize(subgraph, frequencies))
    return serialized


def deserialize(tokens: list[str]) -> LabeledGraph:
    """Invert the alternating node/edge serialization exactly."""
    if len(tokens) < 3 or tokens[0] != "N" or (len(tokens) - 3) % 5:
        raise ValueError("invalid serialized graph token sequence")
    labels_by_id: dict[int, str] = {}
    current = int(tokens[1])
    labels_by_id[current] = tokens[2]
    edges = []
    pos = 3
    while pos < len(tokens):
        if tokens[pos] != "E" or tokens[pos + 2] != "N":
            raise ValueError("invalid node-edge-node token pattern")
        label = tokens[pos + 1]
        target = int(tokens[pos + 3])
        node_label = tokens[pos + 4]
        if target in labels_by_id and labels_by_id[target] != node_label:
            raise ValueError("inconsistent label for serialized node ID")
        labels_by_id[target] = node_label
        edges.append(Edge(len(edges), current, target, label))
        current = target
        pos += 5
    expected_ids = set(range(max(labels_by_id) + 1))
    if set(labels_by_id) != expected_ids:
        raise ValueError("serialized node IDs are not contiguous")
    return LabeledGraph([labels_by_id[i] for i in range(len(labels_by_id))], edges)


def train_bpe(sequences: list[list[str]], num_merges: int, min_frequency: int = 2):
    work = [list(seq) for seq in sequences]
    rules: list[tuple[str, str, str]] = []
    for rank in range(num_merges):
        pairs = Counter(pair for seq in work for pair in zip(seq, seq[1:]))
        if not pairs:
            break
        pair, count = min(pairs.items(), key=lambda item: (-item[1], item[0]))
        if count < min_frequency:
            break
        merged = f"§GT{rank:04d}§"
        rules.append((pair[0], pair[1], merged))
        work = [apply_rule(seq, pair[0], pair[1], merged) for seq in work]
    return rules, work


def apply_rule(sequence: list[str], left: str, right: str, merged: str) -> list[str]:
    out, i = [], 0
    while i < len(sequence):
        if i + 1 < len(sequence) and sequence[i] == left and sequence[i + 1] == right:
            out.append(merged)
            i += 2
        else:
            out.append(sequence[i])
            i += 1
    return out


def encode_bpe(sequence: list[str], rules: list[tuple[str, str, str]]) -> list[str]:
    for left, right, merged in rules:
        sequence = apply_rule(sequence, left, right, merged)
    return sequence


def decode_bpe(sequence: list[str], rules: list[tuple[str, str, str]]) -> list[str]:
    inverse = {merged: (left, right) for left, right, merged in rules}
    out = list(sequence)
    for _, _, merged in reversed(rules):
        expanded = []
        for token in out:
            expanded.extend(inverse[token] if token == merged else (token,))
        out = expanded
    return out
