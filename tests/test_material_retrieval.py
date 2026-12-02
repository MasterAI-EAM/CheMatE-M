import json

import torch
import numpy as np

from material_retrieval.evaluate_head_free import aggregate, paired_details
from material_retrieval.build_clac import atoms_to_structure, select_mp_population
import pandas as pd


def test_paired_details_is_bidirectional_and_uses_stable_ties():
    left = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    right = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    ids = ["a", "b", "c"]
    rows = paired_details(left, right, ids, "left_to_right", chunk_size=2)
    assert [row["rank"] for row in rows] == [1, 2, 1]
    assert aggregate(rows)["recall@1"] == 2 / 3


def test_paired_details_restricted_candidate_pool():
    values = torch.eye(4)
    rows = paired_details(
        values, values, ["a", "b", "c", "d"], "left_to_right",
        candidate_indices=[[0, 1], [0, 1], [2, 3], [2, 3]],
    )
    assert all(row["rank"] == 1 for row in rows)
    assert all(row["candidate_count"] == 2 for row in rows)


def test_paired_details_rejects_duplicate_ids():
    values = torch.eye(2)
    try:
        paired_details(values, values, ["a", "a"], "left_to_right")
    except ValueError as exc:
        assert "unique material ID" in str(exc)
    else:
        raise AssertionError("duplicate IDs must fail closed")


def test_clac_arrow_style_nested_arrays_convert_to_structure():
    atoms = {
        "lattice_mat": np.asarray([np.asarray([3., 0., 0.]),
                                    np.asarray([0., 3., 0.]),
                                    np.asarray([0., 0., 3.])], dtype=object),
        "elements": np.asarray(["Na", "Cl"], dtype=object),
        "coords": np.asarray([np.asarray([0., 0., 0.]),
                               np.asarray([.5, .5, .5])], dtype=object),
        "cartesian": False,
    }
    structure = atoms_to_structure(atoms)
    assert structure.num_sites == 2
    assert structure.composition.reduced_formula == "NaCl"


def test_clac_full_released_population_does_not_take_ten_percent():
    frame = pd.DataFrame({"_source_index": [str(value) for value in range(100)]})
    assert len(select_mp_population(frame, "full_released", 3407)) == 100
    reconstructed = select_mp_population(frame, "paper_test_reconstruction", 3407)
    assert 0 < len(reconstructed) < len(frame)
