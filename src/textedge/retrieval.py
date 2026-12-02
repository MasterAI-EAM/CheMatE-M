from __future__ import annotations
import re
import numpy as np

FORMULA = re.compile(r"(?<![A-Za-z])(?:[A-Z][a-z]?\d*(?:\.\d+)?){2,}(?![a-z])")


def mask_formulas(text: str) -> str:
    """Remove formulas without introducing replacement tokens or extra length."""
    return " ".join(FORMULA.sub(" ", str(text)).split())


def retrieval_metrics(scores, positive_indices=None, k=10,
                      query_ids=None, target_ids=None):
    outcomes = retrieval_outcomes(
        scores, positive_indices=positive_indices, k=k,
        query_ids=query_ids, target_ids=target_ids,
    )
    ranks, ndcg = outcomes["rank"], outcomes["ndcg@10"]
    return {"recall@1": float(np.mean(ranks <= 1)), "recall@5": float(np.mean(ranks <= 5)),
            "recall@10": float(np.mean(ranks <= 10)), "mrr@10": float(outcomes["reciprocal_rank@10"].mean()),
            "ndcg@10": float(ndcg.mean()), "median_rank": float(np.median(ranks)), "mean_rank": float(ranks.mean())}


def retrieval_outcomes(scores, positive_indices=None, k=10,
                       query_ids=None, target_ids=None):
    """Return per-query contributions used by standard paired IR tests."""
    scores = np.asarray(scores); n = scores.shape[0]
    order = np.argsort(-scores, axis=1, kind="stable")
    if query_ids is not None or target_ids is not None:
        if query_ids is None or target_ids is None:
            raise ValueError("query_ids and target_ids must be supplied together")
        query_ids = np.asarray(query_ids).astype(str)
        target_ids = np.asarray(target_ids).astype(str)
        if len(query_ids) != n or len(target_ids) != scores.shape[1]:
            raise ValueError("ID arrays must align with score rows and columns")
        relevant = target_ids[order] == query_ids[:, None]
        if not np.all(relevant.any(axis=1)):
            raise ValueError("every query must have at least one positive target")
        ranks = relevant.argmax(axis=1) + 1
        cutoff = min(k, scores.shape[1])
        discounts = 1 / np.log2(np.arange(2, cutoff + 2))
        dcg = (relevant[:, :cutoff] * discounts).sum(axis=1)
        relevant_counts = (target_ids[None, :] == query_ids[:, None]).sum(axis=1)
        cumulative_ideal = np.concatenate(([0.0], np.cumsum(discounts)))
        idcg = cumulative_ideal[np.minimum(relevant_counts, cutoff)]
        ndcg = dcg / idcg
    else:
        positives = np.arange(n) if positive_indices is None else np.asarray(positive_indices)
        ranks = np.array([np.flatnonzero(order[i] == positives[i])[0] + 1 for i in range(n)])
        ndcg = np.where(ranks <= k, 1 / np.log2(ranks + 1), 0)
    return {
        "rank": ranks.astype(int),
        "reciprocal_rank@10": np.where(ranks <= k, 1 / ranks, 0.0),
        "ndcg@10": np.asarray(ndcg, dtype=float),
        "hit@1": (ranks <= 1).astype(int),
        "hit@5": (ranks <= 5).astype(int),
        "hit@10": (ranks <= 10).astype(int),
    }


def bidirectional_metrics(left, right, material_ids=None):
    scores = np.asarray(left) @ np.asarray(right).T
    if material_ids is None:
        forward, reverse = retrieval_metrics(scores), retrieval_metrics(scores.T)
    else:
        forward = retrieval_metrics(scores, query_ids=material_ids, target_ids=material_ids)
        reverse = retrieval_metrics(scores.T, query_ids=material_ids, target_ids=material_ids)
    result = {"mat2seq_to_description": forward, "description_to_mat2seq": reverse,
              "selection_mrr@10": .5 * (forward["mrr@10"] + reverse["mrr@10"])}
    if material_ids is not None:
        ids = np.asarray(material_ids).astype(str)
        result.update({"positive_definition": "same_material_id",
                       "rows": int(len(ids)),
                       "unique_material_ids": int(len(np.unique(ids)))})
    return result


def bidirectional_query_details(left, right, material_ids, condition="standard"):
    """Return paired per-material outcomes for both retrieval directions."""
    ids = np.asarray(material_ids).astype(str)
    scores = np.asarray(left) @ np.asarray(right).T
    directions = {
        "mat2seq_to_description": retrieval_outcomes(scores, query_ids=ids, target_ids=ids),
        "description_to_mat2seq": retrieval_outcomes(scores.T, query_ids=ids, target_ids=ids),
    }
    rows = []
    for direction, outcomes in directions.items():
        for index, material_id in enumerate(ids):
            rows.append({
                "material_id": material_id,
                "direction": direction,
                "condition": condition,
                "rank": int(outcomes["rank"][index]),
                "reciprocal_rank@10": float(outcomes["reciprocal_rank@10"][index]),
                "ndcg@10": float(outcomes["ndcg@10"][index]),
                "hit@1": int(outcomes["hit@1"][index]),
                "hit@5": int(outcomes["hit@5"][index]),
                "hit@10": int(outcomes["hit@10"][index]),
            })
    return rows


def same_composition_query_details(scores, compositions, material_ids):
    """Return outcomes for the exact eligible subset used by the hard-negative metric."""
    scores = np.asarray(scores)
    compositions = np.asarray([str(value).strip() for value in compositions])
    ids = np.asarray(material_ids).astype(str)
    eligible_values = {
        value for value in np.unique(compositions[compositions != ""])
        if len(np.unique(ids[compositions == value])) >= 2
    }
    eligible = np.asarray([i for i, value in enumerate(compositions) if value in eligible_values], dtype=int)
    if not len(eligible):
        return []
    masked = same_composition_scores(scores, compositions)
    directions = {
        "mat2seq_to_description": retrieval_outcomes(masked[eligible], query_ids=ids[eligible], target_ids=ids),
        "description_to_mat2seq": retrieval_outcomes(masked.T[eligible], query_ids=ids[eligible], target_ids=ids),
    }
    rows = []
    for direction, outcomes in directions.items():
        for local_index, source_index in enumerate(eligible):
            rows.append({
                "material_id": str(ids[source_index]),
                "direction": direction,
                "condition": "same_composition_hard_negatives",
                "rank": int(outcomes["rank"][local_index]),
                "reciprocal_rank@10": float(outcomes["reciprocal_rank@10"][local_index]),
                "ndcg@10": float(outcomes["ndcg@10"][local_index]),
                "hit@1": int(outcomes["hit@1"][local_index]),
                "hit@5": int(outcomes["hit@5"][local_index]),
                "hit@10": int(outcomes["hit@10"][local_index]),
            })
    return rows


def same_composition_scores(scores, compositions):
    scores = np.asarray(scores).copy(); compositions = np.asarray(compositions)
    allowed = compositions[:, None] == compositions[None, :]
    scores[~allowed] = -np.inf
    return scores


def same_composition_metrics(scores, compositions, material_ids=None):
    """Evaluate only queries that have at least one same-composition negative."""
    scores = np.asarray(scores)
    compositions = np.asarray([str(value).strip() for value in compositions])
    if scores.shape != (len(compositions), len(compositions)):
        raise ValueError("scores must be square and aligned with compositions")
    if material_ids is None:
        unique, counts = np.unique(compositions[compositions != ""], return_counts=True)
        eligible_values = set(unique[counts >= 2])
    else:
        ids_for_eligibility = np.asarray(material_ids).astype(str)
        eligible_values = {
            value for value in np.unique(compositions[compositions != ""])
            if len(np.unique(ids_for_eligibility[compositions == value])) >= 2
        }
    eligible = np.asarray([i for i, value in enumerate(compositions) if value in eligible_values], dtype=int)
    result = {
        "eligible_queries": int(len(eligible)),
        "total_queries": int(len(compositions)),
        "coverage": float(len(eligible) / len(compositions)) if len(compositions) else 0.0,
        "eligible_compositions": int(len(eligible_values)),
    }
    if not len(eligible):
        result.update({"mat2seq_to_description": None, "description_to_mat2seq": None})
        return result
    masked = same_composition_scores(scores, compositions)
    if material_ids is None:
        forward = retrieval_metrics(masked[eligible], positive_indices=eligible)
        reverse = retrieval_metrics(masked.T[eligible], positive_indices=eligible)
    else:
        ids = np.asarray(material_ids).astype(str)
        forward = retrieval_metrics(masked[eligible], query_ids=ids[eligible], target_ids=ids)
        reverse = retrieval_metrics(masked.T[eligible], query_ids=ids[eligible], target_ids=ids)
        result["positive_definition"] = "same_material_id"
    result.update({"mat2seq_to_description": forward,
                   "description_to_mat2seq": reverse})
    return result
