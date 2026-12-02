"""Established paired randomization, bootstrap, McNemar, and Holm procedures."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairedResult:
    effect: float
    ci95_low: float
    ci95_high: float
    p_value: float | None
    n_blocks: int


def _validate_vector(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite non-empty vector")
    return array


def paired_randomization_mean(differences, resamples=100_000, seed=20260808, chunk_size=256):
    """Two-sided Fisher randomization test for a paired mean difference."""
    values = _validate_vector(differences, "differences")
    observed = abs(float(values.mean()))
    n = len(values)
    if n <= 20:
        indices = np.arange(1 << n, dtype=np.uint64)[:, None]
        bits = ((indices >> np.arange(n, dtype=np.uint64)) & 1).astype(np.int8)
        randomized = ((bits * 2 - 1) @ values) / n
        return float(np.mean(np.abs(randomized) >= observed - 1e-15))
    # Identical differences are exchangeable under the paired null.  Drawing the
    # number of positive signs in each exact-value stratum is mathematically
    # identical to drawing one sign per pair, but avoids an O(resamples * n)
    # allocation for retrieval sets with thousands of queries.
    unique, counts = np.unique(values, return_counts=True)
    rng = np.random.default_rng(seed)
    exceed = 0
    completed = 0
    while completed < resamples:
        size = min(chunk_size, resamples - completed)
        positives = rng.binomial(counts, 0.5, size=(size, len(unique)))
        randomized = ((2 * positives - counts) @ unique) / n
        exceed += int(np.count_nonzero(np.abs(randomized) >= observed - 1e-15))
        completed += size
    return float((exceed + 1) / (resamples + 1))


def paired_bootstrap_mean(differences, resamples=10_000, seed=20260808, chunk_size=128):
    """Paired percentile-bootstrap CI for a mean difference."""
    values = _validate_vector(differences, "differences")
    rng = np.random.default_rng(seed)
    n = len(values)
    unique, counts = np.unique(values, return_counts=True)
    probabilities = counts / n
    samples = np.empty(resamples, dtype=float)
    completed = 0
    while completed < resamples:
        size = min(chunk_size, resamples - completed)
        weights = rng.multinomial(n, probabilities, size=size)
        samples[completed:completed + size] = (weights @ unique) / n
        completed += size
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def paired_mean_test(a, b, bootstrap_resamples=10_000, permutation_resamples=100_000,
                     seed=20260808):
    left, right = _validate_vector(a, "a"), _validate_vector(b, "b")
    if left.shape != right.shape:
        raise ValueError("paired vectors must have identical shape")
    differences = left - right
    low, high = paired_bootstrap_mean(differences, bootstrap_resamples, seed)
    p_value = paired_randomization_mean(differences, permutation_resamples, seed + 1)
    return PairedResult(float(differences.mean()), low, high, p_value, len(differences))


def exact_mcnemar(a, b):
    """Two-sided exact McNemar p-value for paired binary outcomes."""
    left, right = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if left.shape != right.shape or left.ndim != 1 or not len(left):
        raise ValueError("McNemar inputs must be non-empty paired vectors")
    if not np.isin(left, [0, 1]).all() or not np.isin(right, [0, 1]).all():
        raise ValueError("McNemar inputs must be binary")
    b_only = int(np.count_nonzero((left == 1) & (right == 0)))
    a_only = int(np.count_nonzero((left == 0) & (right == 1)))
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0, a_only, b_only
    tail = sum(math.comb(discordant, k) for k in range(min(a_only, b_only) + 1)) / (2 ** discordant)
    return min(1.0, 2 * tail), a_only, b_only


def holm_adjust(p_values):
    """Holm (1979) family-wise adjusted p-values in original order."""
    values = _validate_vector(p_values, "p_values")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    order = np.argsort(values, kind="stable")
    adjusted_sorted = np.maximum.accumulate((len(values) - np.arange(len(values))) * values[order])
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def f1_from_counts(stats, average, selected_indices=None):
    """Compute F1 from [TP..., predicted..., truth...] sufficient statistics."""
    stats = np.asarray(stats, dtype=float)
    labels = stats.shape[-1] // 3
    tp, predicted, truth = np.split(stats, [labels, 2 * labels], axis=-1)
    if selected_indices is not None:
        selected = np.asarray(selected_indices, dtype=int)
        tp, predicted, truth = tp[..., selected], predicted[..., selected], truth[..., selected]
    if average == "macro":
        denominator = predicted + truth
        scores = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator != 0)
        return scores.mean(axis=-1)
    if average == "micro":
        denominator = predicted.sum(axis=-1) + truth.sum(axis=-1)
        return np.divide(2 * tp.sum(axis=-1), denominator,
                         out=np.zeros_like(denominator), where=denominator != 0)
    raise ValueError(f"unsupported F1 average: {average}")


def grouped_f1_statistics(truth, prediction, groups, labels):
    truth, prediction, groups = np.asarray(truth), np.asarray(prediction), np.asarray(groups)
    if not (truth.shape == prediction.shape == groups.shape) or truth.ndim != 1:
        raise ValueError("truth, prediction, and groups must be aligned vectors")
    label_to_index = {str(label): index for index, label in enumerate(labels)}
    unknown_truth = set(map(str, truth)) - set(label_to_index)
    unknown_prediction = set(map(str, prediction)) - set(label_to_index)
    if unknown_truth or unknown_prediction:
        raise ValueError(f"unknown labels truth={unknown_truth} prediction={unknown_prediction}")
    unique_groups, group_index = np.unique(groups.astype(str), return_inverse=True)
    k = len(labels)
    stats = np.zeros((len(unique_groups), 3 * k), dtype=np.int64)
    for row, (truth_value, prediction_value) in enumerate(zip(truth, prediction)):
        group = group_index[row]
        truth_index = label_to_index[str(truth_value)]
        prediction_index = label_to_index[str(prediction_value)]
        stats[group, truth_index + 2 * k] += 1
        stats[group, prediction_index + k] += 1
        if truth_index == prediction_index:
            stats[group, truth_index] += 1
    return unique_groups, stats


def grouped_f1_test(truth, prediction_a, prediction_b, groups, labels, average="macro",
                    scoring_labels=None,
                    bootstrap_resamples=10_000, permutation_resamples=100_000,
                    seed=20260808, chunk_size=64):
    """Document/row-block paired bootstrap and approximate-randomization F1 test."""
    unique_a, stats_a = grouped_f1_statistics(truth, prediction_a, groups, labels)
    unique_b, stats_b = grouped_f1_statistics(truth, prediction_b, groups, labels)
    if not np.array_equal(unique_a, unique_b):
        raise ValueError("model group sets do not match")
    n = len(unique_a)
    # Compress identical block sufficient-statistic pairs.  Multinomial
    # bootstrap weights and independent label swaps can then be sampled per
    # stratum without changing either procedure's null distribution.
    patterns, pattern_counts = np.unique(
        np.concatenate([stats_a, stats_b], axis=1), axis=0, return_counts=True,
    )
    width = stats_a.shape[1]
    pattern_a, pattern_b = patterns[:, :width], patterns[:, width:]
    selected = None if scoring_labels is None else [list(map(str, labels)).index(str(label)) for label in scoring_labels]
    observed_a = float(f1_from_counts(stats_a.sum(axis=0), average, selected))
    observed_b = float(f1_from_counts(stats_b.sum(axis=0), average, selected))
    observed = observed_a - observed_b
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(bootstrap_resamples, dtype=float)
    completed = 0
    while completed < bootstrap_resamples:
        size = min(chunk_size, bootstrap_resamples - completed)
        weights = rng.multinomial(n, pattern_counts / n, size=size)
        bootstrap[completed:completed + size] = (
            f1_from_counts(weights @ pattern_a, average, selected)
            - f1_from_counts(weights @ pattern_b, average, selected)
        )
        completed += size
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    total_a = stats_a.sum(axis=0)
    total_b = stats_b.sum(axis=0)
    delta = pattern_b - pattern_a
    exceed = completed = 0
    rng = np.random.default_rng(seed + 1)
    while completed < permutation_resamples:
        size = min(chunk_size, permutation_resamples - completed)
        swaps = rng.binomial(pattern_counts, 0.5, size=(size, len(pattern_counts)))
        randomized_a = total_a + swaps @ delta
        randomized_b = total_b - swaps @ delta
        differences = f1_from_counts(randomized_a, average, selected) - f1_from_counts(randomized_b, average, selected)
        exceed += int(np.count_nonzero(np.abs(differences) >= abs(observed) - 1e-15))
        completed += size
    p_value = (exceed + 1) / (permutation_resamples + 1)
    return PairedResult(observed, float(low), float(high), float(p_value), n)
