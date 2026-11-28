"""Federated update aggregation and a pedagogical pairwise-mask demonstration."""
from __future__ import annotations

import numpy as np

def weighted_average(updates: list[np.ndarray], sample_counts: list[int]) -> np.ndarray:
    if not updates or len(updates) != len(sample_counts):
        raise ValueError("Updates and sample counts must be non-empty and aligned")
    if any(count <= 0 for count in sample_counts):
        raise ValueError("Every client sample count must be positive")
    total = float(sum(sample_counts))
    return sum(update * count for update, count in zip(updates, sample_counts, strict=True)) / total

def pairwise_masked_average(updates: list[np.ndarray], sample_counts: list[int], seed: int = 42) -> np.ndarray:
    """Demonstrate pairwise mask cancellation before weighted aggregation.

    This single-process arithmetic demonstration is NOT cryptographic secure
    aggregation: the simulator can observe the masks and has no adversary model.
    """
    if not updates or len(updates) != len(sample_counts):
        raise ValueError("Updates and sample counts must be non-empty and aligned")
    if any(count <= 0 for count in sample_counts):
        raise ValueError("Every client sample count must be positive")
    weighted = [update * count for update, count in zip(updates, sample_counts, strict=True)]
    masked = [item.copy() for item in weighted]
    rng = np.random.default_rng(seed)
    for left in range(len(masked)):
        for right in range(left + 1, len(masked)):
            mask = rng.normal(0.0, 10.0, size=masked[left].shape)
            masked[left] += mask
            masked[right] -= mask
    return sum(masked) / float(sum(sample_counts))
