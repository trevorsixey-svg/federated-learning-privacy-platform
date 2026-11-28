"""Differential-privacy mechanism and explicit Gaussian RDP estimate."""
from __future__ import annotations

import math

import numpy as np

def gaussian_rdp_epsilon(noise_multiplier: float, steps: int, delta: float = 1e-5) -> float:
    """Estimate epsilon by composing Gaussian RDP without sampling amplification.

    The mean of gradients clipped to C has replace-one-record sensitivity <= 2C/n.
    Noise standard deviation is noise_multiplier*C/n, giving effective Gaussian
    multiplier noise_multiplier/2 under this adjacency convention. This is a
    transparent simulator estimate, not an audited privacy accountant.
    """
    if steps < 0:
        raise ValueError("steps cannot be negative")
    if not 0 < delta < 1:
        raise ValueError("delta must be between zero and one")
    if steps == 0:
        return 0.0
    if noise_multiplier <= 0:
        return math.inf
    effective_sigma = noise_multiplier / 2.0
    orders = np.asarray([1.25, 1.5, 2, 3, 4, 5, 8, 10, 16, 20, 32, 48, 64, 96, 128, 192, 256], dtype=float)
    rdp = steps * orders / (2.0 * effective_sigma**2)
    epsilon = rdp + math.log(1.0 / delta) / (orders - 1.0)
    return float(np.min(epsilon))

def privacy_summary(enabled: bool, noise_multiplier: float, clip_norm: float, rounds: int, local_epochs: int, delta: float = 1e-5) -> dict:
    steps = rounds * local_epochs
    epsilon = gaussian_rdp_epsilon(noise_multiplier, steps, delta) if enabled else None
    return {
        "enabled": enabled,
        "noise_multiplier": noise_multiplier if enabled else 0.0,
        "clip_norm": clip_norm if enabled else None,
        "delta": delta if enabled else None,
        "composed_steps": steps if enabled else 0,
        "epsilon_estimate": epsilon,
        "accounting_method": "Gaussian RDP composition; no sampling amplification; replace-one adjacency" if enabled else "Not applied",
        "interpretation": "Conservative simulator estimate under documented assumptions; not a formal audit." if enabled else "No differential-privacy noise was applied.",
    }
