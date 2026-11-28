"""Small NumPy logistic model and local optimisation routines."""
from __future__ import annotations

import numpy as np

def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -35.0, 35.0)))

def predict_proba(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return sigmoid(x @ theta[:-1] + theta[-1])

def local_train(
    x: np.ndarray, y: np.ndarray, initial_theta: np.ndarray, epochs: int,
    learning_rate: float, rng: np.random.Generator, clip_norm: float = 1.0,
    noise_multiplier: float = 0.0, proximal_mu: float = 0.0,
) -> np.ndarray:
    """Train locally with optional per-example clipping and Gaussian gradient noise."""
    if len(x) == 0:
        raise ValueError("A client cannot train on an empty partition")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    theta = initial_theta.astype(float, copy=True)
    design = np.column_stack((x, np.ones(len(x))))
    n_records = len(y)
    for _ in range(epochs):
        probability = sigmoid(design @ theta)
        per_example = (probability - y)[:, None] * design
        if noise_multiplier > 0:
            norms = np.linalg.norm(per_example, axis=1)
            scales = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-12))
            gradient = np.mean(per_example * scales[:, None], axis=0)
            gradient += rng.normal(0.0, noise_multiplier * clip_norm / n_records, size=gradient.shape)
        else:
            gradient = np.mean(per_example, axis=0)
        if proximal_mu > 0:
            gradient += proximal_mu * (theta - initial_theta)
        theta -= learning_rate * gradient
    return theta
