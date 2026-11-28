"""Deterministic synthetic data generation and client partitioning."""
from __future__ import annotations

import numpy as np
import pandas as pd

def generate_dataset(n_samples: int = 2400, n_features: int = 10, seed: int = 42):
    """Create a synthetic binary classification task with no real-person data."""
    if n_samples < 200:
        raise ValueError("n_samples must be at least 200")
    if n_features < 2:
        raise ValueError("n_features must be at least 2")
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, size=(n_samples, n_features))
    coefficients = rng.normal(0, 0.65, size=n_features)
    linear = x @ coefficients + 0.35 * x[:, 0] * x[:, 1]
    probability = 1.0 / (1.0 + np.exp(-np.clip(linear, -20, 20)))
    y = rng.binomial(1, probability).astype(np.int64)
    permutation = rng.permutation(n_samples)
    split = int(n_samples * 0.8)
    train_idx, test_idx = permutation[:split], permutation[split:]
    return x[train_idx], y[train_idx], x[test_idx], y[test_idx]

def dirichlet_partition(x: np.ndarray, y: np.ndarray, n_clients: int, alpha: float = 0.5, seed: int = 42):
    """Partition records across clients using class-conditional Dirichlet proportions."""
    if n_clients < 2:
        raise ValueError("n_clients must be at least 2")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if len(x) != len(y) or len(y) < n_clients:
        raise ValueError("Feature and label arrays must align and contain enough records")
    rng = np.random.default_rng(seed)
    client_indices: list[list[int]] = [[] for _ in range(n_clients)]
    for label in np.unique(y):
        label_indices = np.flatnonzero(y == label)
        rng.shuffle(label_indices)
        proportions = rng.dirichlet(np.full(n_clients, alpha))
        boundaries = (np.cumsum(proportions)[:-1] * len(label_indices)).astype(int)
        for client, chunk in enumerate(np.split(label_indices, boundaries)):
            client_indices[client].extend(chunk.tolist())
    if any(len(indices) == 0 for indices in client_indices):
        shuffled = rng.permutation(len(y))
        client_indices = [part.tolist() for part in np.array_split(shuffled, n_clients)]
    clients = []
    for indices in client_indices:
        selected = np.asarray(indices, dtype=int)
        rng.shuffle(selected)
        clients.append((x[selected], y[selected]))
    return clients

def client_profile(clients: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Return aggregate client diagnostics without exposing individual records."""
    rows = []
    for client_id, (_, labels) in enumerate(clients, start=1):
        rows.append({
            "client": f"Client {client_id:02d}",
            "records": int(len(labels)),
            "positive_rate": float(np.mean(labels)) if len(labels) else 0.0,
            "negative_records": int(np.sum(labels == 0)),
            "positive_records": int(np.sum(labels == 1)),
        })
    return pd.DataFrame(rows)
