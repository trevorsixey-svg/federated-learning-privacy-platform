"""End-to-end federated learning experiments."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from federated_ai.aggregation import pairwise_masked_average, weighted_average
from federated_ai.data import client_profile, dirichlet_partition, generate_dataset
from federated_ai.metrics import evaluate_model
from federated_ai.model import local_train
from federated_ai.privacy import privacy_summary

def run_experiment(
    n_samples: int = 2400, n_clients: int = 6, rounds: int = 12,
    local_epochs: int = 2, alpha: float = 0.4, algorithm: str = "FedAvg",
    dp_enabled: bool = False, noise_multiplier: float = 1.5,
    clip_norm: float = 1.0, secure_aggregation: bool = True, seed: int = 42,
) -> dict:
    if algorithm not in {"FedAvg", "FedProx"}:
        raise ValueError("algorithm must be FedAvg or FedProx")
    if rounds < 1 or local_epochs < 1:
        raise ValueError("rounds and local_epochs must be positive")
    start = time.perf_counter()
    x_train, y_train, x_test, y_test = generate_dataset(n_samples, 10, seed)
    clients = dirichlet_partition(x_train, y_train, n_clients, alpha, seed + 1)
    profile = client_profile(clients)
    theta = np.zeros(x_train.shape[1] + 1, dtype=float)
    learning_rate = 0.16
    proximal_mu = 0.08 if algorithm == "FedProx" else 0.0
    rng = np.random.default_rng(seed + 100)
    history = []
    for round_index in range(1, rounds + 1):
        updates, counts = [], []
        for client_x, client_y in clients:
            local_theta = local_train(
                client_x, client_y, theta, local_epochs, learning_rate, rng,
                clip_norm=clip_norm, noise_multiplier=noise_multiplier if dp_enabled else 0.0,
                proximal_mu=proximal_mu,
            )
            updates.append(local_theta - theta)
            counts.append(len(client_y))
        aggregate = (
            pairwise_masked_average(updates, counts, seed + round_index)
            if secure_aggregation else weighted_average(updates, counts)
        )
        theta = theta + aggregate
        history.append({"round": round_index, **evaluate_model(x_test, y_test, theta)})
    central_theta = local_train(
        x_train, y_train, np.zeros_like(theta), rounds * local_epochs,
        learning_rate, np.random.default_rng(seed + 200),
    )
    federated_metrics = evaluate_model(x_test, y_test, theta)
    central_metrics = evaluate_model(x_test, y_test, central_theta)
    privacy = privacy_summary(dp_enabled, noise_multiplier, clip_norm, rounds, local_epochs)
    comparison = pd.DataFrame([
        {"approach": algorithm, **federated_metrics},
        {"approach": "Centralised reference", **central_metrics},
    ])
    history_frame = pd.DataFrame(history)
    summary = {
        "seed": seed, "n_samples": n_samples, "train_records": len(x_train),
        "test_records": len(x_test), "n_clients": n_clients, "rounds": rounds,
        "local_epochs": local_epochs, "partition_alpha": alpha,
        "partition_type": "Dirichlet label-skew" if alpha < 5 else "Near-IID Dirichlet",
        "algorithm": algorithm, "secure_aggregation_demo": secure_aggregation,
        "federated_metrics": federated_metrics, "centralised_metrics": central_metrics,
        "privacy": privacy, "runtime_seconds": time.perf_counter() - start,
        "interpretation": "Synthetic benchmark results are experimental outputs, not evidence of performance on real organisations or populations.",
    }
    return {
        "history": history_frame, "client_profile": profile, "comparison": comparison,
        "summary": summary, "federated_theta": theta, "central_theta": central_theta,
    }
