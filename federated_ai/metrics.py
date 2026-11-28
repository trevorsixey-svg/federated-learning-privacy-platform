"""Evaluation metrics for the binary classification benchmark."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

from federated_ai.model import predict_proba

def evaluate_model(x: np.ndarray, y: np.ndarray, theta: np.ndarray) -> dict[str, float]:
    probability = predict_proba(x, theta)
    prediction = (probability >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "log_loss": float(-np.mean(y * np.log(np.clip(probability, 1e-9, 1.0)) + (1 - y) * np.log(np.clip(1 - probability, 1e-9, 1.0)))),
    }
