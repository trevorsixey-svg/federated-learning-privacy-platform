# System architecture

FEDERATE AI separates synthetic data generation, client partitioning, local optimisation, update aggregation, evaluation and the user interface.

- **Data generator:** creates a deterministic binary-classification benchmark. No personal data are included.
- **Client partitioner:** distributes training records using class-conditional Dirichlet proportions to model label heterogeneity.
- **Local trainer:** runs logistic-regression gradient updates on each client's local partition.
- **Privacy mechanism:** clips per-example gradients and adds Gaussian noise to the client mean gradient when enabled.
- **Coordinator:** aggregates sample-count-weighted client model deltas using FedAvg or FedProx local objectives.
- **Mask demonstration:** applies pairwise additive masks whose sum cancels. This is an algebraic teaching example, not cryptographic secure aggregation.
- **Evaluation:** reports held-out classification metrics and a centralised reference trained for a comparable number of gradient epochs.
- **Streamlit workbench:** exposes experiment controls, convergence charts, client diagnostics and exports.

The NumPy logistic learner keeps compute and dependency requirements low for CPU-only development and hosted demonstrations. Module boundaries allow a future Flower transport adapter or PyTorch model without coupling the dashboard to a particular distributed runtime.
