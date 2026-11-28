# Evaluation plan

The dashboard provides an initial deterministic benchmark. A stronger study should repeat each configuration over multiple random seeds and report distributions rather than relying on one run.

1. **Heterogeneity sweep:** compare Dirichlet alpha values 0.1, 0.2, 0.4, 1.0 and 5.0.
2. **Client scale:** compare 3, 5, 8 and 10 clients.
3. **Optimiser comparison:** FedAvg versus FedProx under the same data partitions.
4. **Privacy–utility sweep:** vary the Gaussian noise multiplier and compare epsilon estimates with predictive metrics.
5. **Communication efficiency:** record rounds to a chosen validation target and total communicated parameter counts.
6. **Aggregation demonstration:** compare plain weighted averaging with pairwise mask cancellation and assert numerical equivalence.
7. **Centralised reference:** compare final test metrics with a pooled-data baseline.

Report mean, standard deviation and confidence intervals across repeated seeds. Record hardware, package versions, configuration and runtime. Do not present proposed experiments as completed results. The synthetic benchmark cannot establish generalisation to real organisations or populations.
