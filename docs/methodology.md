# Experimental methodology

## Benchmark
A seeded synthetic binary-classification dataset is generated from normally distributed features and a logistic latent response with a small interaction term. The data are split into training and held-out test partitions before client partitioning.

## Client heterogeneity
Training records are allocated by class-conditional Dirichlet sampling. Lower concentration values create stronger label skew across clients; larger values approach more balanced class proportions. Client records remain in separate arrays throughout local training.

## Federated optimisation
Each communication round initialises every participating client from the current global parameter vector. Clients perform local gradient updates and return model deltas. The coordinator combines deltas using client sample counts. FedProx adds a proximal penalty relative to the round's global parameter vector.

## Privacy mechanism
When enabled, each per-example logistic gradient is clipped to an L2 norm bound before averaging. Gaussian noise is added to the mean gradient. The privacy module computes a Gaussian RDP composition estimate using replace-one-record sensitivity and no sampling amplification. See privacy.md for assumptions and limitations.

## Evaluation
The global model is evaluated on a held-out test set after every communication round. A centralised reference model is trained on the pooled synthetic training set for a comparable number of full-batch gradient epochs. Metrics include accuracy, precision, recall, F1, ROC-AUC, average precision, Brier score and log loss. These results are synthetic simulation outputs and are not claims about real-world deployments.
