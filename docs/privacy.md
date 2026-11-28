# Privacy model, accounting assumptions and security limitations

## Gradient clipping and Gaussian perturbation
For each local epoch, the learner computes one gradient per record. Each gradient is clipped to L2 norm C. The clipped gradients are averaged and independent Gaussian noise with standard deviation sigma*C/n is added to the mean, where n is the local client sample count.

## RDP estimate
The displayed epsilon estimate composes the Gaussian mechanism over the configured number of local gradient steps. It uses replace-one-record sensitivity bounded by 2C/n, so the effective Gaussian noise multiplier for the mean is sigma/2. The implementation evaluates a finite set of Renyi orders and converts the composed RDP bound to (epsilon, delta)-DP.

The accountant intentionally does not claim privacy amplification from subsampling. It is a transparent, conservative research estimate for the simulator's stated assumptions. It is not an independently audited accountant, regulatory certification or substitute for an established implementation such as a carefully configured Opacus accountant. A rigorous deployment would need to validate the adjacency definition, sampling scheme, client participation, composition across releases, preprocessing, hyperparameter selection and all observable outputs.

## Secure aggregation demonstration
The pairwise-mask routine adds a random vector to one client's weighted update and subtracts the same vector from another client's update. The masks cancel in the aggregate. This verifies the arithmetic property only. Since all operations occur in one process, the code does not provide confidentiality against the coordinator, colluding participants, client dropout, malicious protocol messages or side channels. It is not cryptographic secure aggregation.

## Data handling
The application generates synthetic data in memory. It has no upload control and does not require external storage. Do not provide real personal or confidential organisational data.
