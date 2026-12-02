# FEDERATE AI — Privacy-Preserving Collaborative Intelligence


> **Public access verified:** The live Streamlit application was opened successfully in an unauthenticated browser session on 2 December 2026.
A reproducible federated-learning research platform for studying collaborative model training across distributed clients without pooling their raw training records. The first release implements a lightweight NumPy-based federated simulator, FedAvg and FedProx optimisation, per-example gradient clipping with Gaussian noise, a transparent Gaussian RDP accounting estimate, and a pedagogical pairwise-mask aggregation demonstration.

> **Research demonstrator, not a production privacy system.** All data are synthetic. The secure-aggregation component illustrates pairwise mask cancellation in a single-process simulation; it is not cryptographic secure aggregation. The privacy accountant states its assumptions and does not replace an independently audited privacy implementation.

<p>
  <a href="https://federated-learning-privacy-platform-dcxr5s2xpj4utqybhvx7tw.streamlit.app/"><img src="https://img.shields.io/badge/Live%20App-Public%20Verified-16877F?style=flat-square&logo=streamlit&logoColor=white" alt="FEDERATE AI public Streamlit application"></a>
</p>

## Research question

How do data heterogeneity, federated optimisation, gradient perturbation and communication constraints affect predictive performance and privacy estimates in collaborative learning?

## Key capabilities

- Multiple simulated data-owning clients; raw client datasets remain local to the simulation.
- Federated Averaging (FedAvg) and FedProx.
- IID and Dirichlet-controlled label-skew client partitions.
- Record-level per-example gradient clipping and Gaussian perturbation.
- Gaussian Rényi Differential Privacy (RDP) accounting without subsampling amplification.
- Pairwise mask-cancellation demonstration for weighted update aggregation.
- Centralised benchmark, convergence history, client diagnostics and matched privacy–utility sweeps across Gaussian noise multipliers.
- Streamlit research workbench with CSV/JSON exports.
- Automated tests and GitHub Actions across supported Python versions.

## Architecture

```text
Synthetic population
      |
      v
Train / holdout split
      |
      v
Client partitioner (IID or label-skewed)
      |
      +-------------------+-------------------+
      |                   |                   |
   Client 01           Client 02           Client N
 local records        local records        local records
 local optimiser      local optimiser      local optimiser
 clipping + noise     clipping + noise     clipping + noise
      |                   |                   |
      +--------- weighted model updates -----+
                          |
                 Optional mask demo
                          |
                  FedAvg / FedProx
                          |
                  Global model
                          |
              Holdout evaluation + RDP
                          |
                 Streamlit workbench
```

## Run locally

Requires Python 3.11 or newer.

```bash
git clone https://github.com/trevorsixey-svg/federated-learning-privacy-platform.git
cd federated-learning-privacy-platform
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
streamlit run app.py
```

macOS / Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
streamlit run app.py
```

## Experiment controls

Change the client count, communication rounds, local epochs, partition heterogeneity, optimiser, clipping norm, noise multiplier and secure-aggregation demonstration. Compare federated results with a centralised reference model. Every run uses a fixed seed that can be changed for reproducibility checks.

## Privacy and security interpretation

The RDP calculation uses a Gaussian-mechanism composition bound with replace-one-record sensitivity for the mean of clipped per-example gradients. It deliberately does not claim privacy amplification from minibatch sampling. The estimate is a research diagnostic for the stated simulator assumptions, not a formal certification. The secure-aggregation demonstration only verifies algebraic cancellation of pairwise masks; it does not protect against a malicious server, colluding clients, dropout, or side-channel attacks.

See [privacy assumptions](docs/privacy.md), [methodology](docs/methodology.md), [architecture](docs/architecture.md), and [evaluation plan](docs/evaluation.md).

## Limitations and responsible use

This project uses a small synthetic binary-classification task and a NumPy logistic-regression learner to keep experiments reproducible on modest hardware. It does not implement a production Flower deployment, cryptographic secure aggregation, or a formally audited privacy accountant. No real personal, clinical, financial or organisational data should be uploaded. The platform is an educational and research prototype, not a compliance or security guarantee.

## License

MIT. See [LICENSE](LICENSE).


## Matched privacy–utility sweep

The Privacy–utility sweep workspace reruns the same synthetic dataset, client partition, optimiser, communication rounds, local epochs and random seed across selected Gaussian noise multipliers. It reports holdout accuracy, precision, recall, F1, ROC-AUC, Brier score and the simulator's epsilon estimate. A zero-noise run is included as the non-DP reference.

The sweep is a controlled sensitivity experiment, not a formal privacy certification. Epsilon estimates follow the stated Gaussian RDP assumptions and do not include subsampling amplification.


## Streamlit Community Cloud deployment

This repository includes a root-level `app.py` entry point and `requirements.txt`. Use the Deploy to Streamlit Cloud link above, select the `main` branch and `app.py` as the app entry point. The deployment uses synthetic demonstration data. Review the privacy and responsible-use notes before sharing the public URL.
