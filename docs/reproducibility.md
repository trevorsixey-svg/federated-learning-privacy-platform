# Reproducibility

- Default seed: 42.
- Synthetic data and client partitions use NumPy's default_rng.
- All model and partition parameters are exposed in the dashboard or simulation API.
- The same configuration and seed reproduce the same partitions and model outputs.
- Runtime measurements vary by host and should not be compared without recording hardware and environment.
- GitHub Actions tests Python 3.11, 3.12 and 3.13.
