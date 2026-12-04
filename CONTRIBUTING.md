# Contributing

## Development process

1. Open an issue describing the research, privacy or engineering change.
2. Create a focused branch.
3. Add or update tests for aggregation, client sampling, clipping, noise, accounting or metric behaviour.
4. Update methodology and evaluation documentation when assumptions change.
5. Submit a pull request describing the threat model, privacy assumptions, validation and limitations.

## Local validation

From the repository root:

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
ruff check .
```

## Privacy and data requirements

- Use synthetic or appropriately licensed public datasets.
- Never commit personal, confidential or employer-owned training records.
- Preserve explicit labels for simulated privacy mechanisms and assumptions.
- Do not describe pairwise mask demonstrations as cryptographic secure aggregation.
- Do not claim a privacy guarantee beyond the implemented accountant, threat model and documented assumptions.
- Add tests when changing clipping, noise, aggregation or privacy-accounting logic.

Pull requests should include reproducibility details and explain any change to privacy assumptions.
