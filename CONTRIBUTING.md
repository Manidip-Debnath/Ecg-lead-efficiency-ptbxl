# Contributing

Issues and pull requests are welcome.

1. Fork, then `make setup`.
2. Change code in `notebooks/ecglib.py`; add or adjust tests in `notebooks/ecg_tests.py`.
3. `make test` and `make lint` must pass. Results CSV files in `results/` drive the figures (`make figures`).
4. Open a pull request that says what changed and which result it affects.

The dataset (PTB-XL) is not stored here; see `data/README.md`.
