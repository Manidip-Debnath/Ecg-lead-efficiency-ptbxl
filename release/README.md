# Lead-efficient ECG classification on PTB-XL

How many leads does a model need? 12 / 6 / 3 / 2 / 1 leads, feature-based and deep models, patient-bootstrap statistics.

## Reproduce (one command)
```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute ECG_Lead_Efficiency_Notebook.ipynb
```
The notebook downloads PTB-XL if needed, fixes all seeds (configs/experiment.json) and writes every table and figure.

## Layout
`src/` library, `tests/` pytest, `configs/`, `models/` weights, `inference.py`, `reports/` figures and tables, `DATA_STATEMENT.md`.

## Tests
`pytest -q tests/test_pipeline.py` (runs in GitHub Actions on every push).

## Inference
`python inference.py --record path/to/00001_lr --leads 3`

Research code; not a medical device.


## Extra analyses (extras/)
`python extras/phase3_extras.py --data /path/to/ptb-xl-1.0.3 --out extras_out` runs, from the released weights, the AUPRC table for all models, per-class drops, subgroup AUROC at 12/3/1 leads, calibration and conformal sets at 1 and 12 leads, a three-seed single-lead sweep, greedy lead selection, lead-off and low-sampling-rate robustness, weight quantisation and CPU latency. `--selftest` runs a tiny synthetic check of the code paths.
`examples/sample_synthetic_record.npy` is a SYNTHETIC record so that `python inference.py --npy examples/sample_synthetic_record.npy --leads 1` runs without the dataset; its output is not a clinical result.
`MODEL_CARD.md` states intended use and limits.

`extras_out/results_log_extras_notebook.txt` is the log of the executed extras run on the lab GPU (RTX PRO 6000, Dec 4 2026); the full executed notebook is in `../notebooks/`.

## Experiment tracking (MLflow)
`mlflow.db` holds 50 logged runs (one per model and lead set, plus the final metrics). To recreate it from the saved tables: `pip install mlflow && python extras/log_to_mlflow.py`; browse with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
