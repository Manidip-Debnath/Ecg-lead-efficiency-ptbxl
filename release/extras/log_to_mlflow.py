"""Log the saved result tables of the final run to MLflow (one MLflow run per model and lead set).
Usage: python extras/log_to_mlflow.py [--reports reports] [--uri sqlite:///mlflow.db]
Needs only `pip install mlflow`; no GPU, data or retraining."""
import argparse, pathlib
import pandas as pd, mlflow

ap = argparse.ArgumentParser()
ap.add_argument("--reports", default="reports")
ap.add_argument("--uri", default="sqlite:///mlflow.db")
a = ap.parse_args()
rep = pathlib.Path(a.reports)
mlflow.set_tracking_uri(a.uri)
mlflow.set_experiment("ptbxl-lead-efficiency")
df = pd.read_csv(rep / "results_lead_reduction.csv")
n = 0
for _, r in df.iterrows():
    with mlflow.start_run(run_name=f"{r['model']}|{int(r['leads'])} leads"):
        mlflow.log_params({"model": r["model"], "n_leads": int(r["leads"]), "dataset": "PTB-XL v1.0.3 100 Hz", "split": "folds 1-8/9/10"})
        mlflow.log_metrics({"test_macro_auroc": float(r["test_macro_auroc"]), "ci_low": float(r["ci_low"]), "ci_high": float(r["ci_high"])})
        n += 1
fm = pd.read_csv(rep / "final_metrics.csv")
for _, r in fm.iterrows():
    with mlflow.start_run(run_name=f"final|{r['model']}|{int(r['leads'])} leads|{r['which']}"):
        mlflow.log_params({"model": r["model"], "n_leads": int(r["leads"]), "which": r["which"]})
        mlflow.log_metrics({k: float(r[k]) for k in fm.columns if k not in ("leads", "which", "model") and pd.notna(r[k])})
        n += 1
print("logged", n, "runs to", a.uri)
