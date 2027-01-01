"""Enregistre le modèle accepté dans MLflow et crée une nouvelle version."""
import sys

import joblib
import mlflow
from mlflow import MlflowClient

pr_auc, workflow = float(sys.argv[1]), sys.argv[2]
modele = joblib.load("/tmp/modele.joblib")

mlflow.set_experiment("fraude")
with mlflow.start_run(run_name=workflow):
    mlflow.log_params({k: v for k, v in modele.named_steps["lgbm"].get_params().items()
                       if k in ("n_estimators", "learning_rate", "num_leaves", "min_child_samples")})
    mlflow.log_metric("pr_auc", pr_auc)
    info = mlflow.sklearn.log_model(
        modele,
        name="modele",
        registered_model_name="fraude",
        serialization_format="cloudpickle",
        code_paths=["/app/features.py"],
    )

version = info.registered_model_version
MlflowClient().set_registered_model_alias("fraude", "candidat", version)
print(f"Modèle 'fraude' version {version} enregistré (PR-AUC = {pr_auc:.4f}, alias 'candidat')")
