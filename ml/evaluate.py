import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score

from features import construire

df = pd.read_csv("/tmp/test.csv")
modele = joblib.load("/tmp/modele.joblib")
proba = modele.predict_proba(construire(df))[:, 1]
pr_auc = average_precision_score(df["is_fraud"], proba)
pred = proba >= 0.5

print(f"PR-AUC    : {pr_auc:.4f}")
print(f"Précision : {precision_score(df['is_fraud'], pred, zero_division=0):.3f} (seuil 0,5)")
print(f"Rappel    : {recall_score(df['is_fraud'], pred, zero_division=0):.3f} (seuil 0,5)")
with open("/tmp/pr_auc.txt", "w") as f:
    f.write(f"{pr_auc:.4f}")
