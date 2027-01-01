import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from features import CATEGORIES, construire

df = pd.read_csv("/tmp/train.csv")
encodeur = ColumnTransformer(
    [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORIES)],
    remainder="passthrough",
)
modele = Pipeline([
    ("encodeur", encodeur),
    ("lgbm", LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                            min_child_samples=100, reg_lambda=1.0,
                            random_state=42, n_jobs=2, verbose=-1)),
])
modele.fit(construire(df), df["is_fraud"])
joblib.dump(modele, "/tmp/modele.joblib")
print(f"Modèle entraîné sur {len(df)} transactions ({df['is_fraud'].sum()} fraudes)")
