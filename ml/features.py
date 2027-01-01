"""Variables du modèle : une seule définition, utilisée partout."""
import numpy as np
import pandas as pd

CATEGORIES = ["category", "gender", "state"]


def construire(df):
    date = pd.to_datetime(df["trans_date_trans_time"])
    naissance = pd.to_datetime(df["dob"])
    x = df[["amt", "city_pop", *CATEGORIES]].copy()
    x["heure"] = date.dt.hour
    x["jour"] = date.dt.dayofweek
    x["age"] = (date - naissance).dt.days // 365
    # distance approximative (km) entre le domicile et le commerçant
    dlat = df["merch_lat"] - df["lat"]
    dlon = (df["merch_long"] - df["long"]) * np.cos(np.radians(df["lat"]))
    x["distance"] = 111 * np.sqrt(dlat**2 + dlon**2)
    return x
