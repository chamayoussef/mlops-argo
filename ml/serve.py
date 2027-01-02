"""API de scoring : charge la version du modèle indiquée par MODEL_VERSION."""
import csv
import io
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mlflow
import pandas as pd

from features import construire  # même calcul qu'à l'entraînement

VERSION = os.environ["MODEL_VERSION"]
SEUIL = float(os.environ.get("SEUIL_DECISION", "0.5"))
modele = mlflow.sklearn.load_model(f"models:/fraude/{VERSION}")


class Api(BaseHTTPRequestHandler):
    def repondre(self, code, corps):
        donnees = json.dumps(corps).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(donnees)))
        self.end_headers()
        self.wfile.write(donnees)

    def do_GET(self):
        self.repondre(200, {"statut": "ok", "version": VERSION})

    def do_POST(self):
        if self.path != "/predire":
            return self.repondre(404, {"erreur": "route inconnue"})
        try:
            tx = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            tx.pop("is_fraud", None)
            # Passage par le CSV : mêmes types de colonnes qu'à l'entraînement
            tampon = io.StringIO()
            w = csv.DictWriter(tampon, fieldnames=list(tx))
            w.writeheader()
            w.writerow(tx)
            tampon.seek(0)
            proba = float(modele.predict_proba(construire(pd.read_csv(tampon)))[0, 1])
        except Exception as e:
            print("Erreur :", repr(e), flush=True)
            return self.repondre(400, {"erreur": repr(e)})
        self.repondre(200, {"fraude": proba >= SEUIL, "probabilite": round(proba, 4),
                            "version": VERSION})


print(f"Modèle fraude v{VERSION} chargé, API sur le port 8000", flush=True)
ThreadingHTTPServer(("0.0.0.0", 8000), Api).serve_forever()
