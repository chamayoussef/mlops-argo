"""Crée un échantillon de fraudTrain.csv (environ 150 000 lignes).

- garde la proportion réelle de fraudes
- garde l'ordre chronologique
- retire les données personnelles (noms, adresse, numéro de carte)
Aucune bibliothèque à installer.
"""
import csv
import random

SOURCE = "data/fraudTrain.csv"
SORTIE = "data/fraud_sample.csv"
TAILLE = 150_000
COLONNES = [
    "trans_date_trans_time", "unix_time", "category", "amt", "gender",
    "state", "lat", "long", "city_pop", "dob", "merch_lat", "merch_long",
    "is_fraud",
]


def lire():
    with open(SOURCE, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


# Passe 1 : compter les lignes de chaque classe
total = {"0": 0, "1": 0}
for ligne in lire():
    total[ligne["is_fraud"]] += 1
n = sum(total.values())
ratio = min(1.0, TAILLE / n)

# Choisir au hasard (graine fixe) les lignes gardées dans chaque classe
rng = random.Random(42)
gardes = {c: set(rng.sample(range(t), round(t * ratio))) for c, t in total.items()}

# Passe 2 : écrire les lignes choisies, dans l'ordre du fichier
vu = {"0": 0, "1": 0}
ecrites = fraudes = 0
with open(SORTIE, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=COLONNES, extrasaction="ignore")
    w.writeheader()
    for ligne in lire():
        c = ligne["is_fraud"]
        if vu[c] in gardes[c]:
            w.writerow(ligne)
            ecrites += 1
            fraudes += c == "1"
        vu[c] += 1

print(f"Fichier source : {n} lignes, {100 * total['1'] / n:.2f} % de fraudes")
print(f"Échantillon    : {ecrites} lignes, {100 * fraudes / ecrites:.2f} % de fraudes")
print(f"Écrit dans {SORTIE}")
