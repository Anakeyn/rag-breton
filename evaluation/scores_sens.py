# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Anakeyn – Pierre Rouarch
"""
Scores « de sens » de plusieurs traducteurs sur un même texte de test, en
complément de chrF et BLEU (scores_traductions.py), qui ne comparent que des
lettres et des mots.

    python3 evaluation/scores_sens.py reference_fr.txt --source texte_br.txt \
        "RAG hybride=rag.tsv" "Office public=office.txt" Grobol=grobol.txt \
        Kellag=kellag.txt Apertium=apertium.txt

Mêmes fichiers que scores_traductions.py : une référence humaine et les
traductions de chaque outil, alignées ligne à ligne (.txt, ou fiche .tsv de
rag_breton.py avec sa colonne « Traduction proposée »).

Deux mesures, sur 100 :

- COMET (modèle Unbabel/wmt22-comet-da) : un réseau de neurones entraîné à
  imiter des notes humaines de qualité. Il lit la phrase bretonne (--source),
  la traduction et la référence. Premier lancement : téléchargement d'environ
  2,3 Go depuis Hugging Face.
- Cosinus bge-m3 : la traduction et la référence sont changées en vecteurs par
  bge-m3 (servi par LM Studio, comme pour la recherche par le sens de
  rag_breton.py), puis on mesure le cosinus de l'angle entre les deux. Deux
  phrases qui disent la même chose avec d'autres mots restent proches.
  Attention : deux phrases françaises quelconques ont déjà un cosinus assez
  élevé ; ce sont les écarts entre outils qui comptent, pas la valeur seule.

Pour chaque mesure : moyenne des phrases et intervalle à 95 % par
rééchantillonnage (1 000 tirages, mêmes tirages que scores_traductions.py).

Options : --sans-comet, --sans-cosinus, --lmstudio URL (défaut
http://localhost:1234/v1), --modele-embedding NOM.

Installation (environnement à part, COMET demande Python 3.12 et numpy 1) :
    uv venv --python 3.12 ~/venv-comet && source ~/venv-comet/bin/activate
    uv pip install torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install unbabel-comet requests "setuptools<81"
Pour le cosinus : LM Studio démarré, bge-m3 chargé (lms load bge-m3).
"""

import argparse
import math
import random
import sys

TIRAGES = 1000
GRAINE = 20261209
MODELE_COMET = "Unbabel/wmt22-comet-da"


def lire(chemin):
    with open(chemin, encoding="utf-8") as f:
        if chemin.lower().endswith(".tsv"):
            entete = f.readline().rstrip("\n").split("\t")
            col = entete.index("Traduction proposée")
            lignes = [l.rstrip("\n").split("\t") for l in f if l.strip()]
            return [" ".join(l[col].split()) if len(l) > col else "" for l in lignes]
        return [" ".join(l.split()) for l in f.read().rstrip("\n").split("\n")]


def intervalle(valeurs, tirages):
    moyennes = sorted(sum(valeurs[i] for i in idx) / len(idx) for idx in tirages)
    return moyennes[int(0.025 * TIRAGES)], moyennes[int(0.975 * TIRAGES) - 1]


# --- Cosinus bge-m3 -------------------------------------------------------

def vecteurs(textes, args):
    import requests
    resultat = []
    for debut in range(0, len(textes), 32):
        lot = [t or "(vide)" for t in textes[debut:debut + 32]]
        r = requests.post(f"{args.lmstudio}/embeddings",
                          json={"model": args.modele_embedding, "input": lot},
                          timeout=600)
        r.raise_for_status()
        donnees = sorted(r.json()["data"], key=lambda d: d["index"])
        for d in donnees:
            v = d["embedding"]
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            resultat.append([x / n for x in v])
    return resultat


def cosinus(hyp, vref, args):
    vhyp = vecteurs(hyp, args)
    return [100 * sum(a * b for a, b in zip(h, r)) for h, r in zip(vhyp, vref)]


# --- COMET ----------------------------------------------------------------

def charger_comet():
    import warnings
    warnings.filterwarnings("ignore")
    from comet import download_model, load_from_checkpoint
    print(f"Chargement de {MODELE_COMET}…", file=sys.stderr)
    return load_from_checkpoint(download_model(MODELE_COMET))


def comet(modele, src, hyp, ref):
    donnees = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(src, hyp, ref)]
    sortie = modele.predict(donnees, batch_size=16, gpus=0, progress_bar=True)
    return [100 * s for s in sortie.scores]


# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference")
    p.add_argument("outils", nargs="+", help='"Nom=fichier"')
    p.add_argument("--source", help="texte breton, une phrase par ligne (nécessaire pour COMET)")
    p.add_argument("--sans-comet", action="store_true")
    p.add_argument("--sans-cosinus", action="store_true")
    p.add_argument("--lmstudio", default="http://localhost:1234/v1")
    p.add_argument("--modele-embedding", default="lm-kit/text-embedding-bge-m3")
    args = p.parse_args()

    if not args.sans_comet and not args.source:
        sys.exit("COMET a besoin du texte breton : ajoutez --source texte_br.txt "
                 "(ou --sans-comet).")

    ref = lire(args.reference)
    src = lire(args.source) if args.source else None
    if src is not None and len(src) != len(ref):
        sys.exit(f"Source : {len(src)} lignes pour {len(ref)} références.")
    outils = {}
    for arg in args.outils:
        nom, _, chemin = arg.partition("=")
        hyp = lire(chemin)
        if len(hyp) != len(ref):
            sys.exit(f"{nom} : {len(hyp)} lignes pour {len(ref)} références "
                     "(alignement perdu, à corriger avant tout score).")
        outils[nom] = hyp

    hasard = random.Random(GRAINE)
    tirages = [[hasard.randrange(len(ref)) for _ in ref] for _ in range(TIRAGES)]

    resultats = {nom: {} for nom in outils}
    if not args.sans_cosinus:
        print("Cosinus bge-m3…", file=sys.stderr)
        vref = vecteurs(ref, args)
        for nom, hyp in outils.items():
            resultats[nom]["Cosinus bge-m3"] = cosinus(hyp, vref, args)
    if not args.sans_comet:
        modele = charger_comet()
        for nom, hyp in outils.items():
            print(f"COMET : {nom}", file=sys.stderr)
            resultats[nom]["COMET"] = comet(modele, src, hyp, ref)

    mesures = [m for m in ("COMET", "Cosinus bge-m3") if m in next(iter(resultats.values()))]
    print(f"\n{len(ref)} phrases\n")
    print(f"{'Outil':<16}" + "".join(f"{m:>14}  {'IC 95 %':<15}" for m in mesures))
    for nom, valeurs in resultats.items():
        cases = []
        for m in mesures:
            v = valeurs[m]
            bas, haut = intervalle(v, tirages)
            cases.append(f"{sum(v) / len(v):>14.1f}  [{bas:.1f} – {haut:.1f}]".ljust(31))
        nom_aff = f"{nom:<16}" if len(nom) <= 16 else nom + " "
        print(nom_aff + "".join(cases).replace(".", ","))


if __name__ == "__main__":
    main()
