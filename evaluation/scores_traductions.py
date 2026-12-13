# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Anakeyn – Pierre Rouarch
"""
Scores automatiques de plusieurs traducteurs sur un même texte de test, avec
sacrebleu (réglages par défaut : chrF à 6 caractères, β = 2 ; BLEU 13a,
lissage exp).

Fonctionne pour n'importe quel échantillon : il suffit d'une référence humaine
et des traductions de chaque outil, alignées ligne à ligne (même nombre de
lignes, même ordre). Utilisé pour Kontañ kaoz et pour ARBRES (Autogramm,
Kenstur).

    python3 evaluation/scores_traductions.py reference_fr.txt "RAG hybride=rag.tsv" \
        "Office public=office.txt" Grobol=grobol.txt Kellag=kellag.txt \
        Apertium=apertium.txt

Chaque fichier de traductions est soit un .txt (une traduction par ligne),
soit la fiche .tsv écrite par « rag_breton.py phrase … --sortie rag.tsv »
(colonne « Traduction proposée »). Le script s'arrête si un fichier n'a pas le
même nombre de lignes que la référence.

Pour chaque outil : chrF et BLEU sur le corpus, intervalle à 95 % par
rééchantillonnage (1 000 tirages), et part des traductions identiques à la
référence (après normalisation) : un taux élevé trahit des phrases apprises
par cœur à l'entraînement (contamination du test).

Option : --dialectes echantillon.tsv (en premier argument) ajoute le chrF de
chaque outil par groupe, d'après la colonne « dialecte » du fichier écrit par
echantillon_kenstur.py. N'importe quel .tsv avec une colonne « dialecte »,
une ligne par phrase, convient. Petits effectifs : à lire comme une tendance.

Prérequis : pip install sacrebleu
"""

import random
import re
import sys
import unicodedata

from sacrebleu.metrics import BLEU, CHRF

TIRAGES = 1000
GRAINE = 20261209


def lire(chemin):
    with open(chemin, encoding="utf-8") as f:
        if chemin.lower().endswith(".tsv"):
            entete = f.readline().rstrip("\n").split("\t")
            col = entete.index("Traduction proposée")
            lignes = [l.rstrip("\n").split("\t") for l in f if l.strip()]
            return [" ".join(l[col].split()) if len(l) > col else "" for l in lignes]
        return [" ".join(l.split()) for l in f.read().rstrip("\n").split("\n")]


def normaliser(t):
    t = unicodedata.normalize("NFC", t).lower().replace("’", "'")
    return " ".join(re.sub(r"[^\w' -]", " ", t).split())


def scores(hyp, ref):
    return (CHRF().corpus_score(hyp, [ref]).score,
            BLEU().corpus_score(hyp, [ref]).score)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    args = sys.argv[1:]
    dialectes = None
    if args and args[0] == "--dialectes":
        with open(args[1], encoding="utf-8") as f:
            entete = f.readline().rstrip("\n").split("\t")
            col = entete.index("dialecte")
            dialectes = [l.rstrip("\n").split("\t")[col] for l in f if l.strip()]
        args = args[2:]
    ref = lire(args[0])
    outils = {}
    for arg in args[1:]:
        nom, _, chemin = arg.partition("=")
        hyp = lire(chemin)
        if len(hyp) != len(ref):
            sys.exit(f"{nom} : {len(hyp)} lignes pour {len(ref)} références "
                     "(alignement perdu, à corriger avant tout score).")
        vides = sum(1 for h in hyp if not h)
        if vides:
            print(f"Attention : {nom} a {vides} traduction(s) vide(s).", file=sys.stderr)
        outils[nom] = hyp

    hasard = random.Random(GRAINE)
    tirages = [[hasard.randrange(len(ref)) for _ in ref] for _ in range(TIRAGES)]

    print(f"{len(ref)} phrases\n")
    print(f"{'Outil':<16}{'chrF':>7}  {'IC 95 %':<13}{'BLEU':>7}  {'IC 95 %':<13}{'Identiques':>11}")
    for nom, hyp in outils.items():
        chrf, bleu = scores(hyp, ref)
        dist_c, dist_b = [], []
        for idx in tirages:
            c, b = scores([hyp[i] for i in idx], [ref[i] for i in idx])
            dist_c.append(c)
            dist_b.append(b)
        dist_c.sort()
        dist_b.sort()
        bas, haut = int(0.025 * TIRAGES), int(0.975 * TIRAGES) - 1
        ident = sum(normaliser(h) == normaliser(r) for h, r in zip(hyp, ref)) / len(ref)
        ligne = (f"{nom:<16}{chrf:>7.1f}  [{dist_c[bas]:.1f} – {dist_c[haut]:.1f}]".ljust(36)
                 + f"{bleu:>7.1f}  [{dist_b[bas]:.1f} – {dist_b[haut]:.1f}]".ljust(23)
                 + f"{ident:>10.0%}")
        # virgule décimale dans les nombres seulement, pas dans le nom de l'outil
        print(f"{nom:<16}" + ligne[16:].replace(".", ",") if len(nom) <= 16
              else nom + " " + ligne[len(nom):].replace(".", ","))

    if dialectes:
        if len(dialectes) != len(ref):
            sys.exit("echantillon.tsv et la référence n'ont pas le même nombre de lignes.")
        groupes = sorted(set(dialectes), key=lambda g: -dialectes.count(g))
        print(f"\nchrF par groupe dialectal\n{'Outil':<16}"
              + "".join(f"{g[:12]:>13}" for g in groupes))
        print(" " * 16 + "".join(f"{'(' + str(dialectes.count(g)) + ')':>13}" for g in groupes))
        for nom, hyp in outils.items():
            cases = []
            for g in groupes:
                idx = [i for i, d in enumerate(dialectes) if d == g]
                c, _ = scores([hyp[i] for i in idx], [ref[i] for i in idx])
                cases.append(f"{c:>13.1f}".replace(".", ","))
            print(f"{nom:<16}" + "".join(cases))


if __name__ == "__main__":
    main()
