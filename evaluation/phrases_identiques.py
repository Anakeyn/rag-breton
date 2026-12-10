# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Anakeyn – Pierre Rouarch
"""
Liste, pour chaque outil, les traductions identiques mot pour mot à la
référence (après normalisation : minuscules, sans ponctuation), avec leur
nombre de mots.

Sert à juger si un outil a pu voir les phrases du test à l'entraînement :
des phrases identiques surtout courtes et banales peuvent tomber juste par
hasard ; des phrases longues, aux tournures inattendues, sont suspectes.

    python3 evaluation/phrases_identiques.py tests/Autogramm/kenstur_br.txt tests/Autogramm/kenstur_fr.txt \
        "Office public=tests/Autogramm/office.txt" Grobol=tests/Autogramm/grobol.txt \
        "RAG hybride=tests/Autogramm/rag.tsv"

Les fichiers de traductions sont des .txt (une traduction par ligne) ou la
fiche .tsv de rag_breton.py (colonne « Traduction proposée »).
Option : --min N pour ne lister que les phrases d'au moins N mots (défaut 1).
"""

import re
import sys
import unicodedata

LONGUE = 8          # seuil d'une phrase « longue » dans le résumé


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


def main():
    args = sys.argv[1:]
    mini = 1
    if "--min" in args:
        i = args.index("--min")
        mini = int(args[i + 1])
        del args[i:i + 2]
    if len(args) < 3:
        sys.exit(__doc__)
    br, ref = lire(args[0]), lire(args[1])
    if len(br) != len(ref):
        sys.exit("Le breton et la référence n'ont pas le même nombre de lignes.")
    norm_ref = [normaliser(r) for r in ref]
    mots_ref = [len(r.split()) for r in ref]

    identiques = {}
    for arg in args[2:]:
        nom, _, chemin = arg.partition("=")
        hyp = lire(chemin)
        if len(hyp) != len(ref):
            sys.exit(f"{nom} : {len(hyp)} lignes pour {len(ref)} références.")
        identiques[nom] = {i for i, h in enumerate(hyp) if normaliser(h) == norm_ref[i]}

    moy = sum(mots_ref) / len(ref)
    print(f"{len(ref)} phrases ; la référence compte {moy:.1f} mots en moyenne, "
          f"{sum(m >= LONGUE for m in mots_ref)} phrases de {LONGUE} mots ou plus.\n".replace(".", ",", 1))

    print(f"{'Outil':<16}{'Identiques':>11}{'Mots (moy.)':>13}{f'{LONGUE} mots ou +':>14}")
    for nom, ids in identiques.items():
        m = [mots_ref[i] for i in ids]
        moyenne = f"{sum(m) / len(m):.1f}".replace(".", ",") if m else "—"
        print(f"{nom:<16}{len(ids):>11}{moyenne:>13}{sum(x >= LONGUE for x in m):>14}")

    noms = list(identiques)
    if len(noms) > 1:
        print("\nPhrases identiques en commun :")
        for a in range(len(noms)):
            for b in range(a + 1, len(noms)):
                commun = identiques[noms[a]] & identiques[noms[b]]
                print(f"  {noms[a]} et {noms[b]} : {len(commun)}")

    for nom, ids in identiques.items():
        liste = sorted((i for i in ids if mots_ref[i] >= mini), key=lambda i: -mots_ref[i])
        print(f"\n=== {nom} : {len(liste)} phrases identiques"
              + (f" d'au moins {mini} mots" if mini > 1 else "") + ", des plus longues aux plus courtes")
        for i in liste:
            autres = [n for n in noms if n != nom and i in identiques[n]]
            aussi = f"   (aussi : {', '.join(autres)})" if autres else ""
            print(f"{i + 1:>4}  {mots_ref[i]:>2} mots  {br[i]}\n"
                  f"                {ref[i]}{aussi}")


if __name__ == "__main__":
    main()
