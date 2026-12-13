# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Anakeyn – Pierre Rouarch
"""
Remet une fiche du RAG dans l'alignement ligne à ligne du texte source.

En mode --par-lots ou --une-par-une, « rag_breton.py phrase » découpe les
lignes qui contiennent plusieurs phrases : la fiche .tsv compte alors plus de
lignes que le texte. Ce script recolle les morceaux : pour chaque ligne du
texte breton, il réunit les traductions des phrases qui en viennent.

    python3 evaluation/realigner_fiche.py source_br.txt fiche.tsv sortie.txt

Repérage : une nouvelle ligne du texte commence à la phrase de la fiche dont
le début (les 12 premières lettres) est celui de la ligne suivante du texte.
Le script s'arrête si l'alignement échoue.
"""

import re
import sys
import unicodedata

N = 12


def lettres(t):
    t = unicodedata.normalize("NFC", t).lower().replace("’", "'")
    return re.sub(r"[^\w]|_", "", t)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    source, fiche, sortie = sys.argv[1:]
    with open(source, encoding="utf-8") as f:
        lignes = [l.strip() for l in f if l.strip()]
    with open(fiche, encoding="utf-8") as f:
        entete = f.readline().rstrip("\n").split("\t")
        c_br, c_fr = entete.index("Breton"), entete.index("Traduction proposée")
        rangs = [l.rstrip("\n").split("\t") for l in f if l.strip()]
    rangs = [(r[c_br] if len(r) > c_br else "", r[c_fr] if len(r) > c_fr else "")
             for r in rangs]

    debuts = [lettres(l)[:N] for l in lignes]
    traductions = [[] for _ in lignes]
    i = 0
    for br, fr in rangs:
        debut = lettres(br)[:N]
        # passe à la ligne suivante si cette phrase en est le début
        if traductions[i] and i + 1 < len(lignes) and debut == debuts[i + 1]:
            i += 1
        elif traductions[i] and i + 1 < len(lignes) and debuts[i + 1].startswith(debut) and debut:
            i += 1
        traductions[i].append(" ".join(fr.split()))

    vides = [k + 1 for k, t in enumerate(traductions) if not t]
    if i != len(lignes) - 1 or vides:
        sys.exit(f"Alignement impossible : arrivé à la ligne {i + 1} sur {len(lignes)}"
                 + (f", lignes sans traduction : {vides[:10]}" if vides else "")
                 + ". Vérifiez que la fiche vient bien de ce texte.")
    with open(sortie, "w", encoding="utf-8") as f:
        f.write("\n".join(" ".join(t) for t in traductions) + "\n")
    recollees = sum(len(t) > 1 for t in traductions)
    print(f"{len(rangs)} phrases de la fiche → {len(lignes)} lignes "
          f"({recollees} lignes recollées) → {sortie}")


if __name__ == "__main__":
    main()
