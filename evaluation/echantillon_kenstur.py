# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Anakeyn – Pierre Rouarch
"""
Tire un échantillon fixe d'ARBRES-Kenstur pour l'évaluation des traducteurs
breton → français, après avoir écarté :
  - les lignes inutilisables (vides, exemples marqués *, ?, #, variantes
    entre parenthèses ou crochets, barres obliques) ;
  - les doublons (même phrase bretonne) ;
  - les lignes de plusieurs phrases ou de plus de MOTS_MAX mots, que
    « rag_breton.py phrase --une-par-une » découperait (l'alignement ligne à
    ligne serait perdu) ;
  - les phrases déjà présentes, à l'identique ou presque, dans l'index du RAG.

À lancer depuis le dossier du projet, environnement activé :

    python3 evaluation/echantillon_kenstur.py tests/Kenstur/arbres_br-fr.jsonl -n 200

Solution de secours si l'accès à Kenstur n'est pas encore accordé : les
fichiers CoNLL-U publics du projet Autogramm, d'où Kenstur est tiré
(https://github.com/Autogramm/Breton, dossier bretonconlls) :

    python3 evaluation/echantillon_kenstur.py ~/Documents/autogramm/bretonconlls -n 200 \
        --sortie tests/Autogramm

Écrit dans le dossier du fichier jsonl (ou dans --sortie) :
    echantillon.tsv   n° <TAB> id <TAB> dialecte <TAB> breton <TAB> français (référence)
    kenstur_br.txt    une phrase bretonne par ligne (à traduire)
    kenstur_fr.txt    la référence française, ligne à ligne
    recouvrements.tsv phrases écartées car présentes dans l'index
    rapport.txt       comptes de chaque étape, graine, date

Le corpus est sous licence CC BY-NC-SA (wiki ARBRES) : ces fichiers ne vont
pas dans le dépôt GitHub. Le script est sous GPL-3.0-or-later, comme le dépôt.
"""

import argparse
import datetime
import difflib
import glob
import json
import os
import random
import re
import sys
import unicodedata
from collections import defaultdict

# le script est dans evaluation/ : on cherche traduction/ dans le dossier parent
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from traduction.grammaire import MOTS_MAX, RE_FIN_PHRASE
except ImportError:                       # hors du dossier du projet
    MOTS_MAX = 40
    RE_FIN_PHRASE = re.compile(r"(?<=[.?!…])\s+(?=[«\"“]?\s*[A-ZÀ-ÖØ-Þ])")

GRAINE = 20261209
SEUIL_PROCHE = 0.90                       # similarité au-delà de laquelle on écarte
RE_NOTATION = re.compile(r"[*#\[\]()/{}]|^\s*\?")


def normaliser(texte):
    """Minuscules, apostrophes unifiées, sans ponctuation ni espaces multiples."""
    t = unicodedata.normalize("NFC", texte).lower()
    t = t.replace("’", "'").replace("ʼ", "'").replace("‘", "'")
    t = re.sub(r"[^\w' -]", " ", t)
    return " ".join(t.split())


GROUPES = [("standard", "Standard"), ("léon", "Léonard"), ("tréco", "Trégorrois"),
           ("trégor", "Trégorrois"), ("cornou", "Cornouaillais"),
           ("douarnen", "Cornouaillais"), ("vannet", "Vannetais"),
           ("guérand", "Vannetais"), ("central", "Breton central")]
RE_ANCIEN = re.compile(r"pré-moderne|moyen|ancien|afrikaans", re.I)


def groupe_dialectal(dialecte):
    """Ramène les ~80 étiquettes d'ARBRES à 6 groupes ; le premier nommé l'emporte
    (« Cornouaillais / Léon » → Cornouaillais)."""
    d = dialecte.lower()
    trouves = [(d.find(cle), nom) for cle, nom in GROUPES if cle in d]
    return min(trouves)[1] if trouves else "Inconnu"


def lire_paires(chemin):
    """Lit le jsonl quel que soit le nom des champs : {"br":…, "fr":…},
    {"translation": {"br":…, "fr":…}}, {"breton":…, "french":…}…"""
    cles_br = ("br", "bre", "breton", "brezhoneg", "source", "src")
    cles_fr = ("fr", "fra", "french", "français", "francais", "target", "tgt")
    paires = []
    with open(chemin, encoding="utf-8") as f:
        for n, ligne in enumerate(f, start=1):
            if not ligne.strip():
                continue
            d = json.loads(ligne)
            if isinstance(d.get("translation"), dict):
                d = {**d, **d["translation"]}
            br = next((d[k] for k in cles_br if isinstance(d.get(k), str)), None)
            fr = next((d[k] for k in cles_fr if isinstance(d.get(k), str)), None)
            if br is None or fr is None:
                sys.exit(f"Ligne {n} : champs breton/français introuvables parmi {list(d)}.\n"
                         "Indiquez-les dans cles_br / cles_fr en haut de lire_paires().")
            ident = str(d.get("id") or d.get("sent_id") or d.get("source_page") or f"l{n}")
            paires.append({"ligne": n, "id": ident, "dialecte": str(d.get("dialect", "")),
                           "br": " ".join(br.split()), "fr": " ".join(fr.split())})
    return paires


def lire_conllu(chemin):
    """Lit un fichier .conllu d'Autogramm, ou tous ceux d'un dossier : métadonnées
    « # text = », « # text_fr = », « # sent_id = », « # dialect = »."""
    fichiers = (sorted(glob.glob(os.path.join(chemin, "*.conllu")))
                if os.path.isdir(chemin) else [chemin])
    if not fichiers:
        sys.exit(f"Aucun fichier .conllu dans {chemin}.")
    paires, n = [], 0
    for fichier in fichiers:
        meta = {}
        with open(fichier, encoding="utf-8") as f:
            for ligne in list(f) + [""]:
                if ligne.startswith("# ") and " = " in ligne:
                    cle, _, valeur = ligne[2:].partition(" = ")
                    meta[cle.strip()] = valeur.strip()
                elif not ligne.strip() and "text" in meta:
                    n += 1
                    # « __ » marque un élément sous-entendu dans la glose
                    br = " ".join(m for m in meta["text"].split() if m != "__")
                    # particule élidée notée par une apostrophe isolée : « Darbet ' oa »
                    # s'écrit « Darbet 'oa »
                    br = re.sub(r"(^| )' (?=\w)", r"\1'", br)
                    fr = meta.get("text_fr", "")
                    if len(fr) >= 2 and fr[0] == fr[-1] == "'":   # 'Une bonne averse…'
                        fr = fr[1:-1]
                    paires.append({"ligne": n, "id": meta.get("sent_id", f"s{n}"),
                                   "dialecte": meta.get("dialect", ""),
                                   "br": br, "fr": " ".join(fr.split())})
                    meta = {}
    return paires


def utilisable(p):
    """Raison du rejet, ou None si la paire est utilisable."""
    if RE_ANCIEN.search(p.get("dialecte", "")):
        return "breton ancien (moyen breton, pré-moderne) ou autre langue"
    if len(p["br"].split()) < 2 or not p["fr"]:
        return "vide ou un seul mot"
    if RE_NOTATION.search(p["br"]) or RE_NOTATION.search(p["fr"]):
        return "notation linguistique (*, ?, #, parenthèses, crochets, /)"
    if len(p["br"].split()) > MOTS_MAX:
        return f"plus de {MOTS_MAX} mots"
    if len(RE_FIN_PHRASE.split(p["br"])) > 1:
        return "plusieurs phrases"
    return None


def charger_index(dossier):
    chemin = os.path.join(dossier, "phrases.jsonl")
    if not os.path.exists(chemin):
        sys.exit(f"Index introuvable : {chemin} (option --index).")
    with open(chemin, encoding="utf-8") as f:
        return [(d["id"], d["br"]) for d in map(json.loads, f)]


def recouvrements(paires, index):
    """Pour chaque paire, la phrase de l'index la plus proche si elle dépasse
    SEUIL_PROCHE (identique après normalisation = 1,0)."""
    tests = {i: normaliser(p["br"]) for i, p in enumerate(paires)}
    mots_utiles = {m for t in tests.values() for m in t.split()}
    exacts = defaultdict(list)
    postings = defaultdict(list)            # seulement les mots des phrases de test
    norm_index = []
    for k, (ident, br) in enumerate(index):
        t = normaliser(br)
        norm_index.append(t)
        exacts[t].append(k)
        for m in set(t.split()):
            if m in mots_utiles:
                postings[m].append(k)
    resultat = {}
    for i, t in tests.items():
        if t in exacts:
            k = exacts[t][0]
            resultat[i] = (1.0, index[k][0], index[k][1])
            continue
        mots = sorted(set(t.split()), key=lambda m: len(postings.get(m, ())))
        rares = [m for m in mots if postings.get(m)][:2]
        if not rares:
            continue
        candidats = set(postings[rares[0]])
        if len(rares) > 1:
            candidats &= set(postings[rares[1]])
        meilleur = (0.0, None)
        for k in list(candidats)[:5000]:
            r = difflib.SequenceMatcher(None, t, norm_index[k], autojunk=False).ratio()
            if r > meilleur[0]:
                meilleur = (r, k)
        if meilleur[0] >= SEUIL_PROCHE:
            k = meilleur[1]
            resultat[i] = (meilleur[0], index[k][0], index[k][1])
    return resultat


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("corpus", help="arbres_br-fr.jsonl (Hugging Face), ou dossier / fichier "
                    ".conllu d'Autogramm")
    ap.add_argument("-n", type=int, default=200, help="taille de l'échantillon (200)")
    ap.add_argument("--graine", type=int, default=GRAINE)
    ap.add_argument("--index", default="index_breton", help="dossier de l'index du RAG")
    ap.add_argument("--sortie", default=None, help="dossier des fichiers écrits")
    args = ap.parse_args()

    conllu = os.path.isdir(args.corpus) or args.corpus.endswith(".conllu")
    dossier = args.sortie or (args.corpus if os.path.isdir(args.corpus)
                              else os.path.dirname(os.path.abspath(args.corpus)))
    os.makedirs(dossier, exist_ok=True)
    nom = "Autogramm (source d'ARBRES-Kenstur)" if conllu else "ARBRES-Kenstur"
    rapport = [f"{nom} : échantillon tiré le {datetime.date.today():%d/%m/%Y}",
               f"Source : {os.path.abspath(args.corpus)}", f"Graine : {args.graine}", ""]

    paires = lire_conllu(args.corpus) if conllu else lire_paires(args.corpus)
    rapport.append(f"Paires lues : {len(paires)}")

    rejets = defaultdict(int)
    gardees = []
    for p in paires:
        raison = utilisable(p)
        if raison:
            rejets[raison] += 1
        else:
            gardees.append(p)
    for raison, nb in sorted(rejets.items(), key=lambda x: -x[1]):
        rapport.append(f"  écartées, {raison} : {nb}")

    vues, uniques = set(), []
    for p in gardees:
        cle = normaliser(p["br"])
        if cle not in vues:
            vues.add(cle)
            uniques.append(p)
    rapport.append(f"  écartées, doublons : {len(gardees) - len(uniques)}")

    print(f"Recherche des recouvrements avec {args.index}…", file=sys.stderr)
    rec = recouvrements(uniques, charger_index(args.index))
    with open(os.path.join(dossier, "recouvrements.tsv"), "w", encoding="utf-8") as f:
        f.write("similarité\tid Kenstur\tbreton Kenstur\tid index\tbreton index\n")
        for i, (sim, ident, br) in sorted(rec.items()):
            f.write(f"{sim:.2f}\t{uniques[i]['id']}\t{uniques[i]['br']}\t{ident}\t{br}\n")
    nb_exacts = sum(1 for s, _, _ in rec.values() if s == 1.0)
    rapport.append(f"  écartées, déjà dans l'index : {len(rec)} "
                   f"(dont {nb_exacts} identiques après normalisation)")
    candidates = [p for i, p in enumerate(uniques) if i not in rec]
    rapport.append(f"Candidates : {len(candidates)}")

    if len(candidates) < args.n:
        sys.exit(f"Seulement {len(candidates)} candidates pour un échantillon de {args.n}.")
    echantillon = random.Random(args.graine).sample(candidates, args.n)
    echantillon.sort(key=lambda p: p["ligne"])      # ordre du corpus, plus lisible
    mots = [len(p["br"].split()) for p in echantillon]
    dialectes = defaultdict(int)
    for p in echantillon:
        dialectes[groupe_dialectal(p["dialecte"])] += 1
    rapport.append("Dialectes de l'échantillon : " + ", ".join(
        f"{d} {n}" for d, n in sorted(dialectes.items(), key=lambda x: -x[1])))
    rapport += [f"Échantillon : {args.n} phrases, {sum(mots)} mots bretons "
                f"(de {min(mots)} à {max(mots)} mots, {sum(mots) / len(mots):.1f} en moyenne)".replace(".", ","),
                "", "Ne plus retoucher l'échantillon une fois les traductions lancées."]

    with open(os.path.join(dossier, "echantillon.tsv"), "w", encoding="utf-8") as f:
        f.write("n°\tid\tdialecte\tbreton\tfrançais (référence)\n")
        for k, p in enumerate(echantillon, start=1):
            f.write(f"{k}\t{p['id']}\t{groupe_dialectal(p['dialecte'])}\t{p['br']}\t{p['fr']}\n")
    for nom, cle in (("kenstur_br.txt", "br"), ("kenstur_fr.txt", "fr")):
        with open(os.path.join(dossier, nom), "w", encoding="utf-8") as f:
            f.write("\n".join(p[cle] for p in echantillon) + "\n")
    with open(os.path.join(dossier, "rapport.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(rapport) + "\n")
    print("\n".join(rapport))


if __name__ == "__main__":
    main()
