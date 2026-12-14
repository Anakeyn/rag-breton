# Évaluation des traducteurs breton → français

*[English version](README-en.md)*

Ce dossier contient les scripts qui ont servi à comparer rag-breton à d'autres traducteurs breton → français. Ils fonctionnent pour n'importe quel texte de test, à condition d'avoir une traduction humaine de référence, alignée ligne à ligne avec le breton.

**Aucun corpus ni aucune traduction n'est inclus** : chacun télécharge les textes à leur source (voir « Textes de test »).

## Les scripts

| Script | Rôle | Environnement |
|---|---|---|
| `echantillon_kenstur.py` | tire un échantillon fixe des phrases d'ARBRES (corpus Kenstur ou fichiers Autogramm), après avoir écarté les annotations, les doublons, les lignes de plusieurs phrases et les phrases déjà présentes dans l'index du RAG | celui de rag-breton |
| `traduire_m2m100.py` | traduit un fichier ligne à ligne avec un modèle m2m100 de Hugging Face (Grobol ou Kellag) | un environnement avec `transformers` et `torch` |
| `scores_traductions.py` | calcule chrF et BLEU (sacrebleu), leur intervalle de confiance à 95 %, la part des traductions identiques à la référence et, en option, le chrF par dialecte | celui de rag-breton, avec `pip install sacrebleu` |
| `phrases_identiques.py` | liste, pour chaque outil, les traductions identiques à la référence avec leur longueur, pour repérer un outil qui aurait vu les phrases du test à l'entraînement | celui de rag-breton |
| `scores_sens.py` | calcule deux mesures du sens : COMET (modèle Unbabel/wmt22-comet-da) et le cosinus entre vecteurs bge-m3 de la traduction et de la référence, avec leur intervalle à 95 % | environnement à part en Python 3.12 (`uv venv --python 3.12 ~/venv-comet`), avec `unbabel-comet requests "setuptools<81"` ; LM Studio avec bge-m3 pour le cosinus |
| `realigner_fiche.py` | recolle une fiche du RAG découpée en phrases pour retrouver l'alignement ligne à ligne avec la référence, avant le calcul des scores | celui de rag-breton |

Les commandes se lancent depuis le dossier du projet.

## Le déroulement

**1. Tirer l'échantillon** (une seule fois, puis ne plus y toucher) :

```bash
python3 evaluation/echantillon_kenstur.py ~/Documents/autogramm/bretonconlls -n 200 --sortie tests/Autogramm
```

La graine est fixée (20261209) : avec le même corpus et le même index, on retrouve le même échantillon. Le script écrit `echantillon.tsv`, `kenstur_br.txt` (à traduire), `kenstur_fr.txt` (la référence), `recouvrements.tsv` et `rapport.txt`.

**2. Traduire avec chaque outil**, en gardant une traduction par ligne :

```bash
# rag-breton
python3 rag_breton.py phrase "$(cat tests/Autogramm/kenstur_br.txt)" --une-par-une --sortie tests/Autogramm/rag.tsv
# Apertium seul
apertium -u br-fr < tests/Autogramm/kenstur_br.txt > tests/Autogramm/apertium.txt
# Grobol et Kellag
python3 evaluation/traduire_m2m100.py lgrobol/m2m100_418M_br_fr tests/Autogramm/kenstur_br.txt tests/Autogramm/grobol.txt
python3 evaluation/traduire_m2m100.py amurienne/kellag-m2m100 tests/Autogramm/kenstur_br.txt tests/Autogramm/kellag.txt
```

Le traducteur de l'Office public (en ligne) limite chaque envoi à 5 000 caractères : on lui donne le texte par morceaux, coupés entre deux lignes.

**3. Calculer les scores :**

Si la fiche du RAG a été découpée en phrases (une ligne de départ peut alors en donner plusieurs), `realigner_fiche.py` la recolle d'abord ligne à ligne.

```bash
python3 evaluation/scores_traductions.py --dialectes tests/Autogramm/echantillon.tsv tests/Autogramm/kenstur_fr.txt \
  "RAG hybride=tests/Autogramm/rag.tsv" "Office public=tests/Autogramm/office.txt" \
  Grobol=tests/Autogramm/grobol.txt Kellag=tests/Autogramm/kellag.txt Apertium=tests/Autogramm/apertium.txt
```

**4. Mesurer le sens** (COMET et cosinus bge-m3), dans l'environnement `venv-comet`, LM Studio démarré avec bge-m3 :

```bash
source ~/venv-comet/bin/activate
python3 evaluation/scores_sens.py tests/Autogramm/kenstur_fr.txt --source tests/Autogramm/kenstur_br.txt \
  "RAG hybride=tests/Autogramm/rag.tsv" "Office public=tests/Autogramm/office.txt" \
  Grobol=tests/Autogramm/grobol.txt Kellag=tests/Autogramm/kellag.txt Apertium=tests/Autogramm/apertium.txt
```

Installation de cet environnement (COMET demande Python 3.12 et numpy 1) :

```bash
uv venv --python 3.12 ~/venv-comet && source ~/venv-comet/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install unbabel-comet requests "setuptools<81"
```

## Textes de test

| Texte | Nature | Licence | Source |
|---|---|---|---|
| *Kontañ kaoz* (Rivalin et Jouitteau, 2026) | texte suivi, avec sa traduction ; 171 lignes évaluées (extraits 1 à 4) | CC BY 4.0 | [huggingface.co/datasets/Bretagne/Kontan_kaoz](https://huggingface.co/datasets/Bretagne/Kontan_kaoz) ; DOI [10.5281/zenodo.18220727](https://doi.org/10.5281/zenodo.18220727) |
| Phrases d'ARBRES, via Autogramm | phrases isolées tirées des gloses de la wikigrammaire ARBRES, de tous les dialectes ; 12 301 phrases, échantillon de 200 | CC BY-NC-SA (wiki ARBRES) | [github.com/Autogramm/Breton](https://github.com/Autogramm/Breton), dossier `bretonconlls` |
| ARBRES Kenstur (Grobol et Jouitteau, 2024) | le corpus publié tiré des mêmes gloses, environ 5 000 paires | fiche : CC BY-SA 4.0 ; source : CC BY-NC-SA | [huggingface.co/datasets/lgrobol/ARBRES-Kenstur](https://huggingface.co/datasets/lgrobol/ARBRES-Kenstur) (accès sur demande) |

Pour récupérer seulement les fichiers utiles d'Autogramm (environ 18 Mo au lieu de 370) :

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/Autogramm/Breton.git ~/Documents/autogramm
(cd ~/Documents/autogramm && git sparse-checkout set bretonconlls)
```

## Résultats (décembre 2026)

chrF et BLEU calculés avec sacrebleu ; COMET (wmt22-comet-da) et cosinus bge-m3 calculés avec `scores_sens.py` ; tous de 0 à 100.

*Kontañ kaoz* (171 lignes) :

| Outil | chrF | BLEU | COMET | Cosinus |
|---|---|---|---|---|
| Office public | 69,0 | 48,2 | 80,7 | 91,6 |
| rag-breton, par lots de 5 | 60,3 | 34,0 | 73,8 | 88,6 |
| rag-breton, une phrase à la fois | 59,7 | 33,0 | 73,3 | 88,0 |
| Kellag | 50,0 | 24,6 | 69,0 | 83,4 |
| Grobol | 52,7 | 25,8 | 67,5 | 84,3 |
| Apertium seul | 52,4 | 22,1 | 59,2 | 84,2 |

ARBRES (200 phrases) :

| Outil | chrF | BLEU | COMET | Cosinus | Phrases identiques à la référence |
|---|---|---|---|---|---|
| Kellag | 97,0 | 92,8 | 94,9 | 99,4 | 96 % |
| Office public | 58,4 | 36,4 | 70,8 | 87,6 | 13 % |
| Grobol | 54,7 | 36,7 | 64,4 | 84,1 | 15 % |
| rag-breton | 43,5 | 18,7 | 55,7 | 77,0 | 4 % |
| Apertium seul | 37,7 | 10,8 | 47,5 | 74,6 | 1 % |

**Attention : Kellag et Grobol ont été entraînés sur les phrases d'ARBRES.** Leurs scores sur ce test ne sont pas comparables à ceux des autres outils. Kellag en reproduit 96 % mot pour mot, et toutes les mesures, COMET compris, s'y laissent prendre ; Grobol est le seul outil à progresser d'un test à l'autre en chrF. Sur *Kontañ kaoz*, qu'aucun des deux n'avait vu, ils sont proches d'Apertium seul en chrF, mais nettement au-dessus en COMET.

Les quatre mesures donnent le même classement pour les autres outils. COMET fait mieux voir l'apport de Gemma : rag-breton gagne 14,1 points de COMET sur Apertium seul pour *Kontañ kaoz* et 8,2 pour ARBRES (7,3 et 5,8 points de chrF).

Deux autres réserves :
- sur *Kontañ kaoz*, `complements.tsv` avait été établi en partie à partir du même texte ;
- les références d'ARBRES sont des traductions de linguistes, assez littérales, que chrF et BLEU favorisent.

Le détail et l'analyse sont dans les articles du blog d'Anakeyn.

## Licence

Scripts : **GPL-3.0-or-later**, © 2026 Anakeyn – Pierre Rouarch, comme le reste du dépôt.

## Sources

- Loïc Grobol et Mélanie Jouitteau (2024), *ARBRES Kenstur: a Breton-French Parallel Corpus Rooted in Field Linguistics*, LREC-COLING 2024, p. 1466-1471. [aclanthology.org/2024.lrec-main.130](https://aclanthology.org/2024.lrec-main.130)
- Mélanie Jouitteau (éd.), *ARBRES, wikigrammaire des dialectes du breton et centre de ressources pour son étude linguistique formelle*, IKER, CNRS. [arbres.iker.cnrs.fr](https://arbres.iker.cnrs.fr)
- Projet Autogramm, [github.com/Autogramm/Breton](https://github.com/Autogramm/Breton).
- Maja Popović (2015), *chrF: character n-gram F-score for automatic MT evaluation*, WMT 2015.
- Kishore Papineni et al. (2002), *BLEU: a Method for Automatic Evaluation of Machine Translation*, ACL 2002.
- Matt Post (2018), *A Call for Clarity in Reporting BLEU Scores*, WMT 2018 (sacrebleu).
- Ricardo Rei et al. (2022), *COMET-22: Unbabel-IST 2022 Submission for the Metrics Shared Task*, WMT 2022. Modèle [Unbabel/wmt22-comet-da](https://huggingface.co/Unbabel/wmt22-comet-da).
- Jianlv Chen et al. (2024), *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation*, arXiv:2402.03216. Modèle [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3).
- Modèles comparés : [lgrobol/m2m100_418M_br_fr](https://huggingface.co/lgrobol/m2m100_418M_br_fr), [amurienne/kellag-m2m100](https://huggingface.co/amurienne/kellag-m2m100).
