# Evaluation of Breton → French translators

*[Version française](README.md)*

This folder holds the scripts used to compare rag-breton with other Breton → French translators. They work for any test text, as long as there is a human reference translation aligned line by line with the Breton.

**No corpus and no translation is included**: everyone downloads the texts from their source (see "Test texts").

## The scripts

| Script | Role | Environment |
|---|---|---|
| `echantillon_kenstur.py` | draws a fixed sample of ARBRES sentences (Kenstur corpus or Autogramm files), after removing annotations, duplicates, lines with several sentences and sentences already in the RAG index | the rag-breton one |
| `traduire_m2m100.py` | translates a file line by line with an m2m100 model from Hugging Face (Grobol or Kellag) | an environment with `transformers` and `torch` |
| `scores_traductions.py` | computes chrF and BLEU (sacrebleu), their 95 % confidence interval, the share of translations identical to the reference and, optionally, chrF by dialect | the rag-breton one, with `pip install sacrebleu` |
| `phrases_identiques.py` | lists, for each tool, the translations identical to the reference with their length, to spot a tool that may have seen the test sentences during training | the rag-breton one |
| `scores_sens.py` | computes two meaning-based measures: COMET (model Unbabel/wmt22-comet-da) and the cosine similarity between bge-m3 vectors of the translation and of the reference, with their 95 % interval | a separate Python 3.12 environment (`uv venv --python 3.12 ~/venv-comet`) with `unbabel-comet requests "setuptools<81"`; LM Studio with bge-m3 for the cosine |
| `realigner_fiche.py` | rejoins a RAG review sheet that was split into sentences, to restore the line-by-line alignment with the reference before scoring | the rag-breton one |

Commands are run from the project folder. Script names, options and messages are in French.

## Workflow

**1. Draw the sample** (once, then leave it untouched):

```bash
python3 evaluation/echantillon_kenstur.py ~/Documents/autogramm/bretonconlls -n 200 --sortie tests/Autogramm
```

The random seed is fixed (20261209): with the same corpus and the same index, you get the same sample. The script writes `echantillon.tsv`, `kenstur_br.txt` (to translate), `kenstur_fr.txt` (the reference), `recouvrements.tsv` (overlaps with the index) and `rapport.txt` (report).

**2. Translate with each tool**, keeping one translation per line:

```bash
# rag-breton
python3 rag_breton.py phrase "$(cat tests/Autogramm/kenstur_br.txt)" --une-par-une --sortie tests/Autogramm/rag.tsv
# Apertium alone
apertium -u br-fr < tests/Autogramm/kenstur_br.txt > tests/Autogramm/apertium.txt
# Grobol and Kellag
python3 evaluation/traduire_m2m100.py lgrobol/m2m100_418M_br_fr tests/Autogramm/kenstur_br.txt tests/Autogramm/grobol.txt
python3 evaluation/traduire_m2m100.py amurienne/kellag-m2m100 tests/Autogramm/kenstur_br.txt tests/Autogramm/kellag.txt
```

The online translator of the Office public de la langue bretonne (Public Office for the Breton Language) accepts at most 5,000 characters per request: the text is given to it in chunks, cut between two lines.

**3. Compute the scores:**

If the RAG review sheet was split into sentences (one input line can then give several), `realigner_fiche.py` first rejoins it line by line.

```bash
python3 evaluation/scores_traductions.py --dialectes tests/Autogramm/echantillon.tsv tests/Autogramm/kenstur_fr.txt \
  "RAG hybride=tests/Autogramm/rag.tsv" "Office public=tests/Autogramm/office.txt" \
  Grobol=tests/Autogramm/grobol.txt Kellag=tests/Autogramm/kellag.txt Apertium=tests/Autogramm/apertium.txt
```

**4. Measure meaning** (COMET and bge-m3 cosine), in the `venv-comet` environment, with LM Studio running and bge-m3 loaded:

```bash
source ~/venv-comet/bin/activate
python3 evaluation/scores_sens.py tests/Autogramm/kenstur_fr.txt --source tests/Autogramm/kenstur_br.txt \
  "RAG hybride=tests/Autogramm/rag.tsv" "Office public=tests/Autogramm/office.txt" \
  Grobol=tests/Autogramm/grobol.txt Kellag=tests/Autogramm/kellag.txt Apertium=tests/Autogramm/apertium.txt
```

Setting up this environment (COMET requires Python 3.12 and numpy 1):

```bash
uv venv --python 3.12 ~/venv-comet && source ~/venv-comet/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install unbabel-comet requests "setuptools<81"
```

## Test texts

| Text | Nature | Licence | Source |
|---|---|---|---|
| *Kontañ kaoz* (Rivalin and Jouitteau, 2026) | continuous text with its translation; 171 lines evaluated (excerpts 1 to 4) | CC BY 4.0 | [huggingface.co/datasets/Bretagne/Kontan_kaoz](https://huggingface.co/datasets/Bretagne/Kontan_kaoz); DOI [10.5281/zenodo.18220727](https://doi.org/10.5281/zenodo.18220727) |
| ARBRES sentences, via Autogramm | isolated sentences from the glosses of the ARBRES wiki-grammar, from all dialects; 12,301 sentences, sample of 200 | CC BY-NC-SA (ARBRES wiki) | [github.com/Autogramm/Breton](https://github.com/Autogramm/Breton), folder `bretonconlls` |
| ARBRES Kenstur (Grobol and Jouitteau, 2024) | the published corpus built from the same glosses, about 5,000 pairs | dataset card: CC BY-SA 4.0; source: CC BY-NC-SA | [huggingface.co/datasets/lgrobol/ARBRES-Kenstur](https://huggingface.co/datasets/lgrobol/ARBRES-Kenstur) (access on request) |

To fetch only the useful Autogramm files (about 18 MB instead of 370):

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/Autogramm/Breton.git ~/Documents/autogramm
(cd ~/Documents/autogramm && git sparse-checkout set bretonconlls)
```

## Results (December 2026)

chrF and BLEU computed with sacrebleu; COMET (wmt22-comet-da) and bge-m3 cosine computed with `scores_sens.py`; all from 0 to 100.

*Kontañ kaoz* (171 lines):

| Tool | chrF | BLEU | COMET | Cosine |
|---|---|---|---|---|
| Office public | 69.0 | 48.2 | 80.7 | 91.6 |
| rag-breton, batches of 5 | 60.3 | 34.0 | 73.8 | 88.6 |
| rag-breton, one sentence at a time | 59.7 | 33.0 | 73.3 | 88.0 |
| Kellag | 50.0 | 24.6 | 69.0 | 83.4 |
| Grobol | 52.7 | 25.8 | 67.5 | 84.3 |
| Apertium alone | 52.4 | 22.1 | 59.2 | 84.2 |

ARBRES (200 sentences):

| Tool | chrF | BLEU | COMET | Cosine | Identical to the reference |
|---|---|---|---|---|---|
| Kellag | 97.0 | 92.8 | 94.9 | 99.4 | 96 % |
| Office public | 58.4 | 36.4 | 70.8 | 87.6 | 13 % |
| Grobol | 54.7 | 36.7 | 64.4 | 84.1 | 15 % |
| rag-breton | 43.5 | 18.7 | 55.7 | 77.0 | 4 % |
| Apertium alone | 37.7 | 10.8 | 47.5 | 74.6 | 1 % |

**Warning: Kellag and Grobol were trained on ARBRES sentences.** Their scores on this test cannot be compared with those of the other tools. Kellag reproduces 96 % of them word for word, and every measure, COMET included, is fooled; Grobol is the only tool whose chrF rises from one test to the other. On *Kontañ kaoz*, which neither had seen, they are close to Apertium alone in chrF, but clearly above it in COMET.

For the other tools, the four measures give the same ranking. COMET shows Gemma's contribution more clearly: rag-breton gains 14.1 COMET points over Apertium alone on *Kontañ kaoz* and 8.2 on ARBRES (7.3 and 5.8 chrF points).

Two other caveats:
- on *Kontañ kaoz*, `complements.tsv` was partly built from the same text;
- the ARBRES references are fairly literal translations by linguists, which chrF and BLEU favour.

The details and analysis are in the articles (in French) on the Anakeyn blog.

## Licence

Scripts: **GPL-3.0-or-later**, © 2026 Anakeyn – Pierre Rouarch, like the rest of the repository.

## Sources

- Loïc Grobol and Mélanie Jouitteau (2024), *ARBRES Kenstur: a Breton-French Parallel Corpus Rooted in Field Linguistics*, LREC-COLING 2024, p. 1466-1471. [aclanthology.org/2024.lrec-main.130](https://aclanthology.org/2024.lrec-main.130)
- Mélanie Jouitteau (ed.), *ARBRES, wikigrammaire des dialectes du breton et centre de ressources pour son étude linguistique formelle*, IKER, CNRS. [arbres.iker.cnrs.fr](https://arbres.iker.cnrs.fr)
- Autogramm project, [github.com/Autogramm/Breton](https://github.com/Autogramm/Breton).
- Maja Popović (2015), *chrF: character n-gram F-score for automatic MT evaluation*, WMT 2015.
- Kishore Papineni et al. (2002), *BLEU: a Method for Automatic Evaluation of Machine Translation*, ACL 2002.
- Matt Post (2018), *A Call for Clarity in Reporting BLEU Scores*, WMT 2018 (sacrebleu).
- Ricardo Rei et al. (2022), *COMET-22: Unbabel-IST 2022 Submission for the Metrics Shared Task*, WMT 2022. Model [Unbabel/wmt22-comet-da](https://huggingface.co/Unbabel/wmt22-comet-da).
- Jianlv Chen et al. (2024), *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation*, arXiv:2402.03216. Model [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3).
- Compared models: [lgrobol/m2m100_418M_br_fr](https://huggingface.co/lgrobol/m2m100_418M_br_fr), [amurienne/kellag-m2m100](https://huggingface.co/amurienne/kellag-m2m100).
