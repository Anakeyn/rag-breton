# rag-breton

*[Version française](README.md)*

Rag-breton is a **Breton → French** translator that runs entirely on your own computer, without sending any text over the Internet. It has been tested on a 2017 laptop with 32 GB of memory.

Breton is a Celtic language spoken in Brittany (France). Like many minoritised languages, it is poorly served by large language models, which have seen very little Breton text. Rag-breton therefore does not ask a language model to read Breton: a rule-based analyser does that, and the language model only writes French.

For each sentence to translate, it works in three steps:

1. **[Apertium](https://www.apertium.org)**, a free rule-based translator, analyses the Breton sentence: it reduces each word to its lemma, undoing the initial consonant mutations typical of Breton (*vorlu* → *morlu*), gives its part of speech, tense and person, and builds a word-by-word French gloss. It also provides its own rule-based translation.
2. With the `--memoire` option, the system searches a **translation memory** (Breton sentences already translated by humans) for those most similar to the sentence: BM25 ranking on Apertium lemmas, then a Jaccard index filter. At most two examples are kept.
3. **Gemma 4 26B A4B**, an open-weight language model served by [LM Studio](https://lmstudio.ai), receives the word-by-word gloss, Apertium's translation and these examples, and writes a sentence in good French. Gemma never sees any Breton.

To search the corpus (about 400,000 Breton sentences) or explain a word, the system runs a **hybrid search**: by words (BM25 on Apertium lemmas) and by meaning (cosine similarity between [bge-m3](https://huggingface.co/BAAI/bge-m3) vectors), merged by *Reciprocal Rank Fusion*.

How it works is explained in detail (in French) in the article [Traduire le breton en local : Apertium, Gemma 4 et un RAG hybride](https://www.anakeyn.com/2026/11/26/traduire-le-breton-en-local-apertium-gemma-4-et-un-rag-hybride/), on the Anakeyn blog.

**Note:** the commands, options and messages of the program are in French (for example `phrase` = sentence, `cherche` = search, `demande` = ask, `--memoire` = memory). They are explained below.

## Requirements

| Component | Tested version | Role |
|---|---|---|
| Linux (Ubuntu) | 26.04 LTS | |
| Python | 3.14 | |
| Apertium and apertium-br-fr | 3.9.12 and 0.5.1 (Ubuntu packages) | Breton analysis, word-by-word gloss |
| [LM Studio](https://lmstudio.ai) | 0.4.28 (Build 2) | local model server |
| Gemma 4 26B A4B QAT (`google/gemma-4-26b-a4b-qat`) | | writing in French |
| bge-m3 (`lm-kit/text-embedding-bge-m3`) | | search by meaning |

## Hardware

| Use | Memory | Graphics card |
|---|---|---|
| Translating (Gemma 4 26B A4B) | 32 GB recommended: the model alone takes about 16 GB | not needed: Gemma runs on the CPU |
| Building the index (bge-m3) | 8 GB is enough | optional, but much faster: a 4 GB NVIDIA card (GTX 1050 Ti) is enough |

Tested configuration: Acer Aspire 7 laptop (2017), 4-core Intel Core i5, 32 GB of memory, GeForce GTX 1050 Ti 4 GB, Ubuntu 26.04 LTS.

**Indexing time.** bge-m3 encodes about 36 sentences per second on the graphics card, against 3 to 7 on the CPU. For the roughly 400,000 sentences of the corpus, this takes about 3 hours on the card, and 16 to 37 hours on the CPU. Without a graphics card, the `--sans-embeddings` option builds a word-only search index in a few minutes.

**With less memory**, you can load a smaller model in LM Studio and select it with `--modele-chat`, at the cost of translation quality. The `phrase` command, which translates a text, needs neither the index nor bge-m3.

## Installation

```bash
sudo apt install python3-venv apertium apertium-br-fr
git clone https://github.com/Anakeyn/rag-breton.git
cd rag-breton
python3 -m venv ~/venv-rag
source ~/venv-rag/bin/activate
pip install -r requirements.txt
echo 'set +H' >> ~/.bashrc     # otherwise bash interprets the "!" in Breton sentences
```

Checks, with the environment activated:

```bash
python3 -c "import numpy, requests, sklearn, openpyxl, fastapi"   # should print nothing
echo 'Demat' | apertium br-fr                                       # should answer "Bonjour"
```

In LM Studio, download Gemma 4 26B A4B QAT and bge-m3. Then start the server and load the models:

```bash
lms server start
lms load bge-m3
lms load google/gemma-4-26b-a4b-qat
lms ps
```

To translate (`phrase` command), Gemma is enough. To search (`cherche`), bge-m3 is enough. `demande` uses both.

## Translating a text

The `phrase` command does not need the index: you can use it right after installation.

```bash
python3 rag_breton.py phrase "Ur sal-glas ? Sal-glas ar brezhoneg!"
python3 rag_breton.py phrase "$(cat lesson.txt)" --par-lots 5 --sortie lesson.html lesson.xlsx
```

| Option | Effect |
|---|---|
| `--sans-llm` | Apertium analysis and word-by-word gloss only, instant, no translation |
| `--par-lots N` | translates N sentences per request (5 is a good compromise) |
| `--une-par-une` | one request per sentence: more faithful, but slow on a long text |
| `--sortie file.html / .xlsx / .tsv` | review sheet: Breton, word-by-word gloss, translation, points to check, a column for corrections |
| `--memoire` (and `--exemples N`) | gives Gemma similar sentences already translated by humans (requires the index) |
| `--toponymes file.tsv` | Breton place names with their French names (see "Data") |
| `--commune Douarnenez` | the town the text is about, to choose between places with the same name |
| `--complements`, `--variantes` | other personal dictionaries than those of the repository |
| `--modele-chat <identifier>` | LM Studio model to use (identifier given by `lms ps`) |

An existing HTML review sheet can be converted to Excel without translating again: `python3 rag_breton.py fiche lesson.html lesson.xlsx`.

### Web interface

```bash
python3 interface_web.py      # then open http://127.0.0.1:8000
```

or, to start everything at once (LM Studio server, Gemma, interface): `source demarrerWeb.sh`.

The interface simply runs `rag_breton.py phrase`: it gives the same results and uses the same files. It translates one text at a time and only listens to the local machine.

## Searching the corpus

These commands need the index (see "Building the index").

```bash
python3 rag_breton.py mot morlu                                 # all sentences with this lemma, all mutations
python3 rag_breton.py cherche "ar vro hag ar mor"               # hybrid search, no LLM
python3 rag_breton.py demande "Que disent les phrases sur la marine ?"
python3 rag_breton.py demande "Traduis et commente ces phrases" --cherche "morlu" -n 5
python3 rag_breton.py demande --explique --cherche "morlu" -n 3  # word-by-word grammatical analysis
```

`--sans-vecteurs`, placed before or after the command, forces a word-only search.

## Data

**No corpus is included in this repository.** All sources are free, but large; everyone downloads them from their source and builds their own index. The expected folder structure is:

```
donnees/
├── corpus/          downloaded files
└── dictionnaires/   ofis_br_fr.tsv, tatoeba_br_fr.tsv, toponymes.tsv
```

| Source | Licence | Download | File for the index |
|---|---|---|---|
| Breton Wikipedia, 100,000 sentences (Leipzig Corpora Collection, 2021) | CC BY | [wortschatz.uni-leipzig.de](https://wortschatz.uni-leipzig.de/en/download/bre), archive `bre_wikipedia_2021_100K` | `bre_wikipedia_2021_100K-sentences.txt`, read as is |
| Breton Wikipedia, 258,229 sentences (gweltou, March 2024) | Apache 2.0 dataset, CC BY-SA texts | [huggingface.co/datasets/gweltou/wikipedia-br-20240325](https://huggingface.co/datasets/gweltou/wikipedia-br-20240325) | `data.txt`, renamed `wikipedia_br_2024.txt` |
| Breton–French pairs from the Office public de la langue bretonne (Public Office for the Breton Language) | CC BY 4.0 | [github.com/Ofis-publik-ar-brezhoneg/breton-french-corpus](https://github.com/Ofis-publik-ar-brezhoneg/breton-french-corpus) | `ofis_br_fr.tsv` (columns to swap, see below) |
| Tatoeba Breton–French, via OPUS | CC BY 2.0 FR | [opus.nlpl.eu](https://opus.nlpl.eu/corpora-search/fr&br), Moses format | `tatoeba_br_fr.tsv` (see below) |
| Aligned corpus and KerOfis place-name database of the Office | ODbL | [fr.brezhoneg.bzh, open data](https://www.fr.brezhoneg.bzh/212-donnees-libres-de-droits.htm) | `korpus_oplb.tsv` and `toponymes.tsv` (see below) |

**Formatting the pairs.** The program reads pairs in the `breton<TAB>french` format.

```bash
# Office public: the file is french<TAB>breton, swap the columns
awk -F'\t' 'NF>=2 {print $2"\t"$1}' fr-br-corpus.tsv > donnees/dictionnaires/ofis_br_fr.tsv
# Tatoeba (Moses format: two files aligned line by line)
paste Tatoeba.br-fr.br Tatoeba.br-fr.fr > donnees/dictionnaires/tatoeba_br_fr.tsv
# Open data of the Office: aligned corpus and KerOfis
python3 -m preparation.donnees_oplb corpus Korpus-frazennou-brezhonek.csv Korpus-frazennou-gallek.csv korpus_oplb.tsv
python3 -m preparation.donnees_oplb kerofis toponymie_lechanvadurezh_YYYYMMDD.csv donnees/dictionnaires/toponymes.tsv
```

Check the first line of `ofis_br_fr.tsv`: if the Office's file starts with a header line, delete it. The names of the Tatoeba files depend on the version downloaded from OPUS.

`toponymes.tsv` is read by default from `donnees/dictionnaires/`. If it is missing, place names are only guessed from their capital letter.

## Building the index

The index (`index_breton/`) holds the sentences, their Apertium lemmas and one bge-m3 vector per sentence. It is built once, giving all the corpus files, always in the same order:

```bash
systemd-inhibit --what=sleep:idle python3 rag_breton_preparation.py \
  bre_wikipedia_2021_100K/bre_wikipedia_2021_100K-sentences.txt \
  wikipedia_br_2024.txt ofis_br_fr.tsv tatoeba_br_fr.tsv korpus_oplb.tsv
```

- Duplicates between sources are removed.
- To add a corpus, put it **at the end** of the list. Only the vectors of the new sentences are computed.
- If the computation is interrupted, just run the same command again: it resumes where it stopped.
- `--sans-embeddings` builds only the word index, in a few minutes, without bge-m3.
- `--max 200 --index essai` builds a small test index in another folder.

**Time.** Computing the vectors of 400,000 sentences takes a while: on the CPU, bge-m3 processes 3 to 7 sentences per second. On a graphics card, even a modest one (GTX 1050 Ti, 4 GB), it processes about 36. Just select the CUDA runtime in LM Studio during indexing. The full index takes about 1.6 GB.

## Personal dictionaries

- **`complements.tsv`** holds meanings and expressions that Apertium lacks or translates badly (`breton<TAB>french`). Its entries take priority over Apertium.
- **`variantes.tsv`** maps dialectal or older spellings to standard Breton (*peurunvan*) before the analysis.

The two files in the repository were built from the texts used to develop the project. You can extend them, or provide others with `--complements` and `--variantes`. This is one of the strengths of the approach: anyone can improve the translator by adding a line to a text file, without programming or retraining a model.

The scripts in `outils/complements/` help to enrich them. `generer_a_valider.py` lists the words of a text that Apertium does not know, and `integrer_validations.py` adds the proposals approved by a reviewer.

## Code organisation

```
rag_breton_preparation.py   build or extend the index
rag_breton.py               translate and search: mot, cherche, demande, phrase, fiche
interface_web.py            local web interface (FastAPI) for the phrase command
demarrerWeb.sh              starts LM Studio, Gemma and the interface
complements.tsv             personal dictionary: meanings and expressions
variantes.tsv               dialectal spellings → standard Breton
commun/                     settings, calls to Apertium, bge-m3 vectors
preparation/                reading the corpora, writing the index, Office data
traduction/                 grammar rules, search, memory, Gemma prompts, review sheets
outils/complements/         enriching complements.tsv and variantes.tsv
evaluation/                 scripts used to compare the translators
```

The grammar rules are in `traduction/grammaire.py`, the Gemma prompts in `traduction/gemma.py`, and the default settings (LM Studio address, embedding model) in `commun/config.py`.

## Other local Breton → French translators

Other projects made a different choice: fine-tuning a small translation model on Breton–French sentence pairs. These models have 418 million parameters (against 26 billion for Gemma 4 26B A4B, of which about 4 billion are active for each word) and take about 2 GB of memory. They run on an ordinary laptop, without a graphics card.

Feel free to make your own comparisons:

- **Kellag** (Breton → French), from Albert Murienne's [GweLLM](https://github.com/blackccpie/GweLLM) project: [amurienne/kellag-m2m100](https://huggingface.co/amurienne/kellag-m2m100). The same project also offers **Gallek**, for the other direction (French → Breton);
- **m2m100_418M_br_fr** by Loïc Grobol (Breton → French): [lgrobol/m2m100_418M_br_fr](https://huggingface.co/lgrobol/m2m100_418M_br_fr).

There are also online translators, such as the one of the [Office public de la langue bretonne](https://niverel.brezhoneg.bzh/fr/troer/) or [Apertium's](https://www.apertium.org/index.eng.html#?dir=bre-fra) (Breton → French only, the same engine as the one used here for the analysis), but the text to translate is then sent to their servers.

We compared several of these tools on two test sets: the scripts and results are in [evaluation/](evaluation/) (in French).

## Related project

[Apertium2iramuteq-breton](https://github.com/Anakeyn/Apertium2iramuteq-breton): a Breton dictionary for the text analysis software IRaMuTeQ, also derived from Apertium.

## Licence

Code and personal dictionaries: **GPL-3.0-or-later**, © 2026 Anakeyn – Pierre Rouarch. See [LICENSE](LICENSE).

Apertium and apertium-br-fr (GPL 2), LM Studio, Gemma 4 (Apache 2.0) and bge-m3 (MIT) are dependencies installed separately, under their own licences. Files derived from the Office's data (`korpus_oplb.tsv`, `toponymes.tsv`) remain under the ODbL licence.

## Sources and citations

- Leipzig Corpora Collection (2021): *Breton Wikipedia corpus based on material from 2021*. D. Goldhahn, T. Eckart and U. Quasthoff (2012), *Building Large Monolingual Dictionaries at the Leipzig Corpora Collection: From 100 to 200 Languages*, LREC'12.
- gweltou (Gweltaz DG), [wikipedia-br-20240325](https://huggingface.co/datasets/gweltou/wikipedia-br-20240325), Hugging Face.
- Office public de la langue bretonne: [breton-french-corpus](https://github.com/Ofis-publik-ar-brezhoneg/breton-french-corpus) (CC BY 4.0), [open data](https://www.fr.brezhoneg.bzh/212-donnees-libres-de-droits.htm) (ODbL).
- Tatoeba, via OPUS: J. Tiedemann (2012), *Parallel Data, Tools and Interfaces in OPUS*, LREC'12.
- [Apertium](https://www.apertium.org) and [apertium-br-fr](https://github.com/apertium/apertium-br-fr).
- Yann-Bêr Rivalin and Mélanie Jouitteau (2026), *Kontan-kaoz* [dataset], Zenodo. [doi.org/10.5281/zenodo.18220727](https://doi.org/10.5281/zenodo.18220727)
