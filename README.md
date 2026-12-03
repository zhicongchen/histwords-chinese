# HistWords for Chinese

Code for **Hamamura, Chen, Chan, Chen & Kobayashi (2021), “Individualism with Chinese characteristics? Discerning cultural shifts in China using 50 years of printed texts”**, *American Psychologist*, 76(6), 888–903. [doi:10.1037/amp0000840](https://doi.org/10.1037/amp0000840) · [OSF](https://osf.io/4phmk/)

The repository is a Python 3 adaptation of [HistWords](https://github.com/williamleif/histwords) (William Hamilton) plus the study scripts in [`amp/`](amp/). It reads the pre-trained decade-by-decade SGNS embeddings for simplified Chinese (Google Books, 1950s–1990s) and turns word lists into per-decade cosine similarities for statistical modelling.

> **Project page:** [`index.html`](index.html) presents the paper itself: research questions, the relative-similarity measure (with an interactive demo), coefficient plots of the findings, historical context and citation. This README covers what the page does not: setup, data layout, the analysis pipeline, the API and known caveats.

---

## Contents

- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data](#data)
- [Quick start](#quick-start)
- [Reproducing the study pipeline](#reproducing-the-study-pipeline)
- [Embedding API](#embedding-api)
- [Caveats](#caveats)
- [Citation](#citation)
- [License and contact](#license-and-contact)

## Repository layout

| Path | Status | Purpose |
|---|---|---|
| [`amp/`](amp/) | **Study code**, Python 3 | Vocabulary check, pairwise similarity extraction, corpus-frequency validation |
| [`representations/`](representations/) | Python 3 (loading and query path) | `Embedding`, `SequentialEmbedding`, SVD/PPMI representations |
| [`ioutils.py`](ioutils.py) | Python 3 (`load_pickle`, `write_pickle`) | Pickle and word-list I/O |
| [`vecanalysis/`](vecanalysis/) | Upstream | Procrustes alignment, cosine deltas, similarity benchmarks |
| [`viz/`](viz/) | Upstream | Plotting scripts and a small web explorer (see [`viz/README.md`](viz/README.md)) |
| [`googlengram/`](googlengram/), [`coha/`](coha/), [`sgns/`](sgns/), [`statutils/`](statutils/) | Upstream, Python 2 | Corpus download, counting and training pipelines used to *build* embeddings |
| [`example.py`](example.py), [`example.sh`](example.sh) | Upstream | English-fiction examples |
| [`index.html`](index.html) | — | Project page for the paper |

Only `amp/`, `representations/embedding.py`, `representations/sequentialembedding.py` and `ioutils.py` are on the path the study uses. You need none of the corpus-building pipelines to work with the released Chinese embeddings.

## Installation

Ported for Python 3.7; the embedding query path also runs on Python 3.13.

```bash
git clone https://github.com/zhicongchen/histwords-chinese.git
cd histwords-chinese
python -m venv .venv && source .venv/bin/activate
pip install numpy scikit-learn pandas
```

`numpy` and `scikit-learn` are all that `representations/` needs; `pandas` is used by the `amp/` scripts. `cython` is needed only for the `.pyx` modules of the upstream pipelines.

> `requirements.txt` is inherited from upstream and pins Python 2 era packages (`functools32`, `subprocess32`, `numpy==1.13.1`). It will not install on Python 3; use the command above instead.

## Data

The study uses the HistWords simplified-Chinese SGNS embeddings trained by Hamilton, Leskovec & Jurafsky (2016) on Google Books Ngrams: 300-dimensional word2vec skip-gram vectors, context window 4, one model per decade (1950–1990), aligned across decades so vectors are comparable over time.

```bash
mkdir -p embeddings && cd embeddings
curl -LO http://snap.stanford.edu/historical_embeddings/chi-sim-all_sgns.zip
unzip chi-sim-all_sgns.zip
mv sgns chi-sim-all_sgns   # upstream archives extract to sgns/; rename to match the examples
cd ..
```

`embeddings/` is git-ignored. Each decade is a pair of files loaded by `Embedding.load(path)`:

```text
embeddings/chi-sim-all_sgns/
├── 1950-w.npy        # float matrix, shape (|V|, 300), memory-mapped on load
├── 1950-vocab.pkl    # list of words; row i of the matrix is vocab[i]
├── 1960-w.npy
├── 1960-vocab.pkl
└── …                 # through 1990
```

Matrices are memory-mapped copy-on-write, but rows are L2-normalised in place on load, so loading all five decades effectively holds every matrix in RAM.

## Quick start

Run from the repository root so `representations` and `ioutils` are importable:

```python
from representations.sequentialembedding import SequentialEmbedding

# Point this at the unzipped chi-sim-all_sgns folder
embeddings = SequentialEmbedding.load("embeddings/chi-sim-all_sgns", range(1950, 2000, 10))

# How close are 个性 (individuality) and 自己 (oneself) in each decade?
for year, sim in embeddings.get_time_sims("个性", "自己").items():
    print(year, round(sim, 3))
```

This is the same snippet as the Code section of the project page.

## Reproducing the study pipeline

The study goes from word lists to similarity data in Python, then models it in R.

```text
dictionaries ──► check_vocab_from_input.py ──► in-vocabulary word lists
                                                   │
                                                   ▼
                                       data_collection_CSV.py ──► data.csv (word pair × decade)
                                                                       │
                                                                       ▼
                                              R on OSF: Z-score within decade, relative
                                              similarity, linear mixed-effects models

Google top-1,000 words ─► compare_word_freqs_across_corpora.py ─► correlation with BCC corpora
```

The scripts read and write files relative to the working directory and import `representations` from the repository root. Run them with the root on `PYTHONPATH`, for example `PYTHONPATH=. python amp/data_collection_CSV.py`, and edit the hard-coded paths noted below first.

### 1. Vocabulary coverage: [`amp/check_vocab_from_input.py`](amp/check_vocab_from_input.py)

Reports whether each dictionary word is in each decade's vocabulary. It reads only the `*-vocab.pkl` files, so it is fast.

- **Input:** `input.csv`, one word per line, no header.
- **Path to edit:** `path = "/data/zhicong/histwords/embeddings/CN/%s"`; set it to your `embeddings/chi-sim-all_sgns/%s`.
- **Output:** `output.csv`

```csv
word,1950s,1960s,1970s,1980s,1990s
孝子,True,True,True,True,True
孝顺,False,False,False,False,False
```

Words missing from any decade should be dropped or replaced before step 2 (see [Caveats](#caveats)).

### 2. Pairwise similarities: [`amp/data_collection_CSV.py`](amp/data_collection_CSV.py)

For every pair of categories, takes the Cartesian product of their words and records the cosine similarity in each decade.

- **Input:** `wordlist_v0.csv`, no header, two columns: category label, Chinese word.

  ```csv
  Independence,个性
  Independence,自己
  Need,需要
  ```

- **Path to edit:** `SequentialEmbedding.load("embeddings/CN", …)`; set it to `embeddings/chi-sim-all_sgns`.
- **Output:** `data.csv`, long format with one row per word pair per decade. The `word_pair` label encodes `CategoryA-CategoryB: wordA-wordB`.

  ```csv
  word_pair,year,cosine_similarity
  Independence-Interdependence: 个性-屈服,1970,0.238626
  ```

Number of rows = Σ over category pairs (|A| × |B|) × 5 decades. Category pairs come from `itertools.combinations`, so each unordered pair appears once and within-category pairs are excluded.

### 3. Corpus validity check: [`amp/compare_word_freqs_across_corpora.py`](amp/compare_word_freqs_across_corpora.py)

Checks that word frequencies in the Google Books corpus track those of other Chinese corpora. It takes the 1,000 most frequent non-numeric words in the Google corpus and correlates (Pearson and Spearman) their average frequency with relative frequencies in the corpora of the [BCC lexicon release](http://bcc.blcu.edu.cn/downloads/resources/BCC_LEX_Zh.zip).

- **Inputs** (replace the `DATA_PATH` placeholder):
  - `DATA_PATH/chi-sim-all/word_lists/full-all.pkl`: HistWords word list, ordered by frequency
  - `DATA_PATH/chi-sim-all/avg_freqs.pkl`: HistWords `{word: average frequency}`
  - `DATA_PATH/BCC_LEX_Zh_UTF-8/*_wordfreq.release_UTF-8.txt`: tab-separated `word<TAB>count`, one file per BCC corpus
- **Outputs:** `top_1000_words_in_google_and_freqs_in_all_corpora.csv` and `correlation_df.csv`

The pickles were written by Python 2, so the script loads them with `encoding="latin1"` and `encoding="bytes"` respectively.

### 4. Statistical analysis (R, on OSF)

The mixed-effects models live in the annotated R script on [OSF](https://osf.io/4phmk/), not in this repository. As described in the paper and on the project page:

1. Z-score cosine similarities **within each decade**, so that decade-level shifts in the similarity distribution do not masquerade as change.
2. For a target word *w*, individualism words *I* and collectivism words *C*, the relative similarity follows WEFAT:

   $$s(w) = \frac{\operatorname{mean}_{i \in I}\cos(w,i) - \operatorname{mean}_{c \in C}\cos(w,c)}{\operatorname{std}_{x \in I \cup C}\cos(w,x)}$$

3. Fit linear mixed-effects models with fixed effects for decade (1950s = 0 … 1990s = 4), individualism vs. collectivism and their interaction; random intercepts per word pair; autoregressive errors.

## Embedding API

All queries assume L2-normalised vectors (the default), so `similarity` is a dot product equal to cosine similarity.

**`SequentialEmbedding`** (`representations/sequentialembedding.py`)

| Method | Returns |
|---|---|
| `SequentialEmbedding.load(path, years)` | One `Embedding` per year, loaded from `{path}/{year}-w.npy` and `{path}/{year}-vocab.pkl` |
| `get_embed(year)` | The `Embedding` for one decade |
| `get_time_sims(w1, w2)` | `OrderedDict{year: cosine}` |
| `get_subembeds(words)` | A `SequentialEmbedding` restricted to `words` (OOV words dropped per decade) |
| `get_seq_closest(word, start_year, n=10)` | The `n` neighbours with the highest summed similarity across decades from `start_year` on |

**`Embedding`** (`representations/embedding.py`)

| Member | Returns |
|---|---|
| `m`, `iw`, `wi` | Vector matrix, index→word list, word→index dict |
| `word in emb` / `emb.oov(word)` | Vocabulary membership |
| `represent(w)` | Vector for `w`, or a zero vector (and an `OOV:` message) if absent |
| `similarity(w1, w2)` | Cosine similarity |
| `closest(w, n=10)` | `[(score, word), …]`, top `n` by cosine, including `w` itself |
| `get_subembed(words)` | `Embedding` over the in-vocabulary subset of `words` |

## Caveats

- **A similarity of 0.0 means missing, not orthogonal.** `represent()` returns a zero vector for out-of-vocabulary words, and any all-zero row gives the same result, so `similarity()` silently returns `0.0`. The sample output of `data_collection_CSV.py` shows such rows (for example `个性-屈服` in the 1950s and 1960s). Filter with step 1, or drop exact zeros, before Z-scoring; otherwise they distort the decade means and SDs.
- **Segmentation is fixed by the corpus.** Vocabulary items are Google Books Chinese tokens. Multi-character forms such as `私人的` or `孝顺` may be absent even when their parts are present; check coverage instead of assuming it.
- **Only part of the code is ported.** The query path above runs on Python 3. `get_seq_neighbour_set` (`dict.itervalues`) and `get_word_subembeds` (calls a missing `from_ordered_dict`) in `sequentialembedding.py`, and most of `googlengram/`, `coha/`, `sgns/`, `statutils/`, `vecanalysis/` and `viz/web/`, still contain Python 2 idioms.
- **Examples are English.** `example.py` and `example.sh` use the English-fiction embeddings, and `example.sh` calls `vecanalysis.ws_eval`, which is upstream code. For Chinese, use the [Quick start](#quick-start).
- **Coverage ends in 1999.** The released Chinese models stop at the 1990s; the paper explains why post-2000 Google Books data are not comparable.

## Citation

If you use the paper, its dictionaries or this code:

```bibtex
@article{hamamura2021individualism,
  title   = {Individualism with Chinese Characteristics? Discerning Cultural Shifts in China Using 50 Years of Printed Texts},
  author  = {Hamamura, Takeshi and Chen, Zhicong and Chan, Christian S. and Chen, Sylvia Xiaohua and Kobayashi, Tetsuro},
  journal = {American Psychologist},
  volume  = {76},
  number  = {6},
  pages   = {888--903},
  year    = {2021},
  doi     = {10.1037/amp0000840}
}
```

For the embeddings, also cite Hamilton, W. L., Leskovec, J., & Jurafsky, D. (2016). Diachronic word embeddings reveal statistical laws of semantic change. *Proceedings of ACL 2016*, 1489–1501. [arXiv:1605.09096](http://arxiv.org/abs/1605.09096)

## License and contact

Code is released under the Apache License 2.0 ([`license`](license)) and adapted from [HistWords](https://github.com/williamleif/histwords) by William Hamilton. The paper is © 2021 American Psychological Association.

Questions about the code or data: Zhicong Chen, [zcchen@nus.edu.sg](mailto:zcchen@nus.edu.sg).
