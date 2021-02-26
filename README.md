# Word Embeddings for Historical Text

Python scripts for [Individualism with Chinese characteristics? Discerning cultural shifts in China using 50 years of printed texts](https://osf.io/4phmk/) under the directory of [/amp/](https://github.com/zhicongchen/histwords/tree/master/amp):

`check_vocab_from_input.py` inputs a word list copied from dictionaries, checks each word's availability, and append this information to the wordlist information.

`compare_word_freqs_across_corpora.py` calculates the correlations between frequencies of top 1000 words in Google corpus and those in other five corpora in BCC corpus.

`data_collection_CSV.py` takes the wordlist as input and obtains word similarly for all combinations of words.

All other codes are adapted for compatibility with Python 3.7 from the [HistWords](http://nlp.stanford.edu/projects/histwords) project by William Hamilton (wleif@stanford.edu). Pre-trained word2vec (SGNS) historical word vectors for Simplified Chinese can be downloaded [here](http://snap.stanford.edu/historical_embeddings/chi-sim-all_sgns.zip). The word embeddings are constructed according to [this paper](http://arxiv.org/abs/1605.09096).

Author: Zhicong Chen (zhicong.chen@my.cityu.edu.hk)

