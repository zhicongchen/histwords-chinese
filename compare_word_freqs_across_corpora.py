#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Author: Zhicong Chen
@Email: zhicong.chen@my.cityu.edu.hk
"""

import pandas as pd
import pickle
from glob import glob

# Data is downloaded from here: http://snap.stanford.edu/historical_embeddings/chi-sim-all_sgns.zip
# Data description: https://nlp.stanford.edu/projects/histwords/data_description.html

# Retrieve top 1000 words from Google corpus
fp = open("DATA_PATH/chi-sim-all/word_lists/full-all.pkl", "rb")
word_list_full_all = pickle.load(fp, encoding="latin1")
word_list_full_all_df = pd.DataFrame(word_list_full_all, columns=["word"])
word_list_full_all_df = word_list_full_all_df[word_list_full_all_df["word"].apply(
    lambda x: False if x.isdigit() else True # drop numbers
)]
word_list_full_all_1000_df = word_list_full_all_df.head(1000)

# Retrieve average frequency of words in Google corpus
with open('DATA_PATH/chi-sim-all/avg_freqs.pkl', 'rb') as fp:
    avg_freqs = pickle.load(fp, encoding="bytes") 
avg_freqs_df = pd.DataFrame(avg_freqs.items(), columns=["word", "freq"]).sort_values(by="freq", ascending=False)

# Get average frequency of the top 1000 words
df = word_list_full_all_1000_df.merge(avg_freqs_df, how="left").rename({"freq": "google"}, axis=1)

# Retrieve word frequencies in BCC corpus
# Data is downloaded from here: http://bcc.blcu.edu.cn/downloads/resources/BCC_LEX_Zh.zip
for filename in sorted(glob("DATA_PATH/BCC_LEX_Zh_UTF-8/*_wordfreq.release_UTF-8.txt")):
    label = filename.split("/")[-1].split("_")[0]
    print(filename, label)
    tmp_df = pd.read_csv(
        "DATA_PATH/BCC_LEX_Zh_UTF-8/%s_wordfreq.release_UTF-8.txt" % label, 
        sep="\t", 
        names=["word", "freq"]
    )
    tmp_df["freq"] = tmp_df["freq"]/tmp_df["freq"].sum()
    df = df.merge(tmp_df, how="left").rename({"freq": label}, axis=1)

df.to_csv("top_1000_words_in_google_and_freqs_in_all_corpora.csv", index=False)

# Calculate the correlations
corr_df = df.corr(method="pearson")[["google"]].rename({"google": "pearson"}, axis=1)
corr_df["spearman"] = df.corr(method="spearman")["google"]
# corr_df["kendall"] = df.corr(method="kendall")["google"]
corr_df = corr_df.sort_values(by="pearson", ascending=False)
corr_df.to_csv("correlation_df.csv")

