#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Author: Zhicong Chen
@Email: zhicong.chen@my.cityu.edu.hk
"""

"""
inputs
"""
# A = ['个性','自己','独特']
# B = ['需要', '必要','前提']

import pandas as pd
df = pd.read_csv("wordlist_v0.csv", names=["EN", "CN"])

# store the word list into a dict object
# key: EN word
# value: list of CN words, corresponding to the EN word
from_EN_to_CN = {}
for group, group_df in df.groupby("EN"):
    from_EN_to_CN[group] = list(group_df["CN"].values)

print(from_EN_to_CN)

"""
output
{'Independence': ['个性', '自己', '独特'], 'Interdependence': ['屈服', '共享', '社区', '和谐'], 'Need': ['需要', '必要', '前提'], 'Status & Achievement': ['级别', '地位', '声望', '声誉']}
"""
 
"""
histwords
"""

from representations.sequentialembedding import SequentialEmbedding
ch_embeddings = SequentialEmbedding.load("embeddings/CN", range(1950, 2000, 10))

# get the similarity coefficient between all words in lists A & B, A & C, B & C, and so on
data = []

from itertools import combinations, product
# 1. make combinations between every EN words
for A, B in list(combinations(from_EN_to_CN.keys(), 2)):
    # 2. product the lists of the corresponding CN words
    for A_word, B_word in list(product(from_EN_to_CN[A], from_EN_to_CN[B])):
        # output for debug
        # print("%s-%s: %s-%s" % (A, B, A_word, B_word))
        # 3. get similarity coefficient of each pair of word
        time_sims = ch_embeddings.get_time_sims(A_word, B_word)
        for year, sim in time_sims.items():
            data.append(["%s-%s: %s-%s" % (A, B, A_word, B_word), year, sim])

# print(data)
df = pd.DataFrame(data, columns=["word_pair", "year", "cosine_similarity"])
print(df)

df.to_csv("data.csv", index=False)

"""
output
                               word_pair  year  cosine_similarity
0    Independence-Interdependence: 个性-屈服  1950           0.000000
1    Independence-Interdependence: 个性-屈服  1960           0.000000
2    Independence-Interdependence: 个性-屈服  1970           0.238626
3    Independence-Interdependence: 个性-屈服  1980           0.167765
4    Independence-Interdependence: 个性-屈服  1990           0.098193
..                                   ...   ...                ...
360     Need-Status & Achievement: 前提-声誉  1950           0.000000
361     Need-Status & Achievement: 前提-声誉  1960           0.000000
362     Need-Status & Achievement: 前提-声誉  1970           0.000000
363     Need-Status & Achievement: 前提-声誉  1980           0.140390
364     Need-Status & Achievement: 前提-声誉  1990           0.135870

[365 rows x 3 columns]
"""