#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Author: Zhicong Chen
@Email: zhicong.chen@my.cityu.edu.hk
"""

import pandas as pd
import numpy as np
import pickle

# read word list from the input file
word_list = pd.read_csv("input.csv", names=["word"])["word"].values
print("word list: ", word_list)

word_availability = []
for word in word_list:
    row = [word]

    for year in [1950, 1960, 1970, 1980, 1990]:
        # specify the path of the dumped files
        path = "/data/zhicong/histwords/embeddings/CN/%s" % year
        # iw is a list of words, i.e. the vocabulary, which acts as the index of the word vector matrix
        iw = pickle.load(open(path + "-vocab.pkl", "rb"))
        # mat is an matrix containing all the word vectors, indexed by iw, which is not used in this program
        # mat = np.load(path + "-w.npy", mmap_mode="c")
        row.append(word in iw)
    
    word_availability.append(row)
# print(word_availability)

df = pd.DataFrame(word_availability, columns=["word", "1950s", "1960s", "1970s", "1980s", "1990s"])
print(df)

df.to_csv("output.csv", index=False)

# output (printed in the console):
# word list:  ['孝子' '孝顺' '个性' '自己' '私人的']
#   word  1950s  1960s  1970s  1980s  1990s
# 0   孝子   True   True   True   True   True
# 1   孝顺  False  False  False  False  False
# 2   个性   True   True   True   True   True
# 3   自己   True   True   True   True   True
# 4  私人的  False  False  False  False  False

# output (written in the csv file):
# word,1950s,1960s,1970s,1980s,1990s
# 孝子,True,True,True,True,True
# 孝顺,False,False,False,False,False
# 个性,True,True,True,True,True
# 自己,True,True,True,True,True
# 私人的,False,False,False,False,False
