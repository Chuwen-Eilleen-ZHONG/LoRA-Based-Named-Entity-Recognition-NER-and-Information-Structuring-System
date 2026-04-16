# -*- coding: utf-8 -*-

import json
import re
import os
import torch
import random
import jieba
import numpy as np
from torch.utils.data import Dataset, DataLoader
import os
"""
数据加载
"""
os.chdir(r"E:\MyLLMminiProjects\Mini_ProjectI_LoRA_NER")

class DataGenerator:
    def __init__(self, data_path, config):
        self.config = config
        self.path = data_path
        self.vocab = load_vocab(config["vocab_path"])
        self.config["vocab_size"] = len(self.vocab)
        self.sentences = []
        self.schema = self.load_schema(config["schema_path"])
        self.load()

    def load(self):
        self.data = []
        with open(self.path, encoding="utf8") as f:
            segments = f.read().split("\n\n")  #这个segments就是文本，只不过它知道是以空行分开
            # 中 B - ORG
            # 国 I - ORG
            #
            # 对 O
            # 外 O
            # --》 \n\n：中间有一整行是空的，就是按照空行分
            # segments[0] = "中 B-ORG\n国 I-ORG"
            # segments[1] = "对 O\n外 O"
            for segment in segments: # "中 B-ORG\n国 I-ORG" #这个segement就是文本中的每一句话
                sentenece = []
                labels = []
                for line in segment.split("\n"): # "中 B-ORG"  #segement.split就是char+label，就是每一行
                                                # "国 I-ORG"
                    if line.strip() == "":
                        continue  # 如果这一行是空行（或只含空格），就跳过不处理。
                    char, label = line.split() #空白字符来切分
                    sentenece.append(char) # 光有char的没有label的一句话 ["中“，”国“，”多“，”美“，”丽“]
                    labels.append(self.schema[label])  #一一对应的label
                self.sentences.append("".join(sentenece))# self.sentences里面放的是sentence集合，sentences应该是["中国多美丽"，"华夏更精彩"] sentence本身的列表会被去掉
                input_ids = self.encode_sentence(sentenece)
                attention_mask_ids=self.attention_mask(input_ids)
                labels = self.padding(labels, -1)  # 为什么padding -1?因为0已经被用了
                self.data.append([torch.LongTensor(input_ids),torch.LongTensor(attention_mask_ids),torch.LongTensor(labels)])
        return

    def attention_mask(self,encodingsentence):
        sentence=[]
        for i in range(len(encodingsentence)):
            if encodingsentence[i]!=0:
                sentence.append(1)
            else:
                sentence.append(0)
        return sentence


    def encode_sentence(self, text, padding=True):
        input_id = []
        if self.config["vocab_path"] == "words.txt":
            for word in jieba.cut(text):
                input_id.append(self.vocab.get(word, self.vocab["[UNK]"]))
        else:
            for char in text:
                input_id.append(self.vocab.get(char, self.vocab["[UNK]"]))
        if padding:
            input_id = self.padding(input_id)
        return input_id

    #补齐或截断输入的序列，使其可以在一个batch内运算
    def padding(self, input_id, pad_token=0):
        input_id = input_id[:self.config["max_length"]]
        input_id += [pad_token] * (self.config["max_length"] - len(input_id))
        return input_id

    # def attention_mask(self, input_id, pad_token=0):


    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

    def load_schema(self, path):
        with open(path, encoding="utf8") as f:
            return json.load(f)

#加载字表或词表
def load_vocab(vocab_path):
    token_dict = {}
    with open(vocab_path, encoding="utf8") as f: # open bert的词典
        for index, line in enumerate(f):
            token = line.strip()
            token_dict[token] = index  #0留给padding位置，所以从1开始 这个好像不需要+1了，因为bert里头第一个就是pad
    return token_dict

#用torch自带的DataLoader类封装数据
def load_data(data_path, config, shuffle=True):
    dg = DataGenerator(data_path, config)
    dl = DataLoader(dg, batch_size=config["batch_size"], shuffle=shuffle)
    return dl



if __name__ == "__main__":
    from config import Config
    dg = DataGenerator(r"D:\AImodel\Assignment\W9_序列标注\week9 序列标注问题\week9 序列标注问题\ner\ner_data\train", Config)

