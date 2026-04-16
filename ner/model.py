# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torchcrf import CRF
import os
from transformers import BertModel
"""
建立网络模型结构
"""
os.chdir(r"E:\MyLLMminiProjects\Mini_ProjectI_LoRA_NER")

class TorchModel(nn.Module):
    def __init__(self, config):
        super(TorchModel, self).__init__()
        hidden_size = config["hidden_size"]
        vocab_size = config["vocab_size"] + 1
        max_length = config["max_length"]
        class_num = config["class_num"]
        self.num_layers = config["num_layers"]
        # self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        # self.layer = nn.LSTM(hidden_size, hidden_size, batch_first=True, bidirectional=True, num_layers=num_layers)
        self.bert=BertModel.from_pretrained(r"D:\AImodel\Assignment\W6_LanguageModel\W6_LMandPT\Week6\week6_LanguageModelandPreTrain\Afternoon\models\google-bert\bert-base-chinese")
        self.classify = nn.Linear(hidden_size, class_num)
        self.crf_layer = CRF(class_num, batch_first=True)
        self.use_crf = config["use_crf"]
        self.loss = torch.nn.CrossEntropyLoss(ignore_index=-1)  #loss采用交叉熵损失

    #当输入真实标签，返回loss值；无真实标签，返回预测值
    def forward(self, x,attention_mask=None, target=None):
        # x = self.embedding(x)  #input shape:(batch_size, sen_len)
        # x, _ = self.layer(x)      #input shape:(batch_size, sen_len, hidden_size * 2)
        out=self.bert(x,
                      attention_mask=attention_mask,
                      output_hidden_states=True,
                      return_dict=True)
        last_hidden_state = out.hidden_states[-self.num_layers:]
        x=torch.stack(last_hidden_state,dim=0).mean(dim=0)  # [B,L,H]  stack-->[num_layers,B,L,H]  -> #然后对这四层求平均，得到一个“融合多层信息”的表示。
        predict= self.classify(x)

        if target is not None:
            if self.use_crf:
                mask = target.gt(-1) #这一步和ignore_index=-1是一个意思其实，就是padding的-1并不参与loss计算
                return - self.crf_layer(predict, target, mask, reduction="mean") # 得到的是这个 batch 的平均 loss。
            else:
                #(number, class_num), (number)
                return self.loss(predict.view(-1, predict.shape[-1]), target.view(-1))
        else:
            if self.use_crf:
                return self.crf_layer.decode(predict)
            else:
                return predict


def choose_optimizer(config, model):
    optimizer = config["optimizer"]
    learning_rate = config["learning_rate"]
    if optimizer == "adam":
        return Adam(model.parameters(), lr=learning_rate)
    elif optimizer == "sgd":
        return SGD(model.parameters(), lr=learning_rate)


if __name__ == "__main__":
    from config import Config
    from loader import DataGenerator
    _ = DataGenerator(r"E:\MyLLMminiProjects\Mini_ProjectI_LoRA_NER\ner\ner_data\train", Config)

    model = TorchModel(Config)
    # x: (B=2, L=7)，必须是 LongTensor
    x = torch.LongTensor([
        [2, 5, 6, 7, 9, 10, 12],
        [5, 6, 14, 15, 2, 5, 6]
    ])
    # target: (B=2, L=7)，每个位置一个标签id；padding位置用 -1（如需要）
    target = torch.LongTensor([
        [0, 1, 2, 3, 4, 5, 6],
        [8, 8, 1, 5, 8, -1, -1]
    ])
    loss = model(x, target=target)
    # print(loss)
    print(model.state_dict().keys())
