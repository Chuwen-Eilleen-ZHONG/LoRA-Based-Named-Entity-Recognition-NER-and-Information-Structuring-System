import torch
import re
import numpy as np
from collections import defaultdict
from loader import load_data
from config import Config
from loader import load_vocab
from peft import LoraConfig,get_peft_model

# 输入一句话，预测出这句话中的实体有积累分别是什么

class Predictor:
    def __init__(self,config,model):
        self.config = config
        self.model=model
        self.vocab=load_vocab(config['vocab_path'])
        self.model.eval()

    def encoding(self,text):
        sentence=[]
        for char in text:
            sentence.append(self.vocab.get(char,self.vocab['[UNK]']))
        return self.padding(sentence,0)

    def padding(self,sentence,pad_token=0):
        sentence=sentence[:self.config['max_length']]
        sentence+=[pad_token]*(self.config['max_length']-len(sentence))
        return sentence

    def attention_mask(self,encodingsentence):
        sentence=[1 if x!=0 else 0 for x in encodingsentence]
        return sentence

    def predict(self,text):
        input_id=self.encoding(text)
        with torch.no_grad():
            if self.config["use_crf"]:
                y_pred = self.model(
                    torch.LongTensor([input_id]),
                    attention_mask=torch.tensor([self.attention_mask(input_id)], dtype=torch.long)
                )
                predict_dic=self.decoding(text,y_pred[0])
        return predict_dic


    def decoding(self,text,label):
        label="".join([str(x) for x in label[:len(text)]])
        res=defaultdict(list)
        for Location in re.finditer("04+",label):
            s,e=Location.span()
            res["Location"].append(text[s:e])
        for ORGANIZATION in re.finditer("15+",label):
            s, e = ORGANIZATION.span()
            res["Organization"].append(text[s:e])
        for PERSON in re.finditer("26+",label):
            s,e=PERSON.span()
            res["Person"].append(text[s:e])
        for Time in re.finditer("37+",label):
            s,e=Time.span()
            res["TIME"].append(text[s:e])
        return res

if __name__ == '__main__':
    from config import Config
    from model import TorchModel
    from loader import load_vocab
    vocab=load_vocab(Config['vocab_path'])
    Config["vocab_size"]=len(vocab)

    model=TorchModel(Config)
    tuning_tactics=Config["tuning_tactics"]
    if tuning_tactics=="lora_tuning":
        peft_config=LoraConfig(
            r=8,
            lora_alpha=32,
            target_modules=["query", "value"],
            lora_dropout=0.1
        )
    model=get_peft_model(model,peft_config)
    state_dict=model.state_dict()\

    if tuning_tactics == "lora_tuning":
        loaded_weight = torch.load(r'D:\AImodel\Assignment\W9_序列标注\week9 序列标注问题\week9 序列标注问题\ner\model_output\lora_tuning.pth')
    state_dict.update(loaded_weight)
    model.load_state_dict(state_dict)

    # state_dic=torch.load(r"D:\AImodel\Assignment\W9_序列标注\week9 序列标注问题\week9 序列标注问题\ner\model_output\epoch_4.pth")
    # model.load_state_dict(state_dic)
    model.eval()

    yourinput=input("请输入你想说的话：")
    output=Predictor(Config,model).predict(yourinput)
    print(f"可以找到的实体类别以及实体分别为：{output}")







