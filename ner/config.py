# -*- coding: utf-8 -*-

"""
配置参数信息
"""

Config = {
    "model_path": "model_output",
    "schema_path": "ner_data/schema.json",
    "train_data_path": r"E:\MyLLMminiProjects\Mini_ProjectI_LoRA_NER\ner\ner_data\train",
    "valid_data_path": r"E:\MyLLMminiProjects\Mini_ProjectI_LoRA_NER\ner\ner_data\test",
    "vocab_path":r"E:\MyLLMminiProjects\Mini_ProjectI_LoRA_NER\ner\chars.txt",
    "max_length": 100,
    "hidden_size": 768,
    "num_layers": 2,
    "epoch": 4,
    "batch_size": 16,
    "optimizer": "adam",
    "learning_rate": 1e-4,
    "use_crf": True,
    "class_num": 9,
    "tuning_tactics":"lora_tuning",
    "bert_path": r"D:\AImodel\Assignment\W6_LanguageModel\W6_LMandPT\Week6\week6_LanguageModelandPreTrain\Afternoon\models\google-bert\bert-base-chinese"
}

