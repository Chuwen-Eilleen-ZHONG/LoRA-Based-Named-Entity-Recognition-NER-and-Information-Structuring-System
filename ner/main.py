# -*- coding: utf-8 -*-

import torch
import os
import random
import numpy as np
import logging
from config import Config
from model import TorchModel, choose_optimizer
from evaluate import Evaluator
from loader import load_data
from peft import get_peft_model,LoraConfig,PromptTuningConfig

logging.basicConfig(level = logging.INFO,format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

"""
模型训练主程序
"""

def main(config):
    #创建保存模型的目录
    if not os.path.isdir(config["model_path"]):
        os.mkdir(config["model_path"])
    #加载训练数据
    train_data = load_data(config["train_data_path"], config)
    #加载模型
    model = TorchModel(config)
    # 标识是否使用gpu
    # cuda_flag = torch.cuda.is_available()
    # if cuda_flag:
    #     logger.info("gpu可以使用，迁移模型至gpu")
    #     model = model.cuda()
    #加载优化器
    tuning_tactics=config["tuning_tactics"]
    if tuning_tactics =="lora_tuning":
        peft_config=LoraConfig(
            r=8,
            lora_alpha=32,  # 算的时候一起算，改的时候只改 LoRA。
            target_modules=["query", "value"],
            lora_dropout=0.1
        )
    else:
        peft_config=PromptTuningConfig(task_type="SEQ_CLS", num_virtual_tokens=10)

    model=get_peft_model(model,peft_config)

    if tuning_tactics == "lora_tuning":
        # lora配置会冻结原始模型中的所有层的权重，不允许其反传梯度
        # 但是事实上我们希望最后一个线性层照常训练，只是bert部分被冻结，所以需要手动设置
        # 解冻 classify
        for p in model.classify.parameters():
            p.requires_grad = True

        # 如果你用 CRF，也建议解冻
        for p in model.crf_layer.parameters():
            p.requires_grad = True

    optimizer = choose_optimizer(config, model)
    #加载效果测试类
    evaluator = Evaluator(config, model, logger)
    #训练
    for epoch in range(config["epoch"]):
        epoch += 1
        model.train()
        logger.info("epoch %d begin" % epoch)
        train_loss = []
        for index, batch_data in enumerate(train_data):
            optimizer.zero_grad()
            # if cuda_flag:
            #     batch_data = [d.cuda() for d in batch_data]
            input_id, attention_mask, labels = batch_data   #输入变化时这里需要修改，比如多输入，多输出的情况
            loss = model(input_id, attention_mask,labels)
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())
            if index % int(len(train_data) / 2) == 0:
                logger.info("batch loss %f" % loss)
        logger.info("epoch average loss: %f" % np.mean(train_loss))
        evaluator.eval(epoch)
    model_path = os.path.join(config["model_path"], "%s.pth" % tuning_tactics)
    # torch.save(model.state_dict(), model_path)
    save_tunable_parameters(model, model_path)  # 保存模型权重
    return model, train_data

def save_tunable_parameters(model, path):
    saved_params = {}
    for k, v in model.named_parameters():
        if v.requires_grad:
            saved_params[k] = v.to("cpu") # 而是用同一个键 k，把在cpu上更新过后的v存进字典
    torch.save(saved_params, path)


if __name__ == "__main__":
    model, train_data = main(Config)
