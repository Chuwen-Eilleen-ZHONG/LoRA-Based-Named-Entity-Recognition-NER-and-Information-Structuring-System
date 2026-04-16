# LoRA-Based Named Entity Recognition and Information Structuring System

A lightweight and efficient Named Entity Recognition (NER) and information structuring system built under limited consumer-grade GPU resources.  
This project focuses on fine-tuning a high-performance news-domain NER model with **LoRA**, and validating a practical solution for **resource-constrained individual developers**.

## Overview

In real-world news text processing, raw text is highly unstructured, while downstream applications such as information retrieval, knowledge graph construction, and structured analytics require clean and queryable entity data.  

This project aims to build a **high-accuracy, low-resource NER pipeline** for news text under constrained hardware conditions.  
To achieve this, I designed a complete workflow covering:

- annotated corpus construction
- parameter-efficient model fine-tuning
- entity extraction and decoding
- structured output generation

The final system successfully delivered a deployable NER model with strong performance on core entity categories, while significantly reducing training memory usage through LoRA.

## Project Challenge

The main challenge of this project was:

- to deliver a **high-precision named entity recognition model**
- under the **strict resource constraints of a personal consumer GPU**
- while keeping the solution practical for future deployment and extension

Compared with full-parameter fine-tuning, the project needed a more efficient approach that could balance:

- model performance
- memory consumption
- training cost
- reproducibility for individual developers

## Solution

### 1. Data Engineering

To support model training, I constructed a news-domain annotated corpus with approximately **70,000 labeled samples**.

Key work included:

- defining the entity labeling scheme
- organizing annotated training data
- preparing data for sequence labeling tasks
- standardizing input format for model training and evaluation

### 2. Model Design

The final model architecture is based on:

- **BERT**
- **CRF**
- **LoRA**

Specifically:

- **BERT** is used as the contextual encoder
- **CRF** is used for sequence-level label decoding
- **LoRA** is applied for parameter-efficient fine-tuning

To reduce training cost, LoRA adapters were inserted into:

- **Self-Attention layers**
- **Feed-Forward Network (FFN) layers**

This made it possible to adapt the model at very low computational cost while preserving strong recognition performance.

### 3. Efficient Fine-Tuning Strategy

Instead of updating the full model parameters, this project uses **low-rank adaptation** to fine-tune only a small set of trainable parameters.

This strategy helped achieve:

- lower GPU memory usage
- lower fine-tuning cost
- better feasibility for personal hardware environments
- easier adaptation to similar structured information extraction tasks

## Results

The project successfully delivered a high-accuracy NER model for news text.

### Model Performance

- **Micro-F1: 0.85**
- **Core entity category F1: ≥ 0.80**

### Efficiency Improvement

With the LoRA-based fine-tuning strategy:

- GPU memory usage decreased by **31%**
- training memory was reduced from **5.5 GB** to **3.8 GB**

These results validate an effective approach for building and fine-tuning NLP models in **resource-limited personal development settings**.

## Key Takeaways

This project demonstrates that:

- high-quality NER systems can still be built under limited hardware conditions
- LoRA is a practical solution for parameter-efficient fine-tuning in sequence labeling tasks
- structured information extraction can serve as an important intermediate layer for downstream systems such as:
  - knowledge graphs
  - retrieval systems
  - information analytics pipelines

## Tech Stack

- Python
- PyTorch
- BERT
- CRF
- LoRA / PEFT
- News-domain annotated corpus

## Potential Applications

This system can be extended to support:

- structured news information extraction
- entity-centric retrieval
- knowledge graph preprocessing
- downstream NLP pipelines requiring structured entity outputs

## Author

Personal Project  
**Jan 2026**
