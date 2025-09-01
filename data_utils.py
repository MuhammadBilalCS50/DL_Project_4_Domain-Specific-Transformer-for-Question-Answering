import pandas as pd
import re
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
import torch
import torch.nn as nn
import math
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import nltk
from nltk.translate.bleu_score import sentence_bleu
import os
import json
import matplotlib.pyplot as plt

nltk.download('punkt')

# configurations
BATCH_SIZE = 16
MAX_LEN = 256
EPOCHS = 20
LEARNING_RATE = 5e-5
MODEL_SAVE_PATH = 'C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 4/model/best_model.pt'
LOG_FILE_PATH = 'C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 4/outputs/training_logs.json'
PLOTS_DIR = 'C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 4/outputs/plots'
TOKENIZER_NAME = "openai-community/openai-gpt"
DEVICE = "cuda"  # or "cpu"



#data_preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)  # remove HTML tags
    text = re.sub(r'```[\s\S]*?```', '[code]', text)  # replace code blocks
    text = re.sub(r'[^a-zA-Z0-9\s\[\]]', '', text)  # remove special characters
    return text

def load_and_preprocess_data(q_path, a_path, sample_size=20000, user_token="Bilal_MSDS24036"):
    # Load required columns
    questions = pd.read_csv(q_path, encoding="latin1")[['Id', 'Title', 'Body']]
    answers = pd.read_csv(a_path, encoding="latin1")[['ParentId', 'Body']]

    # Merge on question Id = answer ParentId
    merged = questions.merge(answers, left_on='Id', right_on='ParentId', suffixes=('_q', '_a')).dropna()

    if merged.empty:
        raise ValueError("No matching question-answer pairs found. Check if ParentId actually matches Id.")

    # Limit sample size
    sample_n = min(sample_size, len(merged))
    merged = merged.sample(n=sample_n, random_state=42)

    # Combine title and body as question input
    merged['input'] = (merged['Title'] + " " + merged['Body_q']).apply(clean_text)
    merged['target'] = merged['Body_a'].apply(lambda x: f"<{user_token}> {clean_text(x)} </{user_token}>")

    # Final dataset
    merged = merged[['input', 'target']]

    # Train / validation / test split
    train, temp = train_test_split(merged, test_size=0.2, random_state=42)
    val, test = train_test_split(temp, test_size=0.5, random_state=42)

    return train, val, test



#tokenizer_loader
def get_tokenizer(tokenizer_name):
    return AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)


class QADataset(Dataset):
    def __init__(self, df, tokenizer):
        self.tokenizer = tokenizer
        self.inputs = df['input'].tolist()
        self.targets = df['target'].tolist()

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        input_enc = self.tokenizer(self.inputs[idx], padding='max_length', truncation=True, max_length=MAX_LEN, return_tensors='pt')
        target_enc = self.tokenizer(self.targets[idx], padding='max_length', truncation=True, max_length=MAX_LEN, return_tensors='pt')
        return input_enc['input_ids'].squeeze(0), target_enc['input_ids'].squeeze(0)

