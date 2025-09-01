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
MODEL_SAVE_PATH = 'C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 4/turn2/model/best_model.pt'
LOG_FILE_PATH = 'C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 4/turn2/outputs/training_logs.json'
PLOTS_DIR = 'C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 4/turn2/outputs/plots'
TOKENIZER_NAME = "openai-community/openai-gpt"
DEVICE = "cuda"  # or "cpu"

def calculate_bleu(preds, targets, tokenizer):
    scores = []
    for pred, target in zip(preds, targets):
        pred_text = tokenizer.decode(pred, skip_special_tokens=True)
        target_text = tokenizer.decode(target, skip_special_tokens=True)
        reference = nltk.word_tokenize(target_text)
        candidate = nltk.word_tokenize(pred_text)
        score = sentence_bleu([reference], candidate, weights=(0.5, 0.5))
        scores.append(score)
    return np.mean(scores)

def train_epoch(model, dataloader, optimizer, loss_fn, tokenizer):
    model.train()
    total_loss = 0
    for src_ids, tgt_ids in dataloader:
        src_ids, tgt_ids = src_ids.to(DEVICE), tgt_ids.to(DEVICE)

        # Prepare decoder input and target (shifted)
        decoder_input = tgt_ids[:, :-1]
        decoder_target = tgt_ids[:, 1:]

        optimizer.zero_grad()
        output = model(src_ids, decoder_input)

        # Compute loss
        loss = loss_fn(output.view(-1, output.size(-1)), decoder_target.reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate_epoch(model, dataloader, loss_fn, tokenizer):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for src_ids, tgt_ids in dataloader:
            src_ids, tgt_ids = src_ids.to(DEVICE), tgt_ids.to(DEVICE)

            decoder_input = tgt_ids[:, :-1]
            decoder_target = tgt_ids[:, 1:]

            output = model(src_ids, decoder_input)

            loss = loss_fn(output.view(-1, output.size(-1)), decoder_target.reshape(-1))
            total_loss += loss.item()

            pred_tokens = output.argmax(dim=-1)
            all_preds.extend(pred_tokens.cpu())
            all_targets.extend(decoder_target.cpu())

    perplexity = np.exp(total_loss / len(dataloader))
    bleu = calculate_bleu(all_preds, all_targets, tokenizer)
    return total_loss / len(dataloader), perplexity, bleu


def plot_metric(metric, values, title, out_dir):
    plt.figure()
    plt.plot(values, marker='o', label=metric)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.grid(True)
    plt.legend()
    save_path = os.path.join(out_dir, f"{metric}.png")
    plt.savefig(save_path)
    plt.show()