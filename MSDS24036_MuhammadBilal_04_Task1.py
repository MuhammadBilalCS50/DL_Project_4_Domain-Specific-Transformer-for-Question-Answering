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


#transformer
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        for pos in range(max_len):
            for i in range(0, d_model, 2):
                pe[pos, i] = math.sin(pos / (10000 ** ((2 * i) / d_model)))
                if i + 1 < d_model:
                    pe[pos, i + 1] = math.cos(pos / (10000 ** ((2 * i) / d_model)))
        self.pe = pe.unsqueeze(0)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)].to(x.device)

class TransformerModel(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=4, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        # Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        # Decoder
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)

        # Output projection
        self.fc_out = nn.Linear(d_model, vocab_size)

    def generate_square_subsequent_mask(self, sz):
        return torch.triu(torch.ones(sz, sz) * float('-inf'), diagonal=1)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None, src_key_padding_mask=None, tgt_key_padding_mask=None):
        src_emb = self.embedding(src)
        src_emb = self.pos_encoder(src_emb)

        tgt_emb = self.embedding(tgt)
        tgt_emb = self.pos_encoder(tgt_emb)

        memory = self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        # Auto-generate causal mask if not provided
        if tgt_mask is None:
            seq_len = tgt.size(1)
            tgt_mask = self.generate_square_subsequent_mask(seq_len).to(tgt.device)

        output = self.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        )
        return self.fc_out(output)


#train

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

def main():
    train_df, val_df, _ = load_and_preprocess_data("C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 4/dataset/Questions.csv", "C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 4/dataset/Answers.csv")
    tokenizer = get_tokenizer(TOKENIZER_NAME)
    # Use the EOS token as padding token
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    print("Pad token:", tokenizer.pad_token)
    print("Pad token ID:", tokenizer.pad_token_id)

    vocab_size = len(tokenizer)


    train_data = QADataset(train_df, tokenizer)
    val_data = QADataset(val_df, tokenizer)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

    model = TransformerModel(vocab_size=vocab_size).to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    best_val_loss = float('inf')
    patience, patience_counter = 3, 0

    train_losses, val_losses = [], []
    val_bleus, val_perplexities = [], []


    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, tokenizer)
        val_loss, val_perplexity, val_bleu = evaluate_epoch(model, val_loader, loss_fn, tokenizer)
        scheduler.step()

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Perplexity: {val_perplexity:.2f} | BLEU: {val_bleu:.4f}")

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_perplexities.append(val_perplexity)
        val_bleus.append(val_bleu)

        # Early Stopping + Checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print("Model checkpoint saved!")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    with open(LOG_FILE_PATH, "w") as f:
        json.dump({
            "train_loss": train_losses,
            "val_loss": val_losses,
            "val_bleu": val_bleus,
            "val_perplexity": val_perplexities
        }, f)

    with open(LOG_FILE_PATH, "r") as f:
        logs = json.load(f)

    plot_metric("train_loss", logs["train_loss"], "Training Loss", PLOTS_DIR)
    plot_metric("val_loss", logs["val_loss"], "Validation Loss", PLOTS_DIR)
    plot_metric("val_perplexity", logs["val_perplexity"], "Validation Perplexity", PLOTS_DIR)
    plot_metric("val_bleu", logs["val_bleu"], "Validation BLEU Score", PLOTS_DIR)

if __name__ == "__main__":
    main()
