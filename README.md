# Transformer-Based Stack Overflow Answer Generator

This project implements a custom Transformer model (from scratch) for text generation on a Stack Overflow Q&A dataset.

## 📁 Files

- `MSDS24036_MuhammadBilal_04_Task1.py`: Main training script, model definition, preprocessing, and evaluation.
- `test_eval.py`: Inference script for generating answers to input questions.
- `requirements.txt`: Dependencies to run the code.

## ⚙️ Requirements

Install all required packages:

```bash
pip install -r requirements.txt
```

## 🧪 Execution Instructions

### Step 1: Dataset
Place your dataset files in a directory, e.g.:
```
Assignment 4/dataset/
├── Questions.csv
├── Answers.csv
```

### Step 2: Train the Model

Run the training script:

```bash
python MSDS24036_MuhammadBilal_04_Task1.py
```

This will:
- Preprocess and tokenize the dataset
- Train a transformer model
- Save the best model and generate evaluation plots

### Step 3: Generate Answers

Use the interactive script:

```bash
python test_eval.py
```

It will prompt you to enter a question (title + body), and the model will generate an answer.

## 📈 Output

Training metrics (loss, perplexity, BLEU) will be saved to `outputs/` and visualized using Matplotlib.

## 📌 Notes

- Model is built from scratch using PyTorch and includes embeddings, positional encoding, multi-head attention, and transformer encoder layers.
- Tokenizer is from HuggingFace (GPT tokenizer with custom `[PAD]` token added).