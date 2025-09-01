import torch
from transformers import AutoTokenizer
from MSDS24036_MuhammadBilal_04_Task1 import TransformerModel

MAX_LEN = 256
MODEL_SAVE_PATH = 'C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 4/turn2/model/best_model.pt'
TOKENIZER_NAME = "openai-community/openai-gpt"
DEVICE = "cuda"

def generate_answer(question, model, tokenizer, max_len=100):
    model.eval()
    with torch.no_grad():
        # Encode the source question
        src = tokenizer(question, return_tensors='pt', padding='max_length', truncation=True, max_length=MAX_LEN).input_ids.to(DEVICE)
        memory = model.encoder(model.pos_encoder(model.embedding(src)))

        # Use <Bilal_MSDS24036> as the starting token
        start_token = "<Bilal_MSDS24036>"
        end_token = "</Bilal_MSDS24036>"
        start_token_id = tokenizer.encode(start_token, add_special_tokens=False)[0]
        end_token_id = tokenizer.encode(end_token, add_special_tokens=False)[0]

        generated = torch.full((1, 1), start_token_id, dtype=torch.long).to(DEVICE)

        for _ in range(max_len):
            tgt_emb = model.pos_encoder(model.embedding(generated))
            tgt_mask = model.generate_square_subsequent_mask(generated.size(1)).to(DEVICE)
            out = model.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
            logits = model.fc_out(out[:, -1, :])
            next_token = torch.argmax(logits, dim=-1).unsqueeze(0)
            generated = torch.cat((generated, next_token), dim=1)

            if next_token.item() == end_token_id:
                break

        return tokenizer.decode(generated[0], skip_special_tokens=True)

def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

    vocab_size = len(tokenizer)
    model = TransformerModel(vocab_size=vocab_size).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))

    while True:
        user_input = input("Enter your question (title + body):\n")
        if not user_input.strip():
            break
        answer = generate_answer(user_input, model, tokenizer)
        print("\nGenerated Answer:\n", answer)

if __name__ == "__main__":
    main()