
import math
import random
import re
import numpy as np
from collections import Counter
from pathlib import Path
from hazm import *
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from hazm import Normalizer, WordTokenizer , sentence_tokenizer 
from hazm import Lemmatizer
import torch.nn.functional as F
from tqdm import tqdm

SEED = 2026
DATA_PATH = Path(__file__).with_name('saadi.txt')
SEQ_LEN = 25
BATCH_SIZE = 32
EMBED_DIM = 100
HIDDEN_DIM = 256
EPOCHS = 20
LEARNING_RATE = 0.0001
MIN_FREQ = 2
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
WINDOWSIZE = 3
NUM_NEGATIVE_SAMPLES = 5
random.seed(SEED)
torch.manual_seed(SEED)

normalizer = Normalizer()
tokenizer = WordTokenizer()
sentence_tokenizer = SentenceTokenizer()

def tokenize(text):
    text = normalizer.normalize(text)
    return tokenizer.tokenize(text)
word2vec_checkpointـcheckpoint = torch.load("word2vec_checkpoint.pt", map_location="cpu", weights_only=True)
word2vec_checkpointـbordar = torch.load('saadi_embeddings.pt', map_location="cpu", weights_only=True)

class textwindow(Dataset):
    def __init__(self ,token_ids , seq_len):
        super().__init__()
        self.ids = torch.tensor(token_ids, dtype=torch.long)
        self.seq_len = seq_len
    def __len__(self):
        return max(0,(len(self.ids) - 1) // self.seq_len)
    def __getitem__(self, index):
        start = index *self.seq_len
        x = self.ids[start: start+self.seq_len]
        y = self.ids[start+1 :start+self.seq_len+1]
        return x , y

ch_embedding_weight = word2vec_checkpointـbordar['embeddings']

class lstmRNNLanguageModel(nn.Module):
    def __init__(self, vocab_size , emb_dim , hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(ch_embedding_weight , freeze=False)
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(emb_dim , hidden_dim , batch_first= True ,bidirectional=True)
        self.hidden_to_vocab = nn.Linear(hidden_dim*2 , vocab_size)
        

    def forward(self , token_id , hidden=None):
        embedded = self.embedding(token_id)
        output , hidden = self.lstm(embedded,hidden)
        
        logits = self.hidden_to_vocab(output)
        return logits , hidden
    
def run_epoch(model , loader , criterion , optimizer=None ):
    training = optimizer is not None
    model.train(training)
    total_loss , token_count = 0.0 ,0
    hidden = None
    for x , y in loader:
        if hidden is not None:
            hidden = tuple(state.detach() for state in hidden)
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        batch_loss = 0.0
        with torch.set_grad_enabled(training):
            for i in range(x.size(0)):
                    x_window = x[i:i+1]
                    y_window = y[i:i+1]
                    logits ,hidden = model(x_window,hidden)
                    loss = criterion(logits.reshape(-1 , logits.size(-1)),y_window.reshape(-1))
                    batch_loss = batch_loss + loss * y_window.numel()
            if training:
                optimizer.zero_grad()
                (batch_loss / y.numel()).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        n = y.numel()
        total_loss += batch_loss.item()
        token_count += y.numel()
    return total_loss / token_count


@torch.no_grad()
def generation(model, prompt, word_to_id, vocab,
               new_tokens=35, temperature=1.0, top_k=20):

    if temperature <= 0:
        raise ValueError('temperature must be positive')

    model.eval()
    words = tokenize(prompt)

    if not words:
        raise ValueError('Prompt is empty')

    context_ids = [word_to_id.get(word, 0) for word in words]
    generated = list(words)

    context_size = 25

    for step in range(new_tokens):

        window = context_ids[-context_size:]

        x = torch.tensor([window], dtype=torch.long, device=DEVICE)

        logits, _ = model(x, None)

        scores = logits[0, -1, :] / temperature
        scores[0] = -float('inf')

        k = min(top_k, len(vocab) - 1)
        values, indices = torch.topk(scores, k)

        probs = torch.softmax(values, dim=-1)
        choice = torch.multinomial(probs, 1)

        next_id = indices[choice].item()

        generated.append(vocab[next_id])
        context_ids.append(next_id)

    result = ' '.join(generated)

    return re.sub(r'\s+([.,!?;:])', r'\1', result)


def main():
 
    with DATA_PATH.open('r', encoding='utf-8') as f:
        
        
        lines = [
            line.strip()
            for line in f
            if line.strip()
        ]

    # حذف خط معرفی تعداد ابیات
    lines = [
        line for line in lines
        if not line.startswith('number of beyts:')
    ]

    split = int(len(lines) * 0.9)

    train_lines = lines[:split]
    val_lines = lines[split:]

    train_tokens = [
        word
        for line in train_lines
        for word in tokenize(line)
    ]

    val_tokens = [
        word
        for line in val_lines
        for word in tokenize(line)
    ]
    
    ch_word_to_id = word2vec_checkpointـcheckpoint["word_to_id"]
    train_ids = [ch_word_to_id.get(w, 0) for w in train_tokens]
    val_ids = [ch_word_to_id.get(w, 0) for w in val_tokens]



    train_loader = DataLoader(textwindow(train_ids, SEQ_LEN), batch_size=BATCH_SIZE)
    val_loader = DataLoader(textwindow(val_ids, SEQ_LEN), batch_size=BATCH_SIZE)

    if not len(train_loader) or not len(val_loader):
        raise ValueError('Dataset is too small for this SEQ_LEN and split.')
    
    ch_vocab = word2vec_checkpointـcheckpoint['vocab']
    model = lstmRNNLanguageModel(len(ch_vocab), EMBED_DIM, HIDDEN_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    print(f'Train tokens: {len(train_tokens)} | Validation tokens: {len(val_tokens)}')

    best_val = float('inf')
    PATIENCE = 15
    best_val = float('inf')
    patience_counter = 0
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer)
        val_loss = run_epoch(model, val_loader, criterion)

        perplexity = math.exp(val_loss) if val_loss < 80 else float('inf')
        print(f'Epoch {epoch:02d} | Train loss {train_loss:.4f} | Val loss {val_loss:.4f} | Val PPL {perplexity:.2f}')
        
        

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0

            torch.save(
                {
                    'state_dict': model.state_dict(),
                    'vocab': ch_vocab
                },
                DATA_PATH.with_name('best_bidirection_language_model.pt')
            )

            print('Best model saved!')

        else:
            patience_counter += 1
            print(f'Early stopping counter: {patience_counter}/{PATIENCE}')

        if patience_counter >= PATIENCE:

            print(f'Early stopping at epoch {epoch}')
            break


  
    checkpoint = torch.load(
        DATA_PATH.with_name('best_bidirection_language_model.pt'),
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint['state_dict'])

    print("Best model loaded successfully!")
    
    print('\nGenerated text:')
    print(generation(model,'بنی‌ آدم اعضای یکدیگرند که در آفرینش ز یک گوهرند', ch_word_to_id, ch_vocab))


if __name__ == '__main__':
    main()

# Train tokens: 187590 | Validation tokens: 18895
# Epoch 01 | Train loss 7.4733 | Val loss 6.1736 | Val PPL 479.93
# Best model saved!
# Epoch 02 | Train loss 6.8253 | Val loss 6.0313 | Val PPL 416.26
# Best model saved!
# Epoch 03 | Train loss 6.7058 | Val loss 5.7437 | Val PPL 312.20
# Best model saved!
# Epoch 04 | Train loss 6.4450 | Val loss 5.4214 | Val PPL 226.20
# Best model saved!
# Epoch 05 | Train loss 6.0704 | Val loss 5.0607 | Val PPL 157.71
# Best model saved!
# Epoch 06 | Train loss 5.6617 | Val loss 4.7205 | Val PPL 112.23
# Best model saved!
# Epoch 07 | Train loss 5.3077 | Val loss 4.4644 | Val PPL 86.87
# Best model saved!
# Epoch 08 | Train loss 5.0073 | Val loss 4.2531 | Val PPL 70.33
# Best model saved!
# Epoch 09 | Train loss 4.7452 | Val loss 4.0605 | Val PPL 58.00
# Best model saved!
# Epoch 10 | Train loss 4.4949 | Val loss 3.8805 | Val PPL 48.45
# Best model saved!
# Epoch 11 | Train loss 4.2719 | Val loss 3.7163 | Val PPL 41.11
# Best model saved!
# Epoch 12 | Train loss 4.0467 | Val loss 3.5511 | Val PPL 34.85
# Best model saved!
# Epoch 13 | Train loss 3.8351 | Val loss 3.3946 | Val PPL 29.80
# Best model saved!
# Epoch 14 | Train loss 3.6352 | Val loss 3.2417 | Val PPL 25.58
# Best model saved!
# Epoch 15 | Train loss 3.4521 | Val loss 3.1046 | Val PPL 22.30
# Best model saved!
# Epoch 16 | Train loss 3.2686 | Val loss 2.9605 | Val PPL 19.31
# Best model saved!
# Epoch 17 | Train loss 3.0903 | Val loss 2.8251 | Val PPL 16.86
# Best model saved!
# Epoch 18 | Train loss 2.9222 | Val loss 2.7000 | Val PPL 14.88
# Best model saved!
# Epoch 19 | Train loss 2.7612 | Val loss 2.5771 | Val PPL 13.16
# Best model saved!
# Epoch 20 | Train loss 2.6109 | Val loss 2.4686 | Val PPL 11.81
# Best model saved!
# Best model loaded successfully!

# Generated text:
# بنی‌آدم اعضای یکدیگرند که در آفرینش ز یک گوهرند آید شود شود سال سال شود گردد گردد گردد شود کند کند کند غره غره نفس نفس کنی نکند سعدیا نشود ندارد نصیحت مکن عیب مکن برو برو شکر داد کاین برو برو شکر شیرین