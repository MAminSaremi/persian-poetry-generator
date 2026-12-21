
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
EPOCHS = 500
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
        self.lstm = nn.LSTM(emb_dim , hidden_dim , batch_first= True )
        self.hidden_to_vocab = nn.Linear(hidden_dim , vocab_size)
        
    def forward(self , token_id , hidden=None):
        embedded = self.embedding(token_id)
        output , hidden = self.lstm(embedded,hidden)
        
        logits = self.hidden_to_vocab(output)
        return logits , hidden
    
def run_epoch(model , loader , criterion , optimizer=None ):
    training = optimizer is not None
    model.train(training)
    total_loss , token_count = 0.0 ,0
    for x , y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        with torch.set_grad_enabled(training):
            logits ,_ = model(x)
            loss = criterion(logits.reshape(-1 , logits.size(-1)),y.reshape(-1))
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        n = y.numel()
        total_loss += loss.item()*n
        token_count += n
    return total_loss / token_count

@torch.no_grad()
def  generation(model , prompt , word_to_id , vocab ,new_tokens = 35 ,temperature =1,top_k=5 ):
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    model.eval()
    words = tokenize(prompt)
    if not words:
        raise ValueError('Prompt is empty')
    hidden = None
    for word in words:
        idx = torch.tensor([[word_to_id.get(word,0)]] , device=DEVICE)
        logits , hidden = model(idx , hidden)
    
    generated = list(words)
    for _ in range(new_tokens):
        scores = logits[0,-1]/temperature
        scores[0]= -float('inf')
        k = min(top_k, len(vocab)-1)
        values , indice = torch.topk(scores,k)

        choice = torch.argmax(values)

        next_id = indice[choice].item()
        word = vocab[next_id]
        generated.append(word)
        logits, hidden = model(torch.tensor([[next_id]], device=DEVICE), hidden)
    result = ' '.join(generated)
    return re.sub(r'\s+([.,!?;:])', r'\1', result)

def main():
    
    with DATA_PATH.open('r', encoding='utf-8') as f:

        lines = [line.strip()for line in f if line.strip()]
    
    lines = [line for line in lines if not line.startswith('number of beyts:')]

    split = int(len(lines) * 0.9)

    train_lines = lines[:split]
    val_lines = lines[split:]

    train_tokens = [ word for line in train_lines for word in tokenize(line)]

    val_tokens = [ word for line in val_lines for word in tokenize(line)]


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
                DATA_PATH.with_name('best_lstm_language_model.pt')
            )

            print('Best model saved!')

        else:
            patience_counter += 1
            print(f'Early stopping counter: {patience_counter}/{PATIENCE}')

        if patience_counter >= PATIENCE:

            print(f'Early stopping at epoch {epoch}')
            break


  
    checkpoint = torch.load(
        DATA_PATH.with_name('best_lstm_language_model.pt'),
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint['state_dict'])

    print("Best model loaded successfully!")
    
    print('\nGenerated text:')
    print(generation(model, 'بنی آدم', ch_word_to_id, ch_vocab))


if __name__ == '__main__':
    main()


# Train tokens: 187590 | Validation tokens: 18895
# Epoch 01 | Train loss 7.8106 | Val loss 6.4108 | Val PPL 608.39
# Best model saved!
# Epoch 02 | Train loss 6.9877 | Val loss 6.3113 | Val PPL 550.75
# Best model saved!
# Epoch 03 | Train loss 6.9376 | Val loss 6.2666 | Val PPL 526.71
# Best model saved!
# Epoch 04 | Train loss 6.9076 | Val loss 6.2359 | Val PPL 510.76
# Best model saved!
# Epoch 05 | Train loss 6.8840 | Val loss 6.2087 | Val PPL 497.07
# Best model saved!
# Epoch 06 | Train loss 6.8621 | Val loss 6.1827 | Val PPL 484.31
# Best model saved!
# Epoch 07 | Train loss 6.8398 | Val loss 6.1590 | Val PPL 472.98
# Best model saved!
# Epoch 08 | Train loss 6.8168 | Val loss 6.1382 | Val PPL 463.20
# Best model saved!
# Epoch 09 | Train loss 6.7952 | Val loss 6.1221 | Val PPL 455.84
# Best model saved!
# Epoch 10 | Train loss 6.7744 | Val loss 6.1078 | Val PPL 449.36
# Best model saved!
# Epoch 11 | Train loss 6.7539 | Val loss 6.0936 | Val PPL 443.03
# Best model saved!
# Epoch 12 | Train loss 6.7336 | Val loss 6.0797 | Val PPL 436.88
# Best model saved!
# Epoch 13 | Train loss 6.7131 | Val loss 6.0667 | Val PPL 431.24
# Best model saved!
# Epoch 14 | Train loss 6.6934 | Val loss 6.0544 | Val PPL 426.00
# Best model saved!
# Epoch 15 | Train loss 6.6745 | Val loss 6.0436 | Val PPL 421.42
# Best model saved!
# Epoch 16 | Train loss 6.6568 | Val loss 6.0329 | Val PPL 416.93
# Best model saved!
# Epoch 17 | Train loss 6.6397 | Val loss 6.0210 | Val PPL 411.99
# Best model saved!
# Epoch 18 | Train loss 6.6225 | Val loss 6.0096 | Val PPL 407.31
# Best model saved!
# Epoch 19 | Train loss 6.6051 | Val loss 6.0005 | Val PPL 403.63
# Best model saved!
# Epoch 20 | Train loss 6.5878 | Val loss 5.9909 | Val PPL 399.78
# Best model saved!
# Epoch 21 | Train loss 6.5708 | Val loss 5.9815 | Val PPL 396.03
# Best model saved!
# Epoch 22 | Train loss 6.5542 | Val loss 5.9732 | Val PPL 392.75
# Best model saved!
# Epoch 23 | Train loss 6.5382 | Val loss 5.9658 | Val PPL 389.85
# Best model saved!
# Epoch 24 | Train loss 6.5227 | Val loss 5.9591 | Val PPL 387.26
# Best model saved!
# Epoch 25 | Train loss 6.5075 | Val loss 5.9530 | Val PPL 384.91
# Best model saved!
# Epoch 26 | Train loss 6.4923 | Val loss 5.9473 | Val PPL 382.73
# Best model saved!
# Epoch 27 | Train loss 6.4769 | Val loss 5.9416 | Val PPL 380.55
# Best model saved!
# Epoch 28 | Train loss 6.4613 | Val loss 5.9358 | Val PPL 378.33
# Best model saved!
# Epoch 29 | Train loss 6.4455 | Val loss 5.9301 | Val PPL 376.21
# Best model saved!
# Epoch 30 | Train loss 6.4298 | Val loss 5.9244 | Val PPL 374.07
# Best model saved!
# Epoch 31 | Train loss 6.4140 | Val loss 5.9188 | Val PPL 371.96
# Best model saved!
# Epoch 32 | Train loss 6.3981 | Val loss 5.9132 | Val PPL 369.90
# Best model saved!
# Epoch 33 | Train loss 6.3822 | Val loss 5.9073 | Val PPL 367.72
# Best model saved!
# Epoch 34 | Train loss 6.3663 | Val loss 5.9015 | Val PPL 365.60
# Best model saved!
# Epoch 35 | Train loss 6.3504 | Val loss 5.8956 | Val PPL 363.42
# Best model saved!
# Epoch 36 | Train loss 6.3342 | Val loss 5.8901 | Val PPL 361.43
# Best model saved!
# Epoch 37 | Train loss 6.3179 | Val loss 5.8827 | Val PPL 358.79
# Best model saved!
# Epoch 38 | Train loss 6.3012 | Val loss 5.8745 | Val PPL 355.84
# Best model saved!
# Epoch 39 | Train loss 6.2842 | Val loss 5.8659 | Val PPL 352.81
# Best model saved!
# Epoch 40 | Train loss 6.2665 | Val loss 5.8587 | Val PPL 350.27
# Best model saved!
# Epoch 41 | Train loss 6.2478 | Val loss 5.8515 | Val PPL 347.75
# Best model saved!
# Epoch 42 | Train loss 6.2280 | Val loss 5.8456 | Val PPL 345.73
# Best model saved!
# Epoch 43 | Train loss 6.2072 | Val loss 5.8402 | Val PPL 343.84
# Best model saved!
# Epoch 44 | Train loss 6.1857 | Val loss 5.8334 | Val PPL 341.53
# Best model saved!
# Epoch 45 | Train loss 6.1636 | Val loss 5.8262 | Val PPL 339.07
# Best model saved!
# Epoch 46 | Train loss 6.1413 | Val loss 5.8182 | Val PPL 336.35
# Best model saved!
# Epoch 47 | Train loss 6.1190 | Val loss 5.8080 | Val PPL 332.95
# Best model saved!
# Epoch 48 | Train loss 6.0969 | Val loss 5.7967 | Val PPL 329.23
# Best model saved!
# Epoch 49 | Train loss 6.0751 | Val loss 5.7880 | Val PPL 326.35
# Best model saved!
# Epoch 50 | Train loss 6.0535 | Val loss 5.7788 | Val PPL 323.37
# Best model saved!
# Epoch 51 | Train loss 6.0318 | Val loss 5.7714 | Val PPL 320.98
# Best model saved!
# Epoch 52 | Train loss 6.0099 | Val loss 5.7643 | Val PPL 318.72
# Best model saved!
# Epoch 53 | Train loss 5.9876 | Val loss 5.7568 | Val PPL 316.33
# Best model saved!
# Epoch 54 | Train loss 5.9651 | Val loss 5.7489 | Val PPL 313.86
# Best model saved!
# Epoch 55 | Train loss 5.9424 | Val loss 5.7413 | Val PPL 311.47
# Best model saved!
# Epoch 56 | Train loss 5.9195 | Val loss 5.7348 | Val PPL 309.44
# Best model saved!
# Epoch 57 | Train loss 5.8964 | Val loss 5.7291 | Val PPL 307.69
# Best model saved!
# Epoch 58 | Train loss 5.8733 | Val loss 5.7238 | Val PPL 306.06
# Best model saved!
# Epoch 59 | Train loss 5.8502 | Val loss 5.7186 | Val PPL 304.47
# Best model saved!
# Epoch 60 | Train loss 5.8272 | Val loss 5.7132 | Val PPL 302.84
# Best model saved!
# Epoch 61 | Train loss 5.8043 | Val loss 5.7089 | Val PPL 301.55
# Best model saved!
# Epoch 62 | Train loss 5.7816 | Val loss 5.7047 | Val PPL 300.27
# Best model saved!
# Epoch 63 | Train loss 5.7591 | Val loss 5.7013 | Val PPL 299.27
# Best model saved!
# Epoch 64 | Train loss 5.7367 | Val loss 5.6976 | Val PPL 298.16
# Best model saved!
# Epoch 65 | Train loss 5.7145 | Val loss 5.6944 | Val PPL 297.18
# Best model saved!
# Epoch 66 | Train loss 5.6925 | Val loss 5.6919 | Val PPL 296.45
# Best model saved!
# Epoch 67 | Train loss 5.6707 | Val loss 5.6904 | Val PPL 296.02
# Best model saved!
# Epoch 68 | Train loss 5.6490 | Val loss 5.6900 | Val PPL 295.89
# Best model saved!
# Epoch 69 | Train loss 5.6274 | Val loss 5.6902 | Val PPL 295.95
# Early stopping counter: 1/15
# Epoch 70 | Train loss 5.6057 | Val loss 5.6906 | Val PPL 296.08
# Early stopping counter: 2/15
# Epoch 71 | Train loss 5.5840 | Val loss 5.6914 | Val PPL 296.30
# Early stopping counter: 3/15
# Epoch 72 | Train loss 5.5623 | Val loss 5.6923 | Val PPL 296.57
# Early stopping counter: 4/15
# Epoch 73 | Train loss 5.5406 | Val loss 5.6930 | Val PPL 296.78
# Early stopping counter: 5/15
# Epoch 74 | Train loss 5.5189 | Val loss 5.6935 | Val PPL 296.93
# Early stopping counter: 6/15
# Epoch 75 | Train loss 5.4975 | Val loss 5.6936 | Val PPL 296.96
# Early stopping counter: 7/15
# Epoch 76 | Train loss 5.4763 | Val loss 5.6934 | Val PPL 296.91
# Early stopping counter: 8/15
# Epoch 77 | Train loss 5.4551 | Val loss 5.6931 | Val PPL 296.83
# Early stopping counter: 9/15
# Epoch 78 | Train loss 5.4340 | Val loss 5.6929 | Val PPL 296.76
# Early stopping counter: 10/15
# Epoch 79 | Train loss 5.4129 | Val loss 5.6927 | Val PPL 296.69
# Early stopping counter: 11/15
# Epoch 80 | Train loss 5.3918 | Val loss 5.6926 | Val PPL 296.67
# Early stopping counter: 12/15
# Epoch 81 | Train loss 5.3708 | Val loss 5.6928 | Val PPL 296.73
# Early stopping counter: 13/15
# Epoch 82 | Train loss 5.3499 | Val loss 5.6933 | Val PPL 296.87
# Early stopping counter: 14/15
# Epoch 83 | Train loss 5.3293 | Val loss 5.6941 | Val PPL 297.11
# Early stopping counter: 15/15
# Early stopping at epoch 83
# Best model loaded successfully!

# Generated text:
# بنی‌آدم و به سر از آن جا که به سر آید ز دست سعدی اگر به دست در پای تو به چشم تو باشد که با او چه کند به جای که در میان و جان