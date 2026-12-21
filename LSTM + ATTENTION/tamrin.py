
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
SEQ_LEN = 10
BATCH_SIZE = 32
EMBED_DIM = 100
HIDDEN_DIM = 258
EPOCHS = 150
LEARNING_RATE = 0.0001
MIN_FREQ = 2
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
WINDOWSIZE = 3
NUM_NEGATIVE_SAMPLES = 5
random.seed(SEED)
torch.manual_seed(SEED)
# _______________text_preprocessing
normalizer = Normalizer()
tokenizer = WordTokenizer()
sentence_tokenizer = SentenceTokenizer()

def tokenize(text):
    text = normalizer.normalize(text)
    return tokenizer.tokenize(text)
# ________________________step_one
def make_vocab(train_token ):
    count = Counter(train_token)
    vocab = ['<unk>'] + sorted(w for w , c in count.items() if c >= MIN_FREQ)
    word_to_id = { word: index for index , word in enumerate(vocab)}
    word_count = [
        count.get(word, 0)
        for word in vocab
    ]
    return vocab , word_to_id , word_count

def skip_gram_pairs(tokens, word_to_id, window_size):
    pairs = []

    ids = [word_to_id.get(w, 0) for w in tokens]

    for i, center in enumerate(ids):
        start = max(0, i - window_size)
        end = min(len(ids), i + window_size + 1)

        for j in range(start, end):
            if i != j:
                pairs.append((center, ids[j]))

    return pairs
lemmatizer = Lemmatizer()
tagger = POSTagger(repo_id="roshan-research/hazm-postagger", model_filename="pos_tagger.model")
parser = DependencyParser(tagger=tagger, lemmatizer=lemmatizer, repo_id="roshan-research/hazm-dependency-parser", model_filename="langModel.mco")


class negative_sample(Dataset):
    def __init__(self , pairs, vocab_size , word_count , num_negative):
        super().__init__()
        self.pairs = pairs
        self.num_negative = num_negative

        count = torch.tensor(word_count , dtype=torch.float32)
        self.noise_prob = count.pow(0.75)
        self.noise_prob[0]=0
        if self.noise_prob.sum()==0:
            self.noise_prob = torch.ones(vocab_size)
            self.noise_prob[0]=0
        self.noise_prob/=self.noise_prob.sum()
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, index):
        center , context = self.pairs[index] 
        negative =torch.multinomial(
            self.noise_prob,
            self.num_negative,
            replacement=True
        )
        return (torch.tensor(center , dtype=torch.long),torch.tensor(context , dtype=torch.long), negative)

def make_embedding(vocab_size , embedding_dim):
    embedding = nn.Embedding(vocab_size , embedding_dim)
    nn.init.uniform_(
        embedding.weight,
        -0.05 / embedding_dim,
        0.05 / embedding_dim
    )
    return embedding

class word2vec(nn.Module):
    def __init__(self, vocab_size , embedding_dim):
        super().__init__()
        self.center_embedding = make_embedding(vocab_size,embedding_dim)
        self.context_embedding = make_embedding(vocab_size,embedding_dim)
    def forward(self , center , context , negative):
        center_vector = self.center_embedding(center)
        context_vector = self.context_embedding(context)
        negative_vector = self.context_embedding(negative)

        positive_score = (center_vector*context_vector).sum(dim=1)
        negative_score = torch.bmm(negative_vector , center_vector.unsqueeze(2)).squeeze(2)

        return positive_score , negative_score

def negative_sample_loss (positive_score,negative_score):
    positive_loss = -F.logsigmoid(positive_score).mean()
    negativea_loss = -F.logsigmoid(-negative_score).sum(dim=1).mean()
    return positive_loss + negativea_loss
import torch.optim as optim
epochs = 10
learning_rate = 0.001
def word2vec_model(model , learning_rate , epochs , dataloader):
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    for epoch in range(epochs):
        total_loss =0.0
        for center , context , negative in dataloader:
            optimizer.zero_grad()
            positive_score , negative_score = model(center , context , negative)
            loss = negative_sample_loss(positive_score , negative_score)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
        print(
                f"Epoch {epoch + 1}/{epochs} "
                f"| Loss: {total_loss / len(dataloader):.4f}"
                    )
    return model

def dependency_pairs(lines, word_to_id):
    dependency_pairs_list = []

    for line in tqdm(lines, desc="Parsing Saadi", unit="mesra"):
        words = tokenize(line)

        if not words:
            continue

        try:
            graph = parser.parse(words)
        except RuntimeError as e:
            print(f"Parser failed for line: {line[:80]}")
            continue

        for idx, node in graph.nodes.items():
            head = node['head']

            if head is not None and head != 0:
                head_word = graph.nodes[head]['word']
                dependent_word = node['word']

                head_id = word_to_id.get(head_word, 0)
                dependent_id = word_to_id.get(dependent_word, 0)

                # فقط روابطی را نگه می‌داریم که هر دو کلمه در واژگان باشند
                if head_id != 0 and dependent_id != 0:
                    dependency_pairs_list.append(
                        (head_id, dependent_id)
                    )
                    dependency_pairs_list.append(
                        (dependent_id, head_id)
                    )

    return dependency_pairs_list

#__________________________________________ step2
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
# ماتریس وزن‌ها شامل بردارهای همه‌ی کلمات است؛ 
# LSTM 
# برای هر کلمه، بردار متناظر با شناسه‌ی آن را دریافت می‌کند و از آن 
# برای پردازش توالی و پیش‌بینی کلمه‌ی بعدی استفاده می‌کند.
ch_embedding_weight = word2vec_checkpointـbordar['embeddings']

class lstmRNNLanguageModel(nn.Module):
    def __init__(self, vocab_size , emb_dim , hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(ch_embedding_weight , freeze=False)
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(emb_dim , hidden_dim , batch_first= True)
        self.hidden_to_vocab = nn.Linear(hidden_dim , vocab_size)
        self.dropout= nn.Dropout(0.5)

    def forward(self , token_id , hidden=None):
        embedded = self.embedding(token_id)
        output , hidden = self.lstm(embedded,hidden)
        output = self.dropout(output)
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

        choise = torch.multinomial(torch.softmax(values , dim=-1),1)

        next_id = indice[choise].item()
        word = vocab[next_id]
        generated.append(word)
        logits, hidden = model(torch.tensor([[next_id]], device=DEVICE), hidden)
    result = ' '.join(generated)
    return re.sub(r'\s+([.,!?;:])', r'\1', result)

def main():
    # _____________________________textpreprocessing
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
    #!______________________________ step1
    # vocab, word_to_id, word_count = make_vocab(train_tokens)

    # syntax_pairs = dependency_pairs(train_lines, word_to_id)
    # torch.save(syntax_pairs, "syntax_pairs.pt")
    # print("Dependency pairs saved.")

    # cooccurrence_pairs = skip_gram_pairs(train_tokens,word_to_id,WINDOWSIZE)
    # torch.save(cooccurrence_pairs, "cooccurrence_pairs.pt")
    # print("Co-occurrence pairs saved.")

    # pairs = syntax_pairs + cooccurrence_pairs

    # print("Training lines:", len(train_lines))
    # print("Vocabulary size:", len(vocab))
    # print("Dependency pairs:", len(syntax_pairs))
    # print("Co-occurrence pairs:", len(cooccurrence_pairs))
    # print("Total pairs:", len(pairs))

    # vocab_size = len(word_to_id)
    # dataset = negative_sample(pairs, vocab_size , word_count , NUM_NEGATIVE_SAMPLES)
    # dataloader = DataLoader(dataset , batch_size=512 , shuffle=True)
    # model = word2vec(vocab_size , EMBED_DIM)
    # embedding_model =word2vec_model(model , learning_rate , epochs=EPOCHS , dataloader=dataloader)
    #! torch.save(
    #! {
    #!     # وزن ها
    #!     "model_state_dict": embedding_model.state_dict(),
    #!     # فهرست کلمات
    #!     "vocab": vocab,

    #!     "word_to_id": word_to_id,
    #!     "embedding_dim": EMBED_DIM
    #! },
    #! "word2vec_checkpoint.pt")   

    #! torch.save(
    #! {
    #!     "embeddings": embedding_model.center_embedding.weight.detach().cpu(),
    #!     "word_to_id": word_to_id
    #! },
    #! "saadi_embeddings.pt")

    # !ــــــــــــــــــــــــــــــــــــstep2ــــــــــــــــــــــــــــــــــــــ
    
    ch_word_to_id = word2vec_checkpointـcheckpoint["word_to_id"]
    train_ids = [ch_word_to_id.get(w, 0) for w in train_tokens]
    val_ids = [ch_word_to_id.get(w, 0) for w in val_tokens]



    train_loader = DataLoader(textwindow(train_ids, SEQ_LEN), batch_size=BATCH_SIZE, shuffle=True)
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

# Device: cpu | Tokens: 206526 | Vocabulary: 9015
# Epoch 01 | Train loss 7.1404 | Val loss 6.1973 | Val PPL 491.41
# Epoch 02 | Train loss 6.6262 | Val loss 6.0244 | Val PPL 413.41
# Epoch 03 | Train loss 6.3495 | Val loss 5.9599 | Val PPL 387.58
# Epoch 04 | Train loss 6.0862 | Val loss 5.9654 | Val PPL 389.72
# Epoch 05 | Train loss 5.8377 | Val loss 5.9111 | Val PPL 369.09
# Epoch 06 | Train loss 5.6007 | Val loss 5.9526 | Val PPL 384.76
# Epoch 07 | Train loss 5.3784 | Val loss 6.0309 | Val PPL 416.07
# Epoch 08 | Train loss 5.1701 | Val loss 6.0787 | Val PPL 436.45
# Epoch 09 | Train loss 4.9739 | Val loss 6.1364 | Val PPL 462.41
# Epoch 10 | Train loss 4.7901 | Val loss 6.1974 | Val PPL 491.45
# Epoch 11 | Train loss 4.6207 | Val loss 6.2856 | Val PPL 536.80
# Epoch 12 | Train loss 4.4614 | Val loss 6.3386 | Val PPL 566.02
# Epoch 13 | Train loss 4.3129 | Val loss 6.4478 | Val PPL 631.29
# Epoch 14 | Train loss 4.1742 | Val loss 6.5212 | Val PPL 679.37
# Epoch 15 | Train loss 4.0454 | Val loss 6.6096 | Val PPL 742.20

# Generated text:
# بنی‌آدم شد که بر وی آشفته_بود است که در این شیوه به چشم تو از بهر به تو ماند و دین و بس و به تو ماند و به دیدار تو را به دست تو در
# !ــــــــــــــــــــــــــــــــــــــ
# Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
# Fetching 9 files: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 9/
# Download complete:                                                                                                                                           :\Users\DATA\anaconda3\Lib\site-packages\nltk\parse\dependencygraph.py:376: UserWarning: The graph doesn't contain a node that depends on the root element. |
#   warnings.warn( 0%|                                                                                                                                        |
# Reconstruction complete: |                                                                                                                                  |
# Download complete:                                                                                                                                           
# Parsing Saadi:   0%|                                                                                                                            | 20/28242 [0Parsing Saadi: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 28242/28242 [1
# Dependency pairs saved.                                                                                                                        | 200/28242 [0
# Co-occurrence pairs saved.███████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 28242/28242 [1
# Training lines: 28242
# Vocabulary size: 9069
# Dependency pairs: 245496
# Co-occurrence pairs: 1125528
# Total pairs: 1371024
# Epoch 1/15 | Loss: 2.6440
# Epoch 2/15 | Loss: 2.4593
# Epoch 3/15 | Loss: 2.3990
# Epoch 4/15 | Loss: 2.3338
# Epoch 5/15 | Loss: 2.2712
# Epoch 6/15 | Loss: 2.2122
# Epoch 7/15 | Loss: 2.1581
# Epoch 8/15 | Loss: 2.1080
# Epoch 9/15 | Loss: 2.0632
# Epoch 10/15 | Loss: 2.0227
# Epoch 11/15 | Loss: 1.9879
# Epoch 12/15 | Loss: 1.9566
# Epoch 13/15 | Loss: 1.9301
# Epoch 14/15 | Loss: 1.9081
# Epoch 15/15 | Loss: 1.8879


     
# Train tokens: 187590 | Validation tokens: 18895
# Epoch 01 | Train loss 7.0380 | Val loss 6.1744 | Val PPL 480.31
# Best model saved!
# Epoch 02 | Train loss 6.6567 | Val loss 6.0042 | Val PPL 405.11
# Best model saved!
# Epoch 03 | Train loss 6.4240 | Val loss 5.9008 | Val PPL 365.32
# Best model saved!
# Epoch 04 | Train loss 6.1961 | Val loss 5.8525 | Val PPL 348.10
# Best model saved!
# Epoch 05 | Train loss 5.9912 | Val loss 5.7931 | Val PPL 328.01
# Best model saved!
# Epoch 06 | Train loss 5.8039 | Val loss 5.7760 | Val PPL 322.47
# Best model saved!
# Epoch 07 | Train loss 5.6291 | Val loss 5.7456 | Val PPL 312.82
# Best model saved!
# Epoch 08 | Train loss 5.4651 | Val loss 5.8076 | Val PPL 332.83
# Early stopping counter: 1/5
# Epoch 09 | Train loss 5.3085 | Val loss 5.7957 | Val PPL 328.88
# Early stopping counter: 2/5
# Epoch 10 | Train loss 5.1576 | Val loss 5.8391 | Val PPL 343.47
# Early stopping counter: 3/5
# Epoch 11 | Train loss 5.0142 | Val loss 5.8756 | Val PPL 356.23
# Early stopping counter: 4/5
# Epoch 12 | Train loss 4.8757 | Val loss 5.9427 | Val PPL 380.94
# Early stopping counter: 5/5
# Early stopping at epoch 12
# Best model loaded successfully!

# Generated text:
# بنی‌آدم تو نیست بر سر سر بر او روی تو را در این سخن گفتن نه در پای تو در میان در بند تو نیست هر کسی را به سر کوی یار عزیز من این همه
# Epoch 14 | Train loss 5.5104 | Val loss 5.7439 | Val PPL 312.28



# 4. بررسی اندازهٔ پنجرهٔ توالی، طول دنباله‌ها و نحوهٔ تقسیم داده‌ها.

# no weight decey 
# Train tokens: 187590 | Validation tokens: 18895
# Epoch 01 | Train loss 8.1107 | Val loss 6.5408 | Val PPL 692.83
# Best model saved!
# Epoch 02 | Train loss 6.9736 | Val loss 6.3575 | Val PPL 576.82
# Best model saved!
# Epoch 03 | Train loss 6.9229 | Val loss 6.3253 | Val PPL 558.55
# Best model saved!
# Epoch 04 | Train loss 6.9025 | Val loss 6.3032 | Val PPL 546.33
# Best model saved!
# Epoch 05 | Train loss 6.8895 | Val loss 6.2948 | Val PPL 541.74
# Best model saved!
# Epoch 06 | Train loss 6.8800 | Val loss 6.2824 | Val PPL 535.06
# Best model saved!
# Epoch 07 | Train loss 6.8720 | Val loss 6.2826 | Val PPL 535.19
# Early stopping counter: 1/10
# Epoch 08 | Train loss 6.8641 | Val loss 6.2645 | Val PPL 525.58



# seq_len = 12
# Epoch 01 | Train loss 7.7934 | Val loss 6.4772 | Val PPL 650.17
# Best model saved!
# Epoch 02 | Train loss 7.0713 | Val loss 6.3543 | Val PPL 574.96
# Best model saved!
# Epoch 03 | Train loss 6.9769 | Val loss 6.2682 | Val PPL 527.53
# Best model saved!
# Epoch 04 | Train loss 6.9227 | Val loss 6.2387 | Val PPL 512.21
# Best model saved!
# Epoch 05 | Train loss 6.8855 | Val loss 6.2236 | Val PPL 504.53
# Best model saved!
# Epoch 06 | Train loss 6.8638 | Val loss 6.2081 | Val PPL 496.76
# Best model saved!
# Epoch 07 | Train loss 6.8508 | Val loss 6.1987 | Val PPL 492.11
# Best model saved!
# Epoch 08 | Train loss 6.8368 | Val loss 6.1921 | Val PPL 488.85
# Best model saved!
# Epoch 09 | Train loss 6.8233 | Val loss 6.1833 | Val PPL 484.60
# Best model saved!
# Epoch 10 | Train loss 6.8130 | Val loss 6.1886 | Val PPL 487.15
# Early stopping counter: 1/10
# Epoch 11 | Train loss 6.8018 | Val loss 6.1694 | Val PPL 477.91
# Best model saved!
# Epoch 12 | Train loss 6.7911 | Val loss 6.1790 | Val PPL 482.50
# Early stopping counter: 1/10
# Epoch 13 | Train loss 6.7784 | Val loss 6.1595 | Val PPL 473.21
# Best model saved!
# Epoch 14 | Train loss 6.7662 | Val loss 6.1599 | Val PPL 473.40
# Early stopping counter: 1/10
# Epoch 15 | Train loss 6.7541 | Val loss 6.1558 | Val PPL 471.42
# Best model saved!

# seq_len = 10
# Epoch 01 | Train loss 7.7320 | Val loss 6.4814 | Val PPL 652.86
# Best model saved!
# Epoch 02 | Train loss 7.0490 | Val loss 6.3340 | Val PPL 563.38
# Best model saved!
# Epoch 03 | Train loss 6.9477 | Val loss 6.2552 | Val PPL 520.73
# Best model saved!
# Epoch 04 | Train loss 6.8992 | Val loss 6.2230 | Val PPL 504.20
# Best model saved!
# Epoch 05 | Train loss 6.8705 | Val loss 6.2180 | Val PPL 501.71
# Best model saved!
# Epoch 06 | Train loss 6.8541 | Val loss 6.2078 | Val PPL 496.58
# Best model saved!
# Epoch 07 | Train loss 6.8431 | Val loss 6.2080 | Val PPL 496.72
# Early stopping counter: 1/10
# Epoch 08 | Train loss 6.8320 | Val loss 6.1987 | Val PPL 492.11
# Best model saved!
# Epoch 09 | Train loss 6.8192 | Val loss 6.1976 | Val PPL 491.58
# Best model saved!
# Epoch 10 | Train loss 6.8072 | Val loss 6.1936 | Val PPL 489.61
# Best model saved!
# Epoch 11 | Train loss 6.7938 | Val loss 6.1863 | Val PPL 486.02
# Best model saved!
# Epoch 12 | Train loss 6.7773 | Val loss 6.1646 | Val PPL 475.63
# Best model saved!
# Epoch 13 | Train loss 6.7621 | Val loss 6.1692 | Val PPL 477.83
# Early stopping counter: 1/10
# Epoch 14 | Train loss 6.7464 | Val loss 6.1428 | Val PPL 465.35
# Best model saved!
# Epoch 15 | Train loss 6.7288 | Val loss 6.1367 | Val PPL 462.50
# Best model saved!