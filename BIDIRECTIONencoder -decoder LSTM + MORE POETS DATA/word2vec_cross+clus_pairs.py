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
DATA_PATH = Path(__file__).with_name('saadi_clean.txt')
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

USE_CROSS_PAIRS = True      
CROSS_REPEAT = 3            


USE_CLUSTER_PAIRS = True   
CLUSTER_REPEAT = 10      
REUSE_CACHED_PAIRS = False   
OUT_SUFFIX = ('_cross' if USE_CROSS_PAIRS else '_base') + ('_cluster' if USE_CLUSTER_PAIRS else '')   

EARLY_STOP_PATIENCE = 5      
EARLY_STOP_MIN_DELTA = 0.0   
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

tagger = POSTagger(repo_id="roshan-research/hazm-postagger", model_filename="pos_tagger.model")
parser = DependencyParser(tagger=tagger, lemmatizer=None, repo_id="roshan-research/hazm-dependency-parser", model_filename="langModel.mco")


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

def evaluate_word2vec(model, dataloader):
    rng_state = torch.get_rng_state()
    torch.manual_seed(SEED)
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for center, context, negative in dataloader:
            positive_score, negative_score = model(center, context, negative)
            total_loss += negative_sample_loss(positive_score, negative_score).item()
    model.train()
    torch.set_rng_state(rng_state)
    return total_loss / len(dataloader)

def word2vec_model(model , learning_rate , epochs , dataloader, val_dataloader=None, patience=None, save_fn=None):
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    best_val_loss = float('inf')
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    for epoch in range(epochs):
        total_loss =0.0
        for center , context , negative in dataloader:
            optimizer.zero_grad()
            positive_score , negative_score = model(center , context , negative)
            loss = negative_sample_loss(positive_score , negative_score)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
        if val_dataloader is None:
            print(
                    f"Epoch {epoch + 1}/{epochs} "
                    f"| Loss: {total_loss / len(dataloader):.4f}"
                        )
            continue

        val_loss = evaluate_word2vec(model, val_dataloader)
        print(
                f"Epoch {epoch + 1}/{epochs} "
                f"| Loss: {total_loss / len(dataloader):.4f} "
                f"| Val loss: {val_loss:.4f}"
                    )
        if val_loss < best_val_loss - EARLY_STOP_MIN_DELTA:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            bad_epochs = 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if save_fn is not None:
                save_fn(model)
            print("Best model saved!")
        else:
            bad_epochs += 1
            print(f"Early stopping counter: {bad_epochs}/{patience}")
            if patience and bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Best model loaded (epoch {best_epoch}, val loss {best_val_loss:.4f})")
    return model

def save_word2vec_outputs(model, vocab, word_to_id):
    torch.save(
    {
        # وزن ها
        "model_state_dict": model.state_dict(),
        # فهرست کلمات
        "vocab": vocab,

        "word_to_id": word_to_id,
        "embedding_dim": EMBED_DIM
    },
    f"word2vec_checkpoint{OUT_SUFFIX}.pt")

    torch.save(
    {
        "embeddings": model.center_embedding.weight.detach().cpu(),
        "word_to_id": word_to_id
    },
    f"saadi_embeddings{OUT_SUFFIX}.pt")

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

    return dependency_pairs_list

def make_beyts(lines):
   
    if len(lines) % 2:
        print("Warning: odd number of lines, the last line is dropped when building beyts.")
    return [(lines[i], lines[i + 1]) for i in range(0, len(lines) - 1, 2)]

def cross_hemistich_pairs(beyts, word_to_id):

    pairs = []
    for first, second in tqdm(beyts, desc="Parsing Saadi", unit="mesra"):
        a = [word_to_id.get(w, 0) for w in tokenize(first)]
        b = [word_to_id.get(w, 0) for w in tokenize(second)]
        if not a or not b:
            continue

        if a[-1] != 0 and b[-1] != 0:
            pairs.append((a[-1], b[-1]))
            pairs.append((b[-1], a[-1]))
    return pairs

def rhyme_similarity(embeddings, beyts, word_to_id):
    
    emb = F.normalize(embeddings, dim=1)
    ends = []
    for first, second in beyts:
        a = word_to_id.get((tokenize(first) or [''])[-1], 0)
        b = word_to_id.get((tokenize(second) or [''])[-1], 0)
        if a != 0 and b != 0:
            ends.append((a, b))
    if not ends:
        return float('nan'), float('nan'), 0
    first_ids = torch.tensor([a for a, _ in ends])
    second_ids = torch.tensor([b for _, b in ends])
    real = (emb[first_ids] * emb[second_ids]).sum(dim=1).mean().item()
    shuffled = second_ids[torch.randperm(len(second_ids))]
    rand = (emb[first_ids] * emb[shuffled]).sum(dim=1).mean().item()
    return real, rand, len(ends)

def concept_similarity(embeddings, pairs):
   
    emb = F.normalize(embeddings, dim=1)
    first_ids = torch.tensor([a for a, _ in pairs])
    second_ids = torch.tensor([b for _, b in pairs])
    real = (emb[first_ids] * emb[second_ids]).sum(dim=1).mean().item()
    generator = torch.Generator().manual_seed(SEED)
    shuffled = second_ids[torch.randperm(len(second_ids), generator=generator)]
    rand = (emb[first_ids] * emb[shuffled]).sum(dim=1).mean().item()
    return real, rand, len(pairs)

def main():

    with DATA_PATH.open('r', encoding='utf-8') as f:

        lines = [line.strip()for line in f if line.strip()]
   
    lines = [line for line in lines if not line.startswith('number of beyts:')]

    split = split = (int(len(lines) * 0.9) // 2) * 2

    train_lines = lines[:split]
    val_lines = lines[split:]

    train_tokens = [ word for line in train_lines for word in tokenize(line)]

    val_tokens = [ word for line in val_lines for word in tokenize(line)]

    vocab, word_to_id, word_count = make_vocab(train_tokens)

    if REUSE_CACHED_PAIRS and Path("syntax_pairs.pt").exists() and Path("cooccurrence_pairs.pt").exists():
        syntax_pairs = torch.load("syntax_pairs.pt")
        cooccurrence_pairs = torch.load("cooccurrence_pairs.pt")
        assert max(max(p) for p in syntax_pairs + cooccurrence_pairs) < len(vocab), \
            "cached pairs were built with a different vocabulary: set REUSE_CACHED_PAIRS = False"
        print("Loaded cached dependency and co-occurrence pairs.")
    else:
        # syntax_pairs = dependency_pairs(train_lines, word_to_id)
        # torch.save(syntax_pairs, "saadi_syntax_pairs.pt")
        syntax_pairs = torch.load('saadi_syntax_pairs.pt')+ torch.load('molavi_syntax_pairs.pt')+torch.load('hafez_syntax_pairs.pt')
        # print("Dependency pairs saved.")
        torch.save(syntax_pairs , 'syntax_pairs.pt')

        # cooccurrence_pairs = skip_gram_pairs(train_tokens,word_to_id,WINDOWSIZE)
        cooccurrence_pairs = torch.load('saadi_cooccurrence_pairs.pt')+ torch.load('molavi_cooccurrence_pairs.pt')+torch.load('hafez_cooccurrence_pairs.pt')
        # torch.save(cooccurrence_pairs, "saadi_cooccurrence_pairs.pt")
        torch.save(cooccurrence_pairs , 'cooccurrence_pairs.pt')
        print("Co-occurrence pairs saved.")

    pairs = syntax_pairs + cooccurrence_pairs

    
    train_beyts = make_beyts(train_lines)
    val_beyts = make_beyts(val_lines)

    cross_pairs = []
    if USE_CROSS_PAIRS:
        # cross_pairs = cross_hemistich_pairs(train_beyts, word_to_id, )
        # torch.save(cross_pairs, "saadi_cross_pairs.pt")
        # print("Cross-hemistich pairs saved.")
        cross_pairs =  torch.load('saadi_cross_pairs.pt')+ torch.load('molavi_cross_pairs.pt')+torch.load('hafez_cross_pairs.pt')
        torch.save(cross_pairs , 'cross_pairs.pt')
        pairs = pairs + cross_pairs * CROSS_REPEAT

    cluster_pairs = []
    if USE_CLUSTER_PAIRS:
       re
        cluster_pairs = torch.load("cluster_pairs_train.pt")
        assert max(max(p) for p in cluster_pairs) < len(vocab), \
            "cluster pairs were built with a different vocabulary: rerun build_cluster_pairs.py"
        pairs = pairs + cluster_pairs * CLUSTER_REPEAT

    print("Training lines:", len(train_lines))
    print("Vocabulary size:", len(vocab))
    print("Dependency pairs:", len(syntax_pairs))
    print("Co-occurrence pairs:", len(cooccurrence_pairs))
    print("Cross-hemistich pairs:", len(cross_pairs), "(x%d)" % CROSS_REPEAT if USE_CROSS_PAIRS else "(disabled)")
    print("Concept (cluster) pairs:", len(cluster_pairs), "(x%d)" % CLUSTER_REPEAT if USE_CLUSTER_PAIRS else "(disabled)")
    print("Total pairs:", len(pairs))

    vocab_size = len(word_to_id)
    dataset = negative_sample(pairs, vocab_size , word_count , NUM_NEGATIVE_SAMPLES)
    dataloader = DataLoader(dataset , batch_size=512 , shuffle=True)

   
    val_pairs = [(c, x) for c, x in skip_gram_pairs(val_tokens, word_to_id, WINDOWSIZE) if c != 0 and x != 0]
    if USE_CROSS_PAIRS:
        val_pairs += cross_hemistich_pairs(val_beyts, word_to_id, )
    print("Validation pairs:", len(val_pairs))
    val_dataset = negative_sample(val_pairs, vocab_size , word_count , NUM_NEGATIVE_SAMPLES)
    val_dataloader = DataLoader(val_dataset , batch_size=512 , shuffle=False)

    model = word2vec(vocab_size , EMBED_DIM)
    embedding_model =word2vec_model(model , learning_rate , epochs=EPOCHS , dataloader=dataloader,
                                    val_dataloader=val_dataloader, patience=EARLY_STOP_PATIENCE,
                                    save_fn=lambda m: save_word2vec_outputs(m, vocab, word_to_id))
    
    save_word2vec_outputs(embedding_model, vocab, word_to_id)

    
    center_weights = embedding_model.center_embedding.weight.detach().cpu()
    for name, split_beyts in (("train", train_beyts), ("val", val_beyts)):
        real, rand, n = rhyme_similarity(center_weights, split_beyts, word_to_id)
        print(f"Rhyme cosine [{name}] real={real:.4f} random={rand:.4f} (n={n})")

    
    for name, path in (("held-out", "cluster_pairs_heldout.pt"), ("train", "cluster_pairs_train.pt")):
        if Path(path).exists():
            real, rand, n = concept_similarity(center_weights, torch.load(path))
            print(f"Concept cosine [{name}] real={real:.4f} random={rand:.4f} (n={n})")

    

if __name__ == '__main__':
    main()
# Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
# Fetching 9 files: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████| 9/9 [00:00<00:00, 1072.19it/s]
# Download complete:                                                                                                                    |  0.00B            C:\Users\DATA\anaconda3\Lib\site-packages\nltk\parse\dependencygraph.py:376: UserWarning: The graph doesn't contain a node that depends on the root element.  warnings.warn( 0%|                                                                                                         | 0/28238 [00:00<?, ?mesra/s]
# Reconstruction complete: |                                                                                                   |  0.00B /  0.00B            
# Download complete:                                                                                                                    |  0.00B            
# Parsing Saadi: 100%|██████████████████████████████████████████████████████████████████████████████████████████| 28238/28238 [17:19:35<00:00,  2.21s/mesra]
# Dependency pairs saved.
# Co-occurrence pairs saved.████████████████████████████████████████████████████████████████████████████████████| 28238/28238 [17:19:35<00:00,  2.22s/mesra]
# Parsing Saadi: 100%|███████████████████████████████████████████████████████████████████████████████████████████| 14119/14119 [00:03<00:00, 4046.47mesra/s]
# Cross-hemistich pairs saved.
# Training lines: 28238
# Vocabulary size: 9068
# Dependency pairs: 120892
# Co-occurrence pairs: 1125438
# Cross-hemistich pairs: 22760 (x3)
# Total pairs: 1314610
# Parsing Saadi: 100%|█████████████████████████████████████████████████████████████████████████████████████████████| 1569/1569 [00:00<00:00, 3932.64mesra/s]
# Validation pairs: 75936
# Epoch 1/500 | Loss: 2.6611 | Val loss: 2.5831
# Best model saved!
# Epoch 2/500 | Loss: 2.4792 | Val loss: 2.5644
# Best model saved!
# Epoch 3/500 | Loss: 2.4172 | Val loss: 2.5560
# Best model saved!
# Epoch 4/500 | Loss: 2.3442 | Val loss: 2.5526
# Best model saved!
# Epoch 5/500 | Loss: 2.2726 | Val loss: 2.5603
# Early stopping counter: 1/5
# Epoch 6/500 | Loss: 2.2061 | Val loss: 2.5736
# Early stopping counter: 2/5
# Epoch 7/500 | Loss: 2.1472 | Val loss: 2.5937
# Early stopping counter: 3/5
# Epoch 8/500 | Loss: 2.0946 | Val loss: 2.6178
# Early stopping counter: 4/5
# Epoch 9/500 | Loss: 2.0490 | Val loss: 2.6447
# Early stopping counter: 5/5
# Early stopping at epoch 9
# Best model loaded (epoch 4, val loss 2.5526)
# Rhyme cosine [train] real=0.5567 random=0.3224 (n=11380)
# Rhyme cosine [val] real=0.4621 random=0.3358 (n=731)


# Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
# Fetching 9 files: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████| 9/9 [00:00<00:00, 578.87it/s]
# Reconstruction complete: |                                                                                                 |  0.00B /  0.00B            
# Download complete:                                                                                                                  |  0.00B            
# Loaded cached dependency and co-occurrence pairs.
# Parsing Saadi: 100%|█████████████████████████████████████████████████████████████████████████████████████████| 14119/14119 [00:03<00:00, 4149.90mesra/s]
# Cross-hemistich pairs saved.
# Training lines: 28238
# Vocabulary size: 9068
# Dependency pairs: 120892
# Co-occurrence pairs: 1125438
# Cross-hemistich pairs: 22760 (x3)
# Concept (cluster) pairs: 3630 (x1)
# Total pairs: 1318240
# Parsing Saadi: 100%|███████████████████████████████████████████████████████████████████████████████████████████| 1569/1569 [00:00<00:00, 4087.96mesra/s]
# Validation pairs: 75936
# Epoch 1/500 | Loss: 2.6621 | Val loss: 2.5824
# Best model saved!
# Epoch 2/500 | Loss: 2.4783 | Val loss: 2.5624
# Best model saved!
# Epoch 3/500 | Loss: 2.4140 | Val loss: 2.5526
# Best model saved!
# Epoch 4/500 | Loss: 2.3397 | Val loss: 2.5518
# Best model saved!
# Epoch 5/500 | Loss: 2.2678 | Val loss: 2.5628
# Early stopping counter: 1/5
# Epoch 6/500 | Loss: 2.2023 | Val loss: 2.5755
# Early stopping counter: 2/5
# Epoch 7/500 | Loss: 2.1436 | Val loss: 2.5959
# Early stopping counter: 3/5
# Epoch 8/500 | Loss: 2.0909 | Val loss: 2.6188
# Early stopping counter: 4/5
# Epoch 9/500 | Loss: 2.0454 | Val loss: 2.6464
# Early stopping counter: 5/5
# Early stopping at epoch 9
# Best model loaded (epoch 4, val loss 2.5518)
# Rhyme cosine [train] real=0.5556 random=0.3211 (n=11380)
# Rhyme cosine [val] real=0.4613 random=0.3333 (n=731)
# Concept cosine [held-out] real=0.6106 random=0.3610 (n=438)
# Concept cosine [train] real=0.6245 random=0.3679 (n=3630)

# Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
# Fetching 9 files: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████| 9/9 [00:00<?, ?it/s]
# Reconstruction complete: |                                                                                        |  0.00B /  0.00B            
# Download complete:                                                                                                         |  0.00B            
# Co-occurrence pairs saved.
# Training lines: 27216
# Vocabulary size: 8755
# Dependency pairs: 178808
# Co-occurrence pairs: 1587726
# Cross-hemistich pairs: 32808 (x3)
# Concept (cluster) pairs: 7480 (x10)
# Total pairs: 1939758
# Parsing Saadi: 100%|██████████████████████████████████████████████████████████████████████████████████| 1513/1513 [00:00<00:00, 4004.75mesra/s]
# Validation pairs: 93894
# Epoch 1/500 | Loss: 2.5992 | Val loss: 2.5791
# Best model saved!
# Epoch 2/500 | Loss: 2.4042 | Val loss: 2.5580
# Best model saved!
# Epoch 3/500 | Loss: 2.3043 | Val loss: 2.5583
# Early stopping counter: 1/5
# Epoch 4/500 | Loss: 2.2315 | Val loss: 2.5666
# Early stopping counter: 2/5
# Epoch 5/500 | Loss: 2.1706 | Val loss: 2.5818
# Early stopping counter: 3/5
# Epoch 6/500 | Loss: 2.1206 | Val loss: 2.6043
# Early stopping counter: 4/5
# Epoch 7/500 | Loss: 2.0778 | Val loss: 2.6285
# Early stopping counter: 5/5
# Early stopping at epoch 7
# Best model loaded (epoch 2, val loss 2.5580)
# Rhyme cosine [train] real=0.6426 random=0.4659 (n=11062)
# Rhyme cosine [val] real=0.5702 random=0.4781 (n=871)
# Concept cosine [held-out] real=0.8212 random=0.3562 (n=683)
# Concept cosine [train] real=0.8493 random=0.3429 (n=7480)