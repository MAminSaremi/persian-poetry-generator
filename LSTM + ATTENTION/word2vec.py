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

def main():
    
    with DATA_PATH.open('r', encoding='utf-8') as f:

        lines = [line.strip()for line in f if line.strip()]
    # حذف خط معرفی تعداد ابیات
    lines = [line for line in lines if not line.startswith('number of beyts:')]

    split = int(len(lines) * 0.9)

    train_lines = lines[:split]
    val_lines = lines[split:]

    train_tokens = [ word for line in train_lines for word in tokenize(line)]

    val_tokens = [ word for line in val_lines for word in tokenize(line)]

    vocab, word_to_id, word_count = make_vocab(train_tokens)

    syntax_pairs = dependency_pairs(train_lines, word_to_id)
    torch.save(syntax_pairs, "syntax_pairs.pt")
    print("Dependency pairs saved.")

    cooccurrence_pairs = skip_gram_pairs(train_tokens,word_to_id,WINDOWSIZE)
    torch.save(cooccurrence_pairs, "cooccurrence_pairs.pt")
    print("Co-occurrence pairs saved.")

    pairs = syntax_pairs + cooccurrence_pairs

    print("Training lines:", len(train_lines))
    print("Vocabulary size:", len(vocab))
    print("Dependency pairs:", len(syntax_pairs))
    print("Co-occurrence pairs:", len(cooccurrence_pairs))
    print("Total pairs:", len(pairs))

    vocab_size = len(word_to_id)
    dataset = negative_sample(pairs, vocab_size , word_count , NUM_NEGATIVE_SAMPLES)
    dataloader = DataLoader(dataset , batch_size=512 , shuffle=True)
    model = word2vec(vocab_size , EMBED_DIM)
    embedding_model =word2vec_model(model , learning_rate , epochs=EPOCHS , dataloader=dataloader)
    torch.save(
    {
        # وزن ها
        "model_state_dict": embedding_model.state_dict(),
        # فهرست کلمات
        "vocab": vocab,

        "word_to_id": word_to_id,
        "embedding_dim": EMBED_DIM
    },
    "word2vec_checkpoint.pt")   

    torch.save(
    {
        "embeddings": embedding_model.center_embedding.weight.detach().cpu(),
        "word_to_id": word_to_id
    },
    "saadi_embeddings.pt")

    

if __name__ == '__main__':
    main()
