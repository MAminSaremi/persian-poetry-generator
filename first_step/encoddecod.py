
import random
import math
import re
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from hazm import Normalizer, WordTokenizer


# =====================================================
# 1. CONFIGURATION
# =====================================================

SEED = 2026

DATA_PATH = Path(__file__).with_name("saadi.txt")

WORD2VEC_PATH = Path(__file__).with_name("word2vec_checkpoint.pt")
EMBEDDING_PATH = Path(__file__).with_name("saadi_embeddings.pt")

SEQ_LEN = 25
BATCH_SIZE = 32
EMBED_DIM = 100
HIDDEN_DIM = 256

EPOCHS = 500
LEARNING_RATE = 0.0001
PATIENCE = 15

MIN_FREQ = 2

SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =====================================================
# 2. TEXT PREPROCESSING
# =====================================================

normalizer = Normalizer()
tokenizer = WordTokenizer()


def tokenize(text):
    text = normalizer.normalize(text)
    return tokenizer.tokenize(text)


# =====================================================
# 3. LOAD WORD2VEC CHECKPOINT AND EMBEDDINGS
# =====================================================

word2vec_checkpoint = torch.load(
    WORD2VEC_PATH,
    map_location="cpu",
    weights_only=True
)

embedding_checkpoint = torch.load(
    EMBEDDING_PATH,
    map_location="cpu",
    weights_only=True
)

base_vocab = word2vec_checkpoint["vocab"]

base_word_to_id = word2vec_checkpoint["word_to_id"]

embedding_weight = embedding_checkpoint["embeddings"]

embedding_word_to_id = embedding_checkpoint["word_to_id"]

# بررسی هماهنگی Vocabulary و ماتریس Embedding
assert base_word_to_id == embedding_word_to_id, (
    "Vocabulary mismatch between Word2Vec checkpoint "
    "and embedding checkpoint."
)

assert len(base_vocab) == embedding_weight.size(0), (
    "Vocabulary size and embedding matrix size do not match."
)

assert embedding_weight.size(1) == EMBED_DIM, (
    "Embedding dimension does not match EMBED_DIM."
)

# اضافه کردن SOS و EOS به Vocabulary
vocab = list(base_vocab)

for special_token in [SOS_TOKEN, EOS_TOKEN]:
    if special_token not in base_word_to_id:
        vocab.append(special_token)

word_to_id = {
    word: index
    for index, word in enumerate(vocab)
}

sos_id = word_to_id[SOS_TOKEN]
eos_id = word_to_id[EOS_TOKEN]
unk_id = word_to_id[UNK_TOKEN]

# اضافه کردن بردارهای جدید برای SOS و EOS
extra_embeddings = torch.empty(
    2,
    embedding_weight.size(1)
).uniform_(-0.05, 0.05)

embedding_weight = torch.cat(
    [embedding_weight, extra_embeddings],
    dim=0
)

assert embedding_weight.size(0) == len(vocab)


# =====================================================
# 4. SEQ2SEQ DATASET
# =====================================================

class Seq2SeqDataset(Dataset):

    def __init__(self,token_ids,seq_len,sos_id,eos_id):
        super().__init__()
        self.samples = []
        self.seq_len = seq_len
        
        for start in range(0, len(token_ids) - 2 * seq_len + 1 ,seq_len):

            source = token_ids[start:start + seq_len]

            target = token_ids[start + seq_len: start + seq_len * 2  - 1]

          
            target = target + [eos_id]

           
            decoder_input = [sos_id] + target[:-1]

            self.samples.append((source, decoder_input, target))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, index):
        source, decoder_input, target = self.samples[index]
        return (
            torch.tensor(source, dtype=torch.long),
            torch.tensor(decoder_input, dtype=torch.long),
            torch.tensor(target, dtype=torch.long)
        )


# =====================================================
# 5. LSTM ENCODER-DECODER
# =====================================================

class LSTMEncoderDecoder(nn.Module):

    def __init__(self,embedding_weight,hidden_dim,vocab_size):
        super().__init__()

        emb_dim = embedding_weight.size(1)

        self.embedding = nn.Embedding.from_pretrained(
            embedding_weight.clone(),
            freeze=False
        )

        self.encoder = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.decoder = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.hidden_to_vocab = nn.Linear(
            hidden_dim,
            vocab_size
        )

    def forward(self, source, decoder_input):

        # -------------------------
        # Encoder
        # -------------------------

        source_embedded = self.embedding(source)

        _, encoder_state = self.encoder(
            source_embedded
        )

        # encoder_state شامل h_n و c_n است

        # -------------------------
        # Decoder
        # -------------------------

        decoder_embedded = self.embedding(
            decoder_input
        )

        decoder_output, _ = self.decoder(
            decoder_embedded,
            encoder_state
        )

        # -------------------------
        # Vocabulary prediction
        # -------------------------

        logits = self.hidden_to_vocab(
            decoder_output
        )

        return logits


# =====================================================
# 6. TRAINING AND VALIDATION
# =====================================================

def run_epoch(model,loader,criterion,optimizer=None):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    token_count = 0

    for source, decoder_input, target in loader:

        source = source.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        target = target.to(DEVICE)

        with torch.set_grad_enabled(training):

            logits = model(
                source,
                decoder_input
            )

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                target.reshape(-1)
            )

            if training:

                optimizer.zero_grad()

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                optimizer.step()

        n = target.numel()

        total_loss += loss.item() * n
        token_count += n

    if token_count == 0:
        raise ValueError("Dataset contains no target tokens.")

    return total_loss / token_count


# =====================================================
# 7. TEXT GENERATION
# =====================================================

@torch.no_grad()
def generation(model,prompt,word_to_id,vocab,sos_id,eos_id,new_tokens=35,temperature=1.0,top_k=20):

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    model.eval()

    words = tokenize(prompt)

    if not words:
        raise ValueError("Prompt is empty.")

    # -------------------------
    # Encoder input
    # -------------------------

    source_ids = [
        word_to_id.get(word, 0)
        for word in words
    ]

    
    source_ids = source_ids[-SEQ_LEN:]

    source = torch.tensor(
        [source_ids],
        dtype=torch.long,
        device=DEVICE
    )

    source_embedded = model.embedding(source)

    _, hidden = model.encoder(source_embedded)

    # -------------------------
    # Decoder starts with SOS
    # -------------------------

    current_token = torch.tensor(
        [[sos_id]],
        dtype=torch.long,
        device=DEVICE
    )

    generated = list(words)

    # -------------------------
    # Autoregressive generation
    # -------------------------

    for _ in range(new_tokens):

        embedded_token = model.embedding(
            current_token
        )

        output, hidden = model.decoder(
            embedded_token,
            hidden
        )

        logits = model.hidden_to_vocab(output)

        scores = logits[0, -1, :] / temperature

        # جلوگیری از تولید SOS و UNK
        scores[sos_id] = -float("inf")
        scores[unk_id] = -float("inf")

        k = min(top_k, len(vocab) - 2)

        values, indices = torch.topk(
            scores,
            k
        )

        probs = torch.softmax(
            values,
            dim=-1
        )

        choice = torch.multinomial(
            probs,
            1
        )

        next_id = indices[choice].item()

        # پایان تولید
        if next_id == eos_id:
            break

        generated.append(vocab[next_id])

        
        current_token = torch.tensor(
            [[next_id]],
            dtype=torch.long,
            device=DEVICE
        )

    result = " ".join(generated)

    return re.sub(
        r"\s+([.,!?;:])",
        r"\1",
        result
    )


# =====================================================
# 8. MAIN
# =====================================================
prompts = [
"بنی‌آدم اعضای یکدیگرند که در آفرینش ز یک گوهرند",
"به جهان خرم از آنم که جهان خرم از اوست",
"دلم به یاد تو هر شب بهانه می‌گیرد",
"اگر خردمند باشی و نیک اندیشی",
"بهار آمد و گل در چمن شکوفا شد",
"در این شب تاریک به دنبال روشنایی می‌گشتم",
'از همگان بی نیاز و بر همه مشفق'
]

def main():

    # -------------------------
    # Load Saadi text
    # -------------------------

    with DATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as f:

        lines = [
            line.strip()
            for line in f
            if line.strip()
        ]

    lines = [
        line
        for line in lines
        if not line.startswith("number of beyts:")
    ]

    # -------------------------
    # Train / Validation split
    # -------------------------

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

    # -------------------------
    # Convert words to IDs
    # -------------------------

    train_ids = [
        word_to_id.get(word, unk_id)
        for word in train_tokens
    ]

    val_ids = [
        word_to_id.get(word, unk_id)
        for word in val_tokens
    ]

    # -------------------------
    # Create datasets
    # -------------------------

    train_dataset = Seq2SeqDataset(
        train_ids,
        SEQ_LEN,
        sos_id,
        eos_id
    )

    val_dataset = Seq2SeqDataset(
        val_ids,
        SEQ_LEN,
        sos_id,
        eos_id
    )

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError(
            "Dataset is too small for the selected SEQ_LEN."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # -------------------------
    # Model
    # -------------------------

    model = LSTMEncoderDecoder(
        embedding_weight,
        HIDDEN_DIM,
        len(vocab)
    ).to(DEVICE)

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss()

    print(f"Device: {DEVICE}")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Train tokens: {len(train_tokens)}")
    print(f"Validation tokens: {len(val_tokens)}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # -------------------------
    # Training loop
    # -------------------------

    best_val = float("inf")
    patience_counter = 0

    checkpoint_path = DATA_PATH.with_name(
        "best_seq2seq_model.pt"
    )

    for epoch in range(1, EPOCHS + 1):

        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss = run_epoch(
            model,
            val_loader,
            criterion
        )

        perplexity = (
            math.exp(val_loss)
            if val_loss < 80
            else float("inf")
        )

        print(
            f"Epoch {epoch:02d} "
            f"| Train loss {train_loss:.4f} "
            f"| Val loss {val_loss:.4f} "
            f"| Val PPL {perplexity:.2f}"
        )

        if val_loss < best_val:

            best_val = val_loss
            patience_counter = 0

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "vocab": vocab,
                    "word_to_id": word_to_id,
                    "sos_id": sos_id,
                    "eos_id": eos_id,
                    "hidden_dim": HIDDEN_DIM,
                    "embedding_dim": EMBED_DIM
                },
                checkpoint_path
            )

            print("Best model saved!")

        else:

            patience_counter += 1

            print(
                f"Early stopping counter: "
                f"{patience_counter}/{PATIENCE}"
            )

        if patience_counter >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    # # -------------------------
    # Load best checkpoint
    # -------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    print("Best model loaded successfully!")

    # -------------------------
    # Generate text
    # -------------------------

    print("\nGenerated text:\n")


    for i, prompt in enumerate(prompts, start=1):

        result = generation(
            model=model,
            prompt=prompt,
            word_to_id=word_to_id,
            vocab=vocab,
            sos_id=sos_id,
            eos_id=eos_id,
            new_tokens=35,
            temperature=1.0,
            top_k=20
        )

        print(f"\n{'=' * 60}")
        print(f"Prompt {i}: {prompt}")
        print(f"Generated text:\n{result}")


if __name__ == "__main__":
    main()

# Epoch 01 | Train loss 7.4431 | Val loss 6.1476 | Val PPL 467.60
# Best model saved!
# Epoch 02 | Train loss 6.7206 | Val loss 6.1084 | Val PPL 449.64
# Best model saved!
# Epoch 03 | Train loss 6.6586 | Val loss 6.0537 | Val PPL 425.69
# Best model saved!
# Epoch 04 | Train loss 6.6085 | Val loss 6.0030 | Val PPL 404.64
# Best model saved!
# Epoch 05 | Train loss 6.5782 | Val loss 5.9662 | Val PPL 390.03
# Best model saved!
# Epoch 06 | Train loss 6.5545 | Val loss 5.9466 | Val PPL 382.46
# Best model saved!
# Epoch 07 | Train loss 6.5306 | Val loss 5.9184 | Val PPL 371.82
# Best model saved!
# Epoch 08 | Train loss 6.5055 | Val loss 5.8950 | Val PPL 363.23
# Best model saved!
# Epoch 09 | Train loss 6.4806 | Val loss 5.8638 | Val PPL 352.07
# Best model saved!
# Epoch 10 | Train loss 6.4554 | Val loss 5.8568 | Val PPL 349.59
# Best model saved!
# Epoch 11 | Train loss 6.4309 | Val loss 5.8398 | Val PPL 343.73
# Best model saved!
# Epoch 12 | Train loss 6.4062 | Val loss 5.8077 | Val PPL 332.85
# Best model saved!
# Epoch 13 | Train loss 6.3821 | Val loss 5.7739 | Val PPL 321.80
# Best model saved!
# Epoch 14 | Train loss 6.3584 | Val loss 5.7637 | Val PPL 318.52
# Best model saved!
# Epoch 15 | Train loss 6.3348 | Val loss 5.7443 | Val PPL 312.41
# Best model saved!
# Epoch 16 | Train loss 6.3108 | Val loss 5.7228 | Val PPL 305.75
# Best model saved!
# Epoch 17 | Train loss 6.2877 | Val loss 5.7141 | Val PPL 303.10
# Best model saved!
# Epoch 18 | Train loss 6.2644 | Val loss 5.6819 | Val PPL 293.51
# Best model saved!
# Epoch 19 | Train loss 6.2416 | Val loss 5.6891 | Val PPL 295.64
# Early stopping counter: 1/15
# Epoch 20 | Train loss 6.2188 | Val loss 5.6671 | Val PPL 289.18
# Best model saved!
# Epoch 21 | Train loss 6.1969 | Val loss 5.6406 | Val PPL 281.62
# Best model saved!
# Epoch 22 | Train loss 6.1750 | Val loss 5.6372 | Val PPL 280.67
# Best model saved!
# Epoch 23 | Train loss 6.1542 | Val loss 5.6302 | Val PPL 278.71
# Best model saved!
# Epoch 24 | Train loss 6.1333 | Val loss 5.6273 | Val PPL 277.92
# Best model saved!
# Epoch 25 | Train loss 6.1128 | Val loss 5.6056 | Val PPL 271.96
# Best model saved!
# Epoch 26 | Train loss 6.0922 | Val loss 5.5964 | Val PPL 269.47
# Best model saved!
# Epoch 27 | Train loss 6.0720 | Val loss 5.6063 | Val PPL 272.12
# Early stopping counter: 1/15
# Epoch 28 | Train loss 6.0519 | Val loss 5.5820 | Val PPL 265.62
# Best model saved!
# Epoch 29 | Train loss 6.0315 | Val loss 5.5855 | Val PPL 266.53
# Early stopping counter: 1/15
# Epoch 30 | Train loss 6.0114 | Val loss 5.5677 | Val PPL 261.83
# Best model saved!
# Epoch 31 | Train loss 5.9915 | Val loss 5.5591 | Val PPL 259.59
# Best model saved!
# Epoch 32 | Train loss 5.9718 | Val loss 5.5590 | Val PPL 259.57
# Best model saved!
# Epoch 33 | Train loss 5.9511 | Val loss 5.5457 | Val PPL 256.12
# Best model saved!
# Epoch 34 | Train loss 5.9307 | Val loss 5.5451 | Val PPL 255.98
# Best model saved!
# Epoch 35 | Train loss 5.9103 | Val loss 5.5501 | Val PPL 257.27
# Early stopping counter: 1/15
# Epoch 36 | Train loss 5.8899 | Val loss 5.5263 | Val PPL 251.22
# Best model saved!
# Epoch 37 | Train loss 5.8694 | Val loss 5.5269 | Val PPL 251.36
# Early stopping counter: 1/15
# Epoch 38 | Train loss 5.8493 | Val loss 5.5387 | Val PPL 254.35
# Early stopping counter: 2/15
# Epoch 39 | Train loss 5.8293 | Val loss 5.5307 | Val PPL 252.33
# Early stopping counter: 3/15
# Epoch 40 | Train loss 5.8089 | Val loss 5.5092 | Val PPL 246.94
# Best model saved!
# Epoch 41 | Train loss 5.7891 | Val loss 5.5137 | Val PPL 248.06
# Early stopping counter: 1/15
# Epoch 42 | Train loss 5.7694 | Val loss 5.5146 | Val PPL 248.28
# Early stopping counter: 2/15
# Epoch 43 | Train loss 5.7501 | Val loss 5.5019 | Val PPL 245.17
# Best model saved!
# Epoch 44 | Train loss 5.7309 | Val loss 5.5168 | Val PPL 248.83
# Early stopping counter: 1/15
# Epoch 45 | Train loss 5.7115 | Val loss 5.4965 | Val PPL 243.85
# Best model saved!
# Epoch 46 | Train loss 5.6915 | Val loss 5.5028 | Val PPL 245.39
# Early stopping counter: 1/15
# Epoch 47 | Train loss 5.6721 | Val loss 5.4986 | Val PPL 244.35
# Early stopping counter: 2/15
# Epoch 48 | Train loss 5.6524 | Val loss 5.4996 | Val PPL 244.59
# Early stopping counter: 3/15
# Epoch 49 | Train loss 5.6336 | Val loss 5.4847 | Val PPL 240.98
# Best model saved!
# Epoch 50 | Train loss 5.6142 | Val loss 5.4914 | Val PPL 242.59
# Early stopping counter: 1/15
# Epoch 51 | Train loss 5.5947 | Val loss 5.4766 | Val PPL 239.03
# Best model saved!
# Epoch 52 | Train loss 5.5758 | Val loss 5.4895 | Val PPL 242.14
# Early stopping counter: 1/15
# Epoch 53 | Train loss 5.5567 | Val loss 5.4695 | Val PPL 237.33
# Best model saved!
# Epoch 54 | Train loss 5.5373 | Val loss 5.4802 | Val PPL 239.90
# Early stopping counter: 1/15
# Epoch 55 | Train loss 5.5182 | Val loss 5.4796 | Val PPL 239.75
# Early stopping counter: 2/15
# Epoch 56 | Train loss 5.4995 | Val loss 5.4734 | Val PPL 238.27
# Early stopping counter: 3/15
# Epoch 57 | Train loss 5.4807 | Val loss 5.4756 | Val PPL 238.79
# Early stopping counter: 4/15
# Epoch 58 | Train loss 5.4620 | Val loss 5.4777 | Val PPL 239.29
# Early stopping counter: 5/15
# Epoch 59 | Train loss 5.4434 | Val loss 5.4755 | Val PPL 238.77
# Early stopping counter: 6/15
# Epoch 60 | Train loss 5.4250 | Val loss 5.4817 | Val PPL 240.26
# Early stopping counter: 7/15
# Epoch 61 | Train loss 5.4065 | Val loss 5.4715 | Val PPL 237.82
# Early stopping counter: 8/15
# Epoch 62 | Train loss 5.3883 | Val loss 5.4711 | Val PPL 237.72
# Early stopping counter: 9/15
# Epoch 63 | Train loss 5.3701 | Val loss 5.4752 | Val PPL 238.69
# Early stopping counter: 10/15
# Epoch 64 | Train loss 5.3520 | Val loss 5.4703 | Val PPL 237.52
# Early stopping counter: 11/15
# Epoch 65 | Train loss 5.3338 | Val loss 5.4767 | Val PPL 239.05
# Early stopping counter: 12/15
# Epoch 66 | Train loss 5.3156 | Val loss 5.4687 | Val PPL 237.16
# Best model saved!
# Epoch 67 | Train loss 5.2975 | Val loss 5.4827 | Val PPL 240.49
# Early stopping counter: 1/15
# Epoch 68 | Train loss 5.2795 | Val loss 5.4789 | Val PPL 239.59
# Early stopping counter: 2/15
# Epoch 69 | Train loss 5.2619 | Val loss 5.4762 | Val PPL 238.94
# Early stopping counter: 3/15
# Epoch 70 | Train loss 5.2441 | Val loss 5.4804 | Val PPL 239.93
# Early stopping counter: 4/15
# Epoch 71 | Train loss 5.2271 | Val loss 5.4805 | Val PPL 239.96
# Early stopping counter: 5/15
# Epoch 72 | Train loss 5.2094 | Val loss 5.4817 | Val PPL 240.25
# Early stopping counter: 6/15
# Epoch 73 | Train loss 5.1919 | Val loss 5.4813 | Val PPL 240.16
# Early stopping counter: 7/15
# Epoch 74 | Train loss 5.1744 | Val loss 5.4814 | Val PPL 240.17
# Early stopping counter: 8/15
# Epoch 75 | Train loss 5.1575 | Val loss 5.4906 | Val PPL 242.39
# Early stopping counter: 9/15
# Epoch 76 | Train loss 5.1397 | Val loss 5.4839 | Val PPL 240.79
# Early stopping counter: 10/15
# Epoch 77 | Train loss 5.1227 | Val loss 5.5018 | Val PPL 245.13
# Early stopping counter: 11/15
# Epoch 78 | Train loss 5.1055 | Val loss 5.4873 | Val PPL 241.60
# Early stopping counter: 12/15
# Epoch 79 | Train loss 5.0892 | Val loss 5.5085 | Val PPL 246.77
# Early stopping counter: 13/15
# Epoch 80 | Train loss 5.0718 | Val loss 5.5028 | Val PPL 245.37
# Early stopping counter: 14/15
# Epoch 81 | Train loss 5.0548 | Val loss 5.5043 | Val PPL 245.75
# Early stopping counter: 15/15
# Early stopping at epoch 81

# Generated text:

# بنی‌آدم اعضای یکدیگرند که در آفرینش ز یک گوهرند به چشم من گر خود از این جهان

# Device: cpu
# Vocabulary size: 9071
# Train tokens: 187590
# Validation tokens: 18895
# Train samples: 7502
# Validation samples: 754
# Best model loaded successfully!

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند که در آفرینش ز یک گوهرند
# Generated text:
# بنی‌آدم اعضای یکدیگرند که در آفرینش ز یک گوهرند چه غم خویش را بر همه عمر از

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست
# Generated text:
# به جهان خرم از آنم که جهان خرم از اوست     که بی یار بر من این در کوی دوست

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد
# Generated text:
# دلم به یاد تو هر شب بهانه می‌گیرد     که بر در سر زلف و تو

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی
# Generated text:
# اگر خردمند باشی و نیک اندیشی و بر تو نیز

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد
# Generated text:
# بهار آمد و گل در چمن شکوفا شد در آن جا که بی گل و

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم
# Generated text:
# در این شب تاریک به دنبال روشنایی می‌گشتم چو با دوستان دل و ما باشد
