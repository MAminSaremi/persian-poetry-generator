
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
PAD_TOKEN = "<pad>"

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

for special_token in [SOS_TOKEN, EOS_TOKEN,PAD_TOKEN]:
    if special_token not in base_word_to_id:
        vocab.append(special_token)

word_to_id = {
    word: index
    for index, word in enumerate(vocab)
}

sos_id = word_to_id[SOS_TOKEN]
eos_id = word_to_id[EOS_TOKEN]
unk_id = word_to_id[UNK_TOKEN]
pad_id = word_to_id[PAD_TOKEN]

# اضافه کردن بردارهای جدید برای SOS و EOS
extra_embeddings = torch.empty(
    2,
    embedding_weight.size(1)
).uniform_(-0.05, 0.05)
pad_embedding = torch.zeros(
    1,
    embedding_weight.size(1)
)

embedding_weight = torch.cat(
    [embedding_weight, extra_embeddings,pad_embedding],
    dim=0
)

assert embedding_weight.size(0) == len(vocab)


# =====================================================
# 4. SEQ2SEQ DATASET
# =====================================================

class Seq2SeqDataset(Dataset):
    def __init__(self,beyts,sos_id,eos_id):
        super().__init__()
        self.samples = []
        for sourcea_ids , target_ids in beyts:
            decoder_input = [sos_id]+target_ids
            decoder_target = target_ids + [eos_id]
            self.samples.append((sourcea_ids , decoder_input , decoder_target))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, index):
        return self.samples[index]


from torch.nn.utils.rnn import pad_sequence , pack_padded_sequence , pad_packed_sequence
def collate_fn(batch):
    source = [torch.tensor(item[0]) for item in batch]
    decoder_input = [torch.tensor(item[1]) for item in batch]
    decoder_output = [torch.tensor(item[2]) for item in batch]

    source = pad_sequence( source , batch_first=True ,padding_value=pad_id )
    decoder_input = pad_sequence( decoder_input , batch_first=True ,padding_value=pad_id )
    decoder_output = pad_sequence( decoder_output , batch_first=True ,padding_value=pad_id )

    source_lengths = torch.tensor([len(item[0]) for item in batch],dtype=torch.long)
    decoder_lengths = torch.tensor([len(item[1]) for item in batch] , dtype= torch.long)

    return source, decoder_input, decoder_output,source_lengths , decoder_lengths

# =====================================================
# 5. LSTM ENCODER-DECODER
# =====================================================

class LSTMEncoderDecoder(nn.Module):

    def __init__(
        self,
        embedding_layer,
        hidden_dim,
        vocab_size
    ):
        super().__init__()

        emb_dim = embedding_weight.size(1)

        self.embedding = embedding_layer
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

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

    def forward(self, source, decoder_input,source_lengths , decoder_lengths):

        # -------------------------
        # Encoder
        # -------------------------

        source_embedded = self.embedding(source)
        packed_source = pack_padded_sequence(
            source_embedded,
            source_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
            )
        
        _, encoder_state = self.encoder(
            packed_source
        )

        # encoder_state شامل h_n و c_n است

        # -------------------------
        # Decoder
        # -------------------------

        decoder_embedded = self.embedding(
            decoder_input
        )
        packed_decoder= pack_padded_sequence(
            decoder_embedded,
            decoder_lengths.cpu(),
            batch_first= True,
            enforce_sorted= False
        )
        decoder_output, _ = self.decoder(
            packed_decoder,
            encoder_state
        )

        decoder_output, _ = pad_packed_sequence(

                decoder_output,
                batch_first=True,
                total_length=decoder_input.size(1)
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

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    token_count = 0

    for source, decoder_input, decoder_output , source_lengths ,decoder_lengths in loader:

        source = source.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_output = decoder_output.to(DEVICE)

        with torch.set_grad_enabled(training):

            logits = model(
                source,
                decoder_input,
                source_lengths,
                decoder_lengths
            )

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                decoder_output.reshape(-1)
            )

            if training:

                optimizer.zero_grad()

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                optimizer.step()

        n = (decoder_output != pad_id).sum().item()

        total_loss += loss.item() * n
        token_count += n

    if token_count == 0:
        raise ValueError("Dataset contains no target tokens.")

    return total_loss / token_count


# =====================================================
# 7. TEXT GENERATION
# =====================================================

@torch.no_grad()
def generation(
    model,
    prompt,
    word_to_id,
    vocab,
    sos_id,
    eos_id,
    new_tokens=35,
    temperature=0.7,
    top_k=10
):

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    model.eval()

    # -------------------------
    # Encoder input
    # -------------------------

    prompt = normalizer.normalize(prompt)
    words = tokenize(prompt)

    if not words:
        raise ValueError("Prompt is empty.")

    source_ids = [
        word_to_id.get(word, unk_id)
        for word in words
    ]

    source = torch.tensor(
        [source_ids],
        dtype=torch.long,
        device=DEVICE
    )

    # -------------------------
    # Encoder
    # -------------------------

    source_embedded = model.embedding(source)

    _, (hidden, cell) = model.encoder(source_embedded)

    # -------------------------
    # Decoder starts with SOS
    # -------------------------

    current_token = torch.tensor(
        [[sos_id]],
        dtype=torch.long,
        device=DEVICE
    )

    generated = []

    # -------------------------
    # Autoregressive generation
    # -------------------------

    for _ in range(new_tokens):

        decoder_embedded = model.embedding(current_token)

        output, (hidden, cell) = model.decoder(
            decoder_embedded,
            (hidden, cell)
        )

        logits = model.hidden_to_vocab(output)

        scores = logits[0, -1, :] / temperature

        # جلوگیری از تولید توکن‌های ویژه
        scores[sos_id] = -float("inf")
        scores[unk_id] = -float("inf")
        scores[pad_id] = -float("inf")

        k = min(top_k, len(vocab) - 3)

        values, indices = torch.topk(scores, k)

        probs = torch.softmax(values, dim=-1)

        choice = torch.multinomial(probs, 1)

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

    return result

# =====================================================
# 8. MAIN
# =====================================================
prompts = [
"بنی‌آدم اعضای یکدیگرند که در آفرینش ز یک گوهرند",
"به جهان خرم از آنم که جهان خرم از اوست",
"دلم به یاد تو هر شب بهانه می‌گیرد",
"اگر خردمند باشی و نیک اندیشی",
"بهار آمد و گل در چمن شکوفا شد",
"در این شب تاریک به دنبال روشنایی می‌گشتم"
]
from sklearn.model_selection import train_test_split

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
    print("Number of lines:", len(lines))
    print("First 10 lines:", lines[:10])
    print("Even number of lines:", len(lines) % 2 == 0)

    beyts =[]
    for i in range(0, len(lines),2):
        source = lines[i]
        target = lines[i+1]
        beyts.append((source , target))
    print("Number of beyts:", len(beyts))

 
    # -------------------------
    # Train / Validation split
    # -------------------------


    split_idx = int(len(beyts) * 0.9)

    train_beyts = beyts[:split_idx]
    val_beyts = beyts[split_idx:]

    print("Train beyts:", len(train_beyts))
    print("Validation beyts:", len(val_beyts))

    def encode_sentense(sentense , word_to_id):
        tokens = tokenize(sentense)
        tokens_id = [word_to_id.get(word, unk_id) for word in tokens]
        return tokens_id
    
    encoded_beyts =[]

    for source , target in train_beyts:
        source = normalizer.normalize(source)
        target = normalizer.normalize(target)
        source_id = encode_sentense(source , word_to_id)
        target_id = encode_sentense(target , word_to_id)
        encoded_beyts.append((source_id,target_id))

    encoded_val_beyts = []

    for source, target in val_beyts:
        source = normalizer.normalize(source)
        target = normalizer.normalize(target)
        source_ids = encode_sentense(source, word_to_id)
        target_ids = encode_sentense(target, word_to_id)
        encoded_val_beyts.append((source_ids, target_ids))

    print("Source:", train_beyts[0][0])
    print("Source IDs:", encoded_beyts[0][0])

    print("Target:", train_beyts[0][1])
    print("Target IDs:", encoded_beyts[0][1])

    print("Base vocab:", len(base_vocab))
    print("New vocab:", len(vocab))
    print("Embedding shape:", embedding_weight.shape)
    print("SOS ID:", sos_id)
    print("EOS ID:", eos_id)
    print("UNK ID:", unk_id)

    embedding_layer = nn.Embedding.from_pretrained(
    embedding_weight,
    freeze=False,
    padding_idx=pad_id
    )
    print(embedding_layer.weight.shape)


    # -------------------------
    # Create datasets
    # -------------------------

    train_dataset = Seq2SeqDataset(
    encoded_beyts,
    sos_id,
    eos_id
)

    val_dataset = Seq2SeqDataset(
        encoded_val_beyts,
        sos_id,
        eos_id
    )


    train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)

    source, decoder_input, decoder_output, source_lengths, decoder_lengths = next(iter(train_loader))
    
    print("Source shape:", source.shape)
    print("Decoder input shape:", decoder_input.shape)
    print("Decoder output shape:", decoder_output.shape)
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn
    )

    # -------------------------
    # Model
    # -------------------------

    model = LSTMEncoderDecoder(
        embedding_layer,
        HIDDEN_DIM,
        len(vocab)
    ).to(DEVICE)

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    print(f"Device: {DEVICE}")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # -------------------------
    # Training loop
    # -------------------------

    best_val = float("inf")
    patience_counter = 0

    checkpoint_path = DATA_PATH.with_name(
        "beyts_seq2seq_model.pt"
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

# Epoch 01 | Train loss 6.8161 | Val loss 5.4357 | Val PPL 229.45
# Best model saved!
# Epoch 02 | Train loss 6.0430 | Val loss 5.3707 | Val PPL 215.02
# Best model saved!
# Epoch 03 | Train loss 5.9759 | Val loss 5.3354 | Val PPL 207.55
# Best model saved!
# Epoch 04 | Train loss 5.9181 | Val loss 5.3188 | Val PPL 204.13
# Best model saved!
# Epoch 05 | Train loss 5.8712 | Val loss 5.3015 | Val PPL 200.64
# Best model saved!
# Epoch 06 | Train loss 5.8305 | Val loss 5.2846 | Val PPL 197.28
# Best model saved!
# Epoch 07 | Train loss 5.7939 | Val loss 5.2668 | Val PPL 193.79
# Best model saved!
# Epoch 08 | Train loss 5.7580 | Val loss 5.2480 | Val PPL 190.18
# Best model saved!
# Epoch 09 | Train loss 5.7233 | Val loss 5.2340 | Val PPL 187.55
# Best model saved!
# Epoch 10 | Train loss 5.6888 | Val loss 5.2178 | Val PPL 184.52
# Best model saved!
# Epoch 11 | Train loss 5.6544 | Val loss 5.1976 | Val PPL 180.84
# Best model saved!
# Epoch 12 | Train loss 5.6206 | Val loss 5.1764 | Val PPL 177.04
# Best model saved!
# Epoch 13 | Train loss 5.5872 | Val loss 5.1563 | Val PPL 173.52
# Best model saved!
# Epoch 14 | Train loss 5.5544 | Val loss 5.1367 | Val PPL 170.15
# Best model saved!
# Epoch 15 | Train loss 5.5212 | Val loss 5.1178 | Val PPL 166.97
# Best model saved!
# Epoch 16 | Train loss 5.4877 | Val loss 5.1008 | Val PPL 164.16
# Best model saved!
# Epoch 17 | Train loss 5.4552 | Val loss 5.0846 | Val PPL 161.51
# Best model saved!
# Epoch 18 | Train loss 5.4233 | Val loss 5.0720 | Val PPL 159.49
# Best model saved!
# Epoch 19 | Train loss 5.3910 | Val loss 5.0621 | Val PPL 157.92
# Best model saved!
# Epoch 20 | Train loss 5.3592 | Val loss 5.0548 | Val PPL 156.78
# Best model saved!
# Epoch 21 | Train loss 5.3281 | Val loss 5.0486 | Val PPL 155.81
# Best model saved!
# Epoch 22 | Train loss 5.2974 | Val loss 5.0420 | Val PPL 154.77
# Best model saved!
# Epoch 23 | Train loss 5.2669 | Val loss 5.0345 | Val PPL 153.63
# Best model saved!
# Epoch 24 | Train loss 5.2372 | Val loss 5.0264 | Val PPL 152.39
# Best model saved!
# Epoch 25 | Train loss 5.2098 | Val loss 5.0194 | Val PPL 151.31
# Best model saved!
# Epoch 26 | Train loss 5.1844 | Val loss 5.0176 | Val PPL 151.05
# Best model saved!
# Epoch 27 | Train loss 5.1570 | Val loss 5.0159 | Val PPL 150.79
# Best model saved!
# Epoch 28 | Train loss 5.1266 | Val loss 5.0154 | Val PPL 150.72
# Best model saved!
# Epoch 29 | Train loss 5.0946 | Val loss 5.0160 | Val PPL 150.80
# Early stopping counter: 1/15
# Epoch 30 | Train loss 5.0625 | Val loss 5.0172 | Val PPL 150.99
# Early stopping counter: 2/15
# Epoch 31 | Train loss 5.0304 | Val loss 5.0175 | Val PPL 151.03
# Early stopping counter: 3/15
# Epoch 32 | Train loss 4.9979 | Val loss 5.0157 | Val PPL 150.76
# Early stopping counter: 4/15
# Epoch 33 | Train loss 4.9651 | Val loss 5.0130 | Val PPL 150.35
# Best model saved!
# Epoch 34 | Train loss 4.9317 | Val loss 5.0102 | Val PPL 149.94
# Best model saved!
# Epoch 35 | Train loss 4.8983 | Val loss 5.0103 | Val PPL 149.95
# Early stopping counter: 1/15
# Epoch 36 | Train loss 4.8658 | Val loss 5.0094 | Val PPL 149.82
# Best model saved!
# Epoch 37 | Train loss 4.8319 | Val loss 5.0115 | Val PPL 150.13
# Early stopping counter: 1/15
# Epoch 38 | Train loss 4.7969 | Val loss 5.0153 | Val PPL 150.70
# Early stopping counter: 2/15
# Epoch 39 | Train loss 4.7616 | Val loss 5.0192 | Val PPL 151.28
# Early stopping counter: 3/15
# Epoch 40 | Train loss 4.7266 | Val loss 5.0224 | Val PPL 151.78
# Early stopping counter: 4/15
# Epoch 41 | Train loss 4.6922 | Val loss 5.0241 | Val PPL 152.03
# Early stopping counter: 5/15
# Epoch 42 | Train loss 4.6586 | Val loss 5.0248 | Val PPL 152.14
# Early stopping counter: 6/15
# Epoch 43 | Train loss 4.6266 | Val loss 5.0273 | Val PPL 152.51
# Early stopping counter: 7/15
# Epoch 44 | Train loss 4.5954 | Val loss 5.0266 | Val PPL 152.41
# Early stopping counter: 8/15
# Epoch 45 | Train loss 4.5639 | Val loss 5.0248 | Val PPL 152.14
# Early stopping counter: 9/15
# Epoch 46 | Train loss 4.5324 | Val loss 5.0374 | Val PPL 154.06
# Early stopping counter: 10/15
# Epoch 47 | Train loss 4.5007 | Val loss 5.0596 | Val PPL 157.53
# Early stopping counter: 11/15
# Epoch 48 | Train loss 4.4692 | Val loss 5.0727 | Val PPL 159.60
# Early stopping counter: 12/15
# Epoch 49 | Train loss 4.4349 | Val loss 5.0817 | Val PPL 161.05
# Early stopping counter: 13/15
# Epoch 50 | Train loss 4.3997 | Val loss 5.0904 | Val PPL 162.46
# Early stopping counter: 14/15
# Epoch 51 | Train loss 4.3642 | Val loss 5.0987 | Val PPL 163.81
# Early stopping counter: 15/15
# Early stopping at epoch 51
# Best model loaded successfully!

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند که در آفرینش ز یک گوهرند
# Generated text:
# به دست و دنیا و حق به جهان چون پای هست

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست
# Generated text:
# به دست و سر دست و دل بر دست بر کوی

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد
# Generated text:
# که با خود تو چون نظر به سر از آن کنی

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی
# Generated text:
# که با همه او در میان و سر بر او

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد
# Generated text:
# از سر و زلف در جهان بر من دوست

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم
# Generated text:
# و دست به دست تو در دل از آن جان بود