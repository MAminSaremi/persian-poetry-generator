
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

LEARNING_RATE = 0.0005
PATIENCE = 15

MIN_FREQ = 2


DROPOUT = 0.3
WEIGHT_DECAY = 0.01


GEN_TEMPERATURE = 0.8
GEN_TOP_K = 15
GEN_REPETITION_PENALTY = 1.3
GEN_MIN_TOKENS = 4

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
    source_lengths = torch.tensor([len(item[0]) for item in batch],dtype=torch.long)
    decoder_lengths = torch.tensor([len(item[1]) for item in batch] , dtype= torch.long)
    source = pad_sequence( source , batch_first=True ,padding_value=pad_id )
    decoder_input = pad_sequence( decoder_input , batch_first=True ,padding_value=pad_id )
    decoder_output = pad_sequence( decoder_output , batch_first=True ,padding_value=pad_id )
    return source, decoder_input, decoder_output,source_lengths , decoder_lengths

# =====================================================
# 5. LSTM ENCODER-DECODER (WITH ATTENTION)
# =====================================================


class LuongAttention(nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()

        self.attn_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False
        )

    def forward(self, decoder_output, encoder_outputs, source_mask):

        # decoder_output : (B, T, H)
        # encoder_outputs: (B, S, H)
        # source_mask    : (B, S)  True = real token, False = padding

        keys = self.attn_proj(encoder_outputs)

        # (B, T, S)
        scores = torch.bmm(
            decoder_output,
            keys.transpose(1, 2)
        )

        # Padding positions must not receive attention
        scores = scores.masked_fill(
            ~source_mask.unsqueeze(1),
            -1e9
        )

        weights = torch.softmax(scores, dim=-1)

        # (B, T, H)
        context = torch.bmm(
            weights,
            encoder_outputs
        )

        return context, weights
        
class InputVectorAttention(nn.Module):
    def __init__(self, emb_dim , hidden_dim):
        super().__init__()
        self.attn_proj = nn.Linear(emb_dim , hidden_dim ,bias= False)
    def forward(self,decoder_output , encoder_embedded , source_mask):
        keys = self.attn_proj(encoder_embedded)
        scores = torch.bmm( decoder_output , keys.transpose(1,2))
        scores = scores.masked_fill(
            ~source_mask.unsqueeze(1),
            -1e9
        )
        weight = torch.softmax(scores , dim=-1)
        context = torch.bmm(weight , encoder_embedded)

        return context , weight

class LSTMEncoderDecoder(nn.Module):

    def __init__(self,embedding_layer,hidden_dim,vocab_size,dropout=DROPOUT):
        super().__init__()

        emb_dim = embedding_layer.embedding_dim

        self.embedding = embedding_layer
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

        # NEW: dropout layers
        self.embed_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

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

        # NEW: attention modules
        self.attention = LuongAttention(hidden_dim)
        self.input_attention = InputVectorAttention(emb_dim , hidden_dim)

        self.attention_combine = nn.Linear(
            hidden_dim * 2 + emb_dim,
            hidden_dim
        )

        self.hidden_to_vocab = nn.Linear(
            hidden_dim,
            vocab_size
        )

    
    def encode(self, source, source_lengths):

        source_embedded = self.embed_dropout(
            self.embedding(source)
        )
        packed_source = pack_padded_sequence(
            source_embedded,
            source_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
            )

        packed_outputs, encoder_state = self.encoder(
            packed_source
        )

        
        encoder_outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=source.size(1)
        )

        return encoder_outputs, encoder_state , source_embedded

    
    def attend(self, decoder_output, encoder_outputs, encoder_embedding,source_mask):

        hidden_context, hidden_weights = self.attention(
            decoder_output,
            encoder_outputs,
            source_mask
        )
        input_context , input_weight = self.input_attention(decoder_output , encoder_embedding , source_mask)
        combined = torch.tanh(
            self.attention_combine(
                torch.cat([decoder_output, hidden_context,input_context], dim=-1)
            )
        )

        combined = self.output_dropout(combined)

        return combined, (hidden_weights , input_weight)

    def forward(self, source, decoder_input,source_lengths , decoder_lengths):

        # -------------------------
        # Encoder
        # -------------------------

        
        encoder_outputs, encoder_state , encoder_embeddings= self.encode(
            source,
            source_lengths
        )

        source_mask = (source != pad_id)

        

        # -------------------------
        # Decoder
        # -------------------------

        decoder_embedded = self.embed_dropout(
            self.embedding(
                decoder_input
            )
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
        # Attention
        # -------------------------

        attended, _ = self.attend(
            decoder_output,
            encoder_outputs,
            encoder_embeddings,
            source_mask
        )

        # -------------------------
        # Vocabulary prediction
        # -------------------------

        logits = self.hidden_to_vocab(
            attended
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
    temperature=GEN_TEMPERATURE,
    top_k=GEN_TOP_K,
    repetition_penalty=GEN_REPETITION_PENALTY,
    min_tokens=GEN_MIN_TOKENS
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

    source_lengths = torch.tensor(
        [len(source_ids)],
        dtype=torch.long
    )

    # -------------------------
    # Encoder
    # -------------------------

    
    encoder_outputs, (encoder_hidden, encoder_cell) , encoder_embeddings= model.encode(
        source,
        source_lengths
    )

    source_mask = (source != pad_id)

    # -------------------------
    # Decoder starts with SOS
    # -------------------------

    current_token = torch.tensor(
        [[sos_id]],
        dtype=torch.long,
        device=DEVICE
    )

    generated = []
    generated_ids = []
    all_candidates = []
    all_candidate_ids = []

    # -------------------------
    # Autoregressive generation
    # -------------------------
    for i in range(5):
             # هر کاندید باید وضعیت مستقل داشته باشد
        hidden = encoder_hidden
        cell = encoder_cell
    
        current_token = torch.tensor(
            [[sos_id]],
            dtype=torch.long,
            device=DEVICE
        )
    
        generated = []
        generated_ids = []

        for step in range(new_tokens):

            decoder_embedded = model.embedding(current_token)

            output, (hidden, cell) = model.decoder(
                decoder_embedded,
                (hidden, cell)
            )

            # NEW: attention step
            attended, _ = model.attend(
                output,
                encoder_outputs,
                encoder_embeddings,
                source_mask
            )

            logits = model.hidden_to_vocab(attended)

            logits = logits[0, -1, :]

            
            for token_id in set(generated_ids):
                if logits[token_id] > 0:
                    logits[token_id] = logits[token_id] / repetition_penalty
                else:
                    logits[token_id] = logits[token_id] * repetition_penalty

            scores = logits / temperature

            # جلوگیری از تولید توکن‌های ویژه
            scores[sos_id] = -float("inf")
            scores[unk_id] = -float("inf")
            scores[pad_id] = -float("inf")

            
            if generated_ids:
                scores[generated_ids[-1]] = -float("inf")

           
            if step < min_tokens:
                scores[eos_id] = -float("inf")

            k = min(top_k, len(vocab) - 3)

            values, indices = torch.topk(scores, k)

            probs = torch.softmax(values, dim=-1)

            choice = torch.multinomial(probs, 1)

            next_id = indices[choice].item()

            # پایان تولید
            if next_id == eos_id:
                break

            generated.append(vocab[next_id])
            generated_ids.append(next_id)

            current_token = torch.tensor(
                [[next_id]],
                dtype=torch.long,
                device=DEVICE
            )

        result = " ".join(generated)
        all_candidates.append(result)
        all_candidate_ids.append(generated_ids.copy())

    return all_candidates , all_candidate_ids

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
    # Convert words to IDs
    # -------------------------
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
    shuffle=True,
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

  
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

   
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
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
        "input_vector_attention_seq2seq_model.pt"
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

        scheduler.step(val_loss)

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

        candidates, candidate_ids = generation(
            model=model,
            prompt=prompt,
            word_to_id=word_to_id,
            vocab=vocab,
            sos_id=sos_id,
            eos_id=eos_id,
            new_tokens=35,
            temperature=GEN_TEMPERATURE,
            top_k=GEN_TOP_K,
            repetition_penalty=GEN_REPETITION_PENALTY,
            min_tokens=GEN_MIN_TOKENS
        )
        print(f"\n{'=' * 60}")
        print(f"Prompt {i}: {prompt}")
        print(f"\nGenerated Candidates:")

        for j, (candidate, ids) in enumerate(zip(candidates, candidate_ids), start=1):
            print(f"\nCandidate {j}: {candidate}")
            print(f"Token IDs: {ids}")


if __name__ == "__main__":
    main()
    
#!__________________________________ only LuongAttention 
#     Epoch 01 | Train loss 6.2857 | Val loss 5.3375 | Val PPL 207.99
# Best model saved!
# Epoch 02 | Train loss 5.8567 | Val loss 5.1404 | Val PPL 170.78
# Best model saved!
# Epoch 03 | Train loss 5.7044 | Val loss 5.0129 | Val PPL 150.35
# Best model saved!
# Epoch 04 | Train loss 5.5707 | Val loss 4.9799 | Val PPL 145.46
# Best model saved!
# Epoch 05 | Train loss 5.4324 | Val loss 4.9607 | Val PPL 142.70
# Best model saved!
# Epoch 06 | Train loss 5.2997 | Val loss 4.9085 | Val PPL 135.43
# Best model saved!
# Epoch 07 | Train loss 5.1689 | Val loss 4.9065 | Val PPL 135.16
# Best model saved!
# Epoch 08 | Train loss 5.0372 | Val loss 4.8911 | Val PPL 133.09
# Best model saved!
# Epoch 09 | Train loss 4.9094 | Val loss 4.8787 | Val PPL 131.46
# Best model saved!
# Epoch 10 | Train loss 4.7885 | Val loss 4.8820 | Val PPL 131.89
# Early stopping counter: 1/15
# Epoch 11 | Train loss 4.6723 | Val loss 4.8957 | Val PPL 133.71
# Early stopping counter: 2/15
# Epoch 12 | Train loss 4.5637 | Val loss 4.9197 | Val PPL 136.96
# Early stopping counter: 3/15
# Epoch 13 | Train loss 4.4531 | Val loss 4.9350 | Val PPL 139.07
# Early stopping counter: 4/15
# Epoch 14 | Train loss 4.2960 | Val loss 4.9517 | Val PPL 141.41
# Early stopping counter: 5/15
# Epoch 15 | Train loss 4.2329 | Val loss 4.9601 | Val PPL 142.61
# Early stopping counter: 6/15
# Epoch 16 | Train loss 4.1805 | Val loss 4.9718 | Val PPL 144.29
# Early stopping counter: 7/15
# Epoch 17 | Train loss 4.1263 | Val loss 4.9723 | Val PPL 144.35
# Early stopping counter: 8/15
# Epoch 18 | Train loss 4.0474 | Val loss 4.9845 | Val PPL 146.13
# Early stopping counter: 9/15
# Epoch 19 | Train loss 4.0162 | Val loss 5.0025 | Val PPL 148.79
# Early stopping counter: 10/15
# Epoch 20 | Train loss 3.9848 | Val loss 4.9907 | Val PPL 147.03
# Early stopping counter: 11/15
# Epoch 21 | Train loss 3.9656 | Val loss 5.0049 | Val PPL 149.14
# Early stopping counter: 12/15
# Epoch 22 | Train loss 3.9196 | Val loss 5.0177 | Val PPL 151.07
# Early stopping counter: 13/15
# Epoch 23 | Train loss 3.9035 | Val loss 5.0237 | Val PPL 151.97
# Early stopping counter: 14/15
# Epoch 24 | Train loss 3.8891 | Val loss 5.0204 | Val PPL 151.47
# Early stopping counter: 15/15
# Early stopping at epoch 24
# Best model loaded successfully!

# Prompt 1: بنی‌آدم اعضای یکدیگرند که در آفرینش ز یک گوهرند

# Generated Candidates:

# Candidate 1: که در این صورت که تو را چه سود و گفت ؟
# Token IDs: [8630, 3180, 736, 4899, 8630, 2199, 3650, 8321, 4444, 7815, 8843, 8]

# Candidate 2: تا به روی تو در او چه کنم که در جهان آید
# Token IDs: [1990, 1612, 3905, 2199, 3180, 679, 8321, 8613, 8630, 3180, 2418, 265]

# Candidate 3: از این چه حاجت که ز هیچ در روی تو داری
# Token IDs: [361, 736, 8321, 2480, 8630, 3951, 7806, 3180, 3905, 2199, 3117]

# Candidate 4: چون خود را به از همه عالم ، تا تو فرزند ما داری
# Token IDs: [8331, 2990, 3650, 1612, 361, 7746, 5072, 7, 1990, 2199, 5452, 5835, 3117]

# Candidate 5: تا به یک نظر در جهان در نمی‌گنجد
# Token IDs: [1990, 1612, 9042, 7186, 3180, 2418, 3180, 7328]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: که به از آن همه نظر بر سر جهان بودم
# Token IDs: [8630, 1612, 361, 187, 7746, 7186, 1117, 4255, 2418, 1654]

# Candidate 2: به خاک بر دل و من از تو در وی نیست
# Token IDs: [1612, 2712, 1117, 3379, 7815, 6360, 361, 2199, 3180, 7941, 7599]

# Candidate 3: که از او در همه نظر در وی به هر که تو داری
# Token IDs: [8630, 361, 679, 3180, 7746, 7186, 3180, 7941, 1612, 7672, 8630, 2199, 3117]

# Candidate 4: که به هر چه نباشد که با دوست بر سر اوست
# Token IDs: [8630, 1612, 7672, 8321, 6902, 8630, 752, 3524, 1117, 4255, 683]

# Candidate 5: که نه خود بود چه بر آن است و هم در سر اوست
# Token IDs: [8630, 7353, 2990, 1650, 8321, 1117, 187, 374, 7815, 7719, 3180, 4255, 683]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: که در همه عالم دگر روی تو باشم
# Token IDs: [8630, 3180, 7746, 5072, 3558, 3905, 2199, 837]

# Candidate 2: که به جان تو در همه عالم تو نباشد
# Token IDs: [8630, 1612, 2293, 2199, 3180, 7746, 5072, 2199, 6902]

# Candidate 3: که به شب در او به سر و خاک بر کنار
# Token IDs: [8630, 1612, 4563, 3180, 679, 1612, 4255, 7815, 2712, 1117, 8596]

# Candidate 4: که هر چه تو در سر آمد و هم بر آن آسوده‌ایم
# Token IDs: [8630, 7672, 8321, 2199, 3180, 4255, 165, 7815, 7719, 1117, 187, 122]

# Candidate 5: که هر که در بند تو به جان و کمان دارد
# Token IDs: [8630, 7672, 8630, 3180, 1549, 2199, 1612, 2293, 7815, 8575, 3109]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: یکی را به سر خود از دست او در ؟
# Token IDs: [9055, 3650, 1612, 4255, 2990, 361, 3314, 679, 3180, 8]

# Candidate 2: تو بر وی نیاید ز دست و رای
# Token IDs: [2199, 1117, 7941, 7587, 3951, 3314, 7815, 3678]

# Candidate 3: نه این دم که در آن چه سود ؟
# Token IDs: [7353, 736, 3442, 8630, 3180, 187, 8321, 4444, 8]

# Candidate 4: که از او بینی بر سر به خاک
# Token IDs: [8630, 361, 679, 1922, 1117, 4255, 1612, 2712]

# Candidate 5: چه سود آمد و از آن جای و بس
# Token IDs: [8321, 4444, 165, 7815, 361, 187, 2324, 7815, 1372]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: یا آن وقت که دل از او بر بوستان است
# Token IDs: [8978, 187, 7919, 8630, 3379, 361, 679, 1117, 1668, 374]

# Candidate 2: یا آن شب که بر این سر در زلف و گل و ریحان
# Token IDs: [8978, 187, 4563, 8630, 1117, 736, 4255, 3180, 4032, 7815, 8866, 7815, 3931]

# Candidate 3: که سرو به باغ خوش و لاله و گل برفت
# Token IDs: [8630, 4308, 1612, 846, 3021, 7815, 5752, 7815, 8866, 1234]

# Candidate 4: یا دل به لب شیرین در بوستان خوش است
# Token IDs: [8978, 3379, 1612, 5760, 4802, 3180, 1668, 3021, 374]

# Candidate 5: گر به قیامت می‌رود که با تو سرو نمی‌باشد
# Token IDs: [8725, 1612, 5720, 6651, 8630, 752, 2199, 4308, 7279]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: چو شب از این شب و یک که بر جهان در اوست
# Token IDs: [8327, 4563, 361, 736, 4563, 7815, 9042, 8630, 1117, 2418, 3180, 683]

# Candidate 2: که در چشم تو در سر و بر او بر وی شود
# Token IDs: [8630, 3180, 8270, 2199, 3180, 4255, 7815, 1117, 679, 1117, 7941, 4714]

# Candidate 3: به وقت یک جنس که چون تو در وی شود
# Token IDs: [1612, 7919, 9042, 2408, 8630, 8331, 2199, 3180, 7941, 4714]

# Candidate 4: ز چشم در او در سر آمد و به پایان
# Token IDs: [3951, 8270, 3180, 679, 3180, 4255, 165, 7815, 1612, 7984]

# Candidate 5: به یک دم که از دست در حسرت فتاد
# Token IDs: [1612, 9042, 3442, 8630, 361, 3314, 3180, 2556, 5391]

# ! LuongAttention + InputVectorAttention
# Epoch 01 | Train loss 6.2804 | Val loss 5.3227 | Val PPL 204.94
# Best model saved!
# Epoch 02 | Train loss 5.8509 | Val loss 5.1633 | Val PPL 174.74
# Best model saved!
# Epoch 03 | Train loss 5.6879 | Val loss 5.0438 | Val PPL 155.06
# Best model saved!
# Epoch 04 | Train loss 5.5359 | Val loss 4.9671 | Val PPL 143.62
# Best model saved!
# Epoch 05 | Train loss 5.3836 | Val loss 4.9447 | Val PPL 140.43
# Best model saved!
# Epoch 06 | Train loss 5.2363 | Val loss 4.8950 | Val PPL 133.63
# Best model saved!
# Epoch 07 | Train loss 5.0945 | Val loss 4.8764 | Val PPL 131.15
# Best model saved!
# Epoch 08 | Train loss 4.9551 | Val loss 4.8810 | Val PPL 131.76
# Early stopping counter: 1/15
#* Epoch 09 | Train loss 4.8214 | Val loss 4.8709 | Val PPL 130.44
# Best model saved!
# Epoch 10 | Train loss 4.6957 | Val loss 4.8881 | Val PPL 132.70
# Early stopping counter: 1/15
# Epoch 11 | Train loss 4.5715 | Val loss 4.8872 | Val PPL 132.58
# Early stopping counter: 2/15
# Epoch 12 | Train loss 4.4578 | Val loss 4.9239 | Val PPL 137.54
# Early stopping counter: 3/15
# Epoch 13 | Train loss 4.3474 | Val loss 4.9302 | Val PPL 138.41
# Early stopping counter: 4/15
# Epoch 14 | Train loss 4.1858 | Val loss 4.9223 | Val PPL 137.31
# Early stopping counter: 5/15
# Epoch 15 | Train loss 4.1176 | Val loss 4.9364 | Val PPL 139.27
# Early stopping counter: 6/15
# Epoch 16 | Train loss 4.0614 | Val loss 4.9406 | Val PPL 139.85
# Early stopping counter: 7/15
# Epoch 17 | Train loss 4.0059 | Val loss 4.9573 | Val PPL 142.21
# Early stopping counter: 8/15
# Epoch 18 | Train loss 3.9238 | Val loss 4.9767 | Val PPL 145.00
# Early stopping counter: 9/15
# Epoch 19 | Train loss 3.8965 | Val loss 4.9738 | Val PPL 144.57
# Early stopping counter: 10/15
# Epoch 20 | Train loss 3.8618 | Val loss 4.9816 | Val PPL 145.71
# Early stopping counter: 11/15
# Epoch 21 | Train loss 3.8345 | Val loss 5.0021 | Val PPL 148.72
# Early stopping counter: 12/15
# Epoch 22 | Train loss 3.7948 | Val loss 5.0013 | Val PPL 148.61
# Early stopping counter: 13/15
# Epoch 23 | Train loss 3.7794 | Val loss 5.0023 | Val PPL 148.76
# Early stopping counter: 14/15
# Epoch 24 | Train loss 3.7604 | Val loss 5.0054 | Val PPL 149.21
# Early stopping counter: 15/15
# Early stopping at epoch 24
# Best model loaded successfully!

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند که در آفرینش ز یک گوهرند

# Generated Candidates:

# Candidate 1: گر چه کند ز آن صورت که بر تو می‌گذرد
# Token IDs: [8725, 8321, 8606, 3951, 187, 4899, 8630, 1117, 2199, 6761]

# Candidate 2: که تو را به چشم از او در میان و تو باشد
# Token IDs: [8630, 2199, 3650, 1612, 8270, 361, 679, 3180, 6535, 7815, 2199, 834]

# Candidate 3: مگر این دو که در جهان نظر می‌کند
# Token IDs: [6520, 736, 3490, 8630, 3180, 2418, 7186, 6748]

# Candidate 4: که با تو نباشد نظر در او در روی دوست
# Token IDs: [8630, 752, 2199, 6902, 7186, 3180, 679, 3180, 3905, 3524]

# Candidate 5: که در او این صورت و همه ما که بی تو می‌گذرد
# Token IDs: [8630, 3180, 679, 736, 4899, 7815, 7746, 5835, 8630, 1816, 2199, 6761]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

#* Candidate 1: که به هر دو عالم ندارد بی دوست
# Token IDs: [8630, 1612, 7672, 3490, 5072, 7019, 1816, 3524]

#* Candidate 2: که در روی او در عالم در جهان نیست
# Token IDs: [8630, 3180, 3905, 679, 3180, 5072, 3180, 2418, 7599]

# Candidate 3: نه تو که بر من جهان از همه دوست رود
# Token IDs: [7353, 2199, 8630, 1117, 6360, 2418, 361, 7746, 3524, 3864]

# Candidate 4: که در همه جهان در عالم نباشد
# Token IDs: [8630, 3180, 7746, 2418, 3180, 5072, 6902]

# Candidate 5: که با آن عالم دگر بر جهان نباشد
# Token IDs: [8630, 752, 187, 5072, 3558, 1117, 2418, 6902]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

#* Candidate 1: که به خون جان در دل و سر آید از دل من
# Token IDs: [8630, 1612, 3042, 2293, 3180, 3379, 7815, 4255, 265, 361, 3379, 6360]

# Candidate 2: که در او روی تو به خواب دارم
# Token IDs: [8630, 3180, 679, 3905, 2199, 1612, 2916, 3112]

# Candidate 3: که به خون عشق و در میان من آید
# Token IDs: [8630, 1612, 3042, 5155, 7815, 3180, 6535, 6360, 265]

# Candidate 4: که در دل به سر و سر و بر تو نرود
# Token IDs: [8630, 3180, 3379, 1612, 4255, 7815, 4255, 7815, 1117, 2199, 7077]

# Candidate 5: که در دل وصل تو شب است و روز بر تو
# Token IDs: [8630, 3180, 3379, 7901, 2199, 4563, 374, 7815, 3867, 1117, 2199]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: که‌گر مردی به دشمن از حق نباشد
# Token IDs: [8640, 6075, 1612, 3342, 361, 2582, 6902]

# Candidate 2: که تو در او با تو نیاید به گوش
# Token IDs: [8630, 2199, 3180, 679, 752, 2199, 7587, 1612, 8934]

# Candidate 3: ولیکن در پای در میان بند
# Token IDs: [7934, 3180, 7981, 3180, 6535, 1549]

# Candidate 4: چو تو را در این کار ، نه به یک جای
# Token IDs: [8327, 2199, 3650, 3180, 736, 8374, 7, 7353, 1612, 9042, 2324]

# Candidate 5: به این سایه در او کرم کن و بس
# Token IDs: [1612, 736, 4184, 3180, 679, 8491, 8595, 7815, 1372]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: از او چو گل خوش به چمن بود در بدنی
# Token IDs: [361, 679, 8327, 8866, 3021, 1612, 8289, 1650, 3180, 1087]

#* Candidate 2: که به زیر سرو گل بر بوستان است
# Token IDs: [8630, 1612, 4115, 4308, 8866, 1117, 1668, 374]

# Candidate 3: یا آن باغ که تو را چون تو می‌رود نیافته
# Token IDs: [8978, 187, 846, 8630, 2199, 3650, 8331, 2199, 6651, 7574]

# Candidate 4: که با گل و باغ به بوستان برفت ست
# Token IDs: [8630, 752, 8866, 7815, 846, 1612, 1668, 1234, 4203]

# Candidate 5: یا از باغ به تو در سر لاله آمد
# Token IDs: [8978, 361, 846, 1612, 2199, 3180, 4255, 5752, 165]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: که در روی تو بر سر آمد و چه شب است
# Token IDs: [8630, 3180, 3905, 2199, 1117, 4255, 165, 7815, 8321, 4563, 374]

# Candidate 2: چو شب آمد در روز و شب و چه جای تو باشم
# Token IDs: [8327, 4563, 165, 3180, 3867, 7815, 4563, 7815, 8321, 2324, 2199, 837]

# Candidate 3: شب به چه از تو در این روز که در آغوش
# Token IDs: [4563, 1612, 8321, 361, 2199, 3180, 736, 3867, 8630, 3180, 145]

#* Candidate 4: گر این روز به شب از روی تو باز نباشد
# Token IDs: [8725, 736, 3867, 1612, 4563, 361, 3905, 2199, 790, 6902]

# Candidate 5: تا به سر چشم و به دست از روی او
# Token IDs: [1990, 1612, 4255, 8270, 7815, 1612, 3314, 361, 3905, 679]