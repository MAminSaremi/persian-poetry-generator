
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

DATA_PATH = Path(__file__).with_name("saadi_clean.txt")

WORD2VEC_PATH = Path(__file__).with_name("word2vec_checkpoint_cross_cluster.pt")
EMBEDDING_PATH = Path(__file__).with_name("saadi_embeddings_cross_cluster.pt")
EXTRA_DATA = Path(__file__).with_name('synthetic_free.txt')
SEQ_LEN = 25
BATCH_SIZE = 32
EMBED_DIM = 100
HIDDEN_DIM = 512

EPOCHS = 100

LEARNING_RATE = 0.0005
PATIENCE = 5

MIN_FREQ = 2


DROPOUT = 0.1
WEIGHT_DECAY = 0.01


GEN_TEMPERATURE = 0.8
GEN_TOP_K = 15
GEN_REPETITION_PENALTY = 2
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



base_word_to_id = word2vec_checkpoint["word_to_id"]
base_vocab = [w for w, _ in sorted(base_word_to_id.items(), key=lambda x: x[1])]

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



        keys = self.attn_proj(encoder_outputs)

        
        scores = torch.bmm(
            decoder_output,
            keys.transpose(1, 2)
        )

    
        scores = scores.masked_fill(
            ~source_mask.unsqueeze(1),
            -1e9
        )

        weights = torch.softmax(scores, dim=-1)

        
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

        
        self.embed_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

        self.encoder = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim//2,
            batch_first=True,
            bidirectional=True
        )

        self.decoder = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        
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

        packed_outputs, (h_n, c_n) = self.encoder(packed_source)

       
        h_n = torch.cat([h_n[-2], h_n[-1]], dim=-1).unsqueeze(0)
        c_n = torch.cat([c_n[-2], c_n[-1]], dim=-1).unsqueeze(0)
        encoder_state = (h_n, c_n)

        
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
"بنی‌آدم اعضای یکدیگرند",
"به جهان خرم از آنم که جهان خرم از اوست",
"دلم به یاد تو هر شب بهانه می‌گیرد",
"اگر خردمند باشی و نیک اندیشی",
"بهار آمد و گل در چمن شکوفا شد",
"در این شب تاریک به دنبال روشنایی می‌گشتم",
"اکبر و اعظم خدای عالم و آدم",
"نگفتمت که به یغما رود دلت سعدی"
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

    # for i in range(5):
    #     print("Source:", beyts[i][0])
    #     print("Target:", beyts[i][1])
    #     print()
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

    extra_encoded =[]
    if EXTRA_DATA.exists():
        with EXTRA_DATA.open('r' , encoding='utf-8') as f:
            extra_data = [
                line.strip()
                for line in f]
        for i in range(0 , len(extra_data)-1 ,2 ):
            source = normalizer.normalize(extra_data[i])
            target = normalizer.normalize(extra_data[i+1])
            source_id = encode_sentense(source,word_to_id)
            target_id = encode_sentense(target,word_to_id)
            extra_encoded.append((source_id , target_id))
            print("Hafez beyts read:", len(extra_data) // 2)
            print("Hafez beyts kept:", len(extra_encoded))
    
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
        "BIDIRECTION_input&luong_attention_seq2seqCROSS_model.pt"
    )

    def train_phase(phase_name, loader, learning_rate, max_epochs, patience):
    
            nonlocal best_val
            best_val = float("inf")
    
            
            optimizer = optim.AdamW(
                model.parameters(),
                lr=learning_rate,
                weight_decay=WEIGHT_DECAY
            )
    
            
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=3
            )
    
            patience_counter = 0
    
            for epoch in range(1, max_epochs + 1):
    
                train_loss = run_epoch(
                    model,
                    loader,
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
                    f"[{phase_name}] Epoch {epoch:02d} "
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
                            "embedding_dim": EMBED_DIM,
                            "best_val_loss": best_val,
                            "phase": phase_name,
                            "epoch": epoch
                        },
                        checkpoint_path
                    )
    
                    print("Best model saved!")
    
                else:
    
                    patience_counter += 1
    
                    print(
                        f"Early stopping counter: "
                        f"{patience_counter}/{patience}"
                    )
    
                if patience_counter >= patience:
    
                    print(
                        f"Early stopping at epoch {epoch}"
                    )
    
                    break
    if extra_encoded:
        mixed_dataset = Seq2SeqDataset(
            encoded_beyts+extra_encoded,
            sos_id,
            eos_id
        )
        mixed_loader = DataLoader(
            mixed_dataset,
            batch_size=BATCH_SIZE,
            collate_fn=collate_fn
            )
        
        train_phase("phase 1: extra + Saadi" , mixed_loader , LEARNING_RATE , EPOCHS , PATIENCE)
        model.load_state_dict(
            torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=True
            )["state_dict"]
             )
        train_phase("phase 2: Saadi only" , train_loader, LEARNING_RATE, EPOCHS, PATIENCE)
        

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
    print("Best model loaded successfully!")
    print("Phase:", checkpoint["phase"])
    print("Best Epoch:", checkpoint["epoch"])
    print("Best Val Loss:", checkpoint["best_val_loss"])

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
# !_________________________with cross pairs_________________________________
# Epoch 01 | Train loss 6.2990 | Val loss 5.3425 | Val PPL 209.04
# Best model saved!
# Epoch 02 | Train loss 5.8599 | Val loss 5.1258 | Val PPL 168.31
# Best model saved!
# Epoch 03 | Train loss 5.6906 | Val loss 5.0038 | Val PPL 148.97
# Best model saved!
# Epoch 04 | Train loss 5.5479 | Val loss 4.9943 | Val PPL 147.57
# Best model saved!
# Epoch 05 | Train loss 5.4060 | Val loss 4.9740 | Val PPL 144.60
# Best model saved!
# Epoch 06 | Train loss 5.2701 | Val loss 4.9134 | Val PPL 136.10
# Best model saved!
# Epoch 07 | Train loss 5.1415 | Val loss 4.9123 | Val PPL 135.95
# Best model saved!
# Epoch 08 | Train loss 5.0124 | Val loss 4.9102 | Val PPL 135.66
# Best model saved!
# Epoch 09 | Train loss 4.8926 | Val loss 4.9163 | Val PPL 136.50
# Early stopping counter: 1/15
# Epoch 10 | Train loss 4.7714 | Val loss 4.9849 | Val PPL 146.19
# Early stopping counter: 2/15
# Epoch 11 | Train loss 4.6508 | Val loss 4.9991 | Val PPL 148.28
# Early stopping counter: 3/15
# Epoch 12 | Train loss 4.5394 | Val loss 4.9527 | Val PPL 141.56
# Early stopping counter: 4/15
# Epoch 13 | Train loss 4.3788 | Val loss 4.9684 | Val PPL 143.79
# Early stopping counter: 5/15
# Epoch 14 | Train loss 4.3174 | Val loss 4.9836 | Val PPL 146.00
# Early stopping counter: 6/15
# Epoch 15 | Train loss 4.2565 | Val loss 5.0158 | Val PPL 150.78
# Early stopping counter: 7/15
# Epoch 16 | Train loss 4.2030 | Val loss 5.0228 | Val PPL 151.83
# Early stopping counter: 8/15
# Epoch 17 | Train loss 4.1176 | Val loss 5.0054 | Val PPL 149.22
# Early stopping counter: 9/15
# Epoch 18 | Train loss 4.0867 | Val loss 5.0164 | Val PPL 150.87
# Early stopping counter: 10/15
# Epoch 19 | Train loss 4.0613 | Val loss 5.0275 | Val PPL 152.56
# Early stopping counter: 11/15
# Epoch 20 | Train loss 4.0319 | Val loss 5.0368 | Val PPL 153.98
# Early stopping counter: 12/15
# Epoch 21 | Train loss 3.9886 | Val loss 5.0517 | Val PPL 156.29
# Early stopping counter: 13/15
# Epoch 22 | Train loss 3.9757 | Val loss 5.0607 | Val PPL 157.70
# Early stopping counter: 14/15
# Epoch 23 | Train loss 3.9580 | Val loss 5.0674 | Val PPL 158.76
# Early stopping counter: 15/15
# Early stopping at epoch 23
# Best model loaded successfully!

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند که در آفرینش ز یک گوهرند

# Generated Candidates:

# Candidate 1: ما از سر و زلف تو در دل و هر چه نباشد
# Token IDs: [5833, 361, 4254, 7814, 4031, 2198, 3179, 3378, 7814, 7671, 8320, 6901]

# Candidate 2: تو را که در میان ما نباشد که بر روی او
# Token IDs: [2198, 3649, 8629, 3179, 6533, 5833, 6901, 8629, 1116, 3904, 679]

# Candidate 3: بر آن دو کس که در سر بر دل به دست از من
# Token IDs: [1116, 187, 3489, 8509, 8629, 3179, 4254, 1116, 3378, 1611, 3313, 361, 6358]

# Candidate 4: که در میان من به روی تو باشد به یک هیچ
# Token IDs: [8629, 3179, 6533, 6358, 1611, 3904, 2198, 833, 1611, 9041, 7805]

# Candidate 5: بر وی دل که به هر چه باشد ز آن دم ؟
# Token IDs: [1116, 7940, 3378, 8629, 1611, 7671, 8320, 833, 3950, 187, 3441, 8]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: در دوست که بر همه عالم اوست
# Token IDs: [3179, 3523, 8629, 1116, 7745, 5071, 683]

#* Candidate 2: که در جهان بود به چشم و دوست اوست
# Token IDs: [8629, 3179, 2417, 1649, 1611, 8269, 7814, 3523, 683]

# Candidate 3: گر دوست است از این روی تو به دم اوست
# Token IDs: [8724, 3523, 374, 361, 736, 3904, 2198, 1611, 3441, 683]

# Candidate 4: یا میان و هر که بر وی دشمن اوست
# Token IDs: [8977, 6533, 7814, 7671, 8629, 1116, 7940, 3341, 683]

# Candidate 5: که در پای این است و هر دو جان او دوست
# Token IDs: [8629, 3179, 7980, 736, 374, 7814, 7671, 3489, 2292, 679, 3523]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: چون همه چشم تو در شهر او نباشد
# Token IDs: [8330, 7745, 8269, 2198, 3179, 4694, 679, 6901]

# Candidate 2: که از وی همه صورت به روی تو باشد
# Token IDs: [8629, 361, 7940, 7745, 4898, 1611, 3904, 2198, 833]

#* Candidate 3: چو من از دست تو دل در آن جا نیست
# Token IDs: [8326, 6358, 361, 3313, 2198, 3378, 3179, 187, 2281, 7598]

# Candidate 4: که در عالم توان است از او چه گفت
# Token IDs: [8629, 3179, 5071, 2204, 374, 361, 679, 8320, 8842]

# Candidate 5: به از آن روز که چه کنم من در دوست
# Token IDs: [1611, 361, 187, 3866, 8629, 8320, 8612, 6358, 3179, 3523]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: چه دانی که از تو به کس ماند و
# Token IDs: [8320, 3161, 8629, 361, 2198, 1611, 8509, 5860, 7814]

# Candidate 2: چو خود کند بر این عالم به هیچ
# Token IDs: [8326, 2989, 8605, 1116, 736, 5071, 1611, 7805]

#* Candidate 3: ور چه باشد به نیکی ، نه سخن مکن
# Token IDs: [7862, 8320, 833, 1611, 7645, 7, 7352, 4240, 6510]

# Candidate 4: به دست و دنیا و ما را به هم خویش
# Token IDs: [1611, 3313, 7814, 3459, 7814, 5833, 3649, 1611, 7718, 3053]

# Candidate 5: به دست از تو در بند و روی تو را
# Token IDs: [1611, 3313, 361, 2198, 3179, 1548, 7814, 3904, 2198, 3649]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: یا همه چشم من از روی تو به خواب می‌گشت
# Token IDs: [8977, 7745, 8269, 6358, 361, 3904, 2198, 1611, 2915, 6767]

# Candidate 2: که ماه بر دل گل و بوی و نسرین
# Token IDs: [8629, 5873, 1116, 3378, 8865, 7814, 1677, 7814, 7105]

#* Candidate 3: که بلبل سحر آب حیوان در خواب می‌گشت
# Token IDs: [8629, 1495, 4228, 10, 2660, 3179, 2915, 6767]

# Candidate 4: چون باد به چشم و لاله و لاله در ایوان
# Token IDs: [8330, 758, 1611, 8269, 7814, 5750, 7814, 5750, 3179, 751]

# Candidate 5: ز گل چو بلبل سحر روز سرو خوش را
# Token IDs: [3950, 8865, 8326, 1495, 4228, 3866, 4307, 3020, 3649]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: چون به یک چه رسد در جهان بر او بازآمد
# Token IDs: [8330, 1611, 9041, 8320, 3741, 3179, 2417, 1116, 679, 793]

# Candidate 2: چه تفاوت به شب در روی تو گویی که من
# Token IDs: [8320, 2123, 1611, 4562, 3179, 3904, 2198, 8960, 8629, 6358]

# Candidate 3: وز من به دم که در آن عالم نباشد
# Token IDs: [7880, 6358, 1611, 3441, 8629, 3179, 187, 5071, 6901]

# Candidate 4: که در جهان کند این جا دگر بود
# Token IDs: [8629, 3179, 2417, 8605, 736, 2281, 3557, 1649]

# Candidate 5: به وقت که در آغوش او بود یا شب ماند
# Token IDs: [1611, 7918, 8629, 3179, 145, 679, 1649, 8977, 4562, 5860]

# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: و بر آن زمان نباشد که از هر کس نیست
# Token IDs: [7814, 1116, 187, 4038, 6901, 8629, 361, 7671, 8509, 7598]

# Candidate 2: به یک سایه در آن بر خلق و ملک و راست
# Token IDs: [1611, 9041, 4183, 3179, 187, 1116, 2888, 7814, 6339, 7814, 3655]

# Candidate 3: بر ما ، به هر دو چشم تو داری و ملک را
# Token IDs: [1116, 5833, 7, 1611, 7671, 3489, 8269, 2198, 3116, 7814, 6339, 3649]

# Candidate 4: که در این شهر و به هیچ تو از او باز
# Token IDs: [8629, 3179, 736, 4694, 7814, 1611, 7805, 2198, 361, 679, 790]

# Candidate 5: در این صورت و همه عمر به هر دم
# Token IDs: [3179, 736, 4898, 7814, 7745, 5222, 1611, 7671, 3441]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: که بر سر پای تو از آن در جهان
# Token IDs: [8629, 1116, 4254, 7980, 2198, 361, 187, 3179, 2417]

# Candidate 2: گر چه کنم که دل بر من آید به دم
# Token IDs: [8724, 8320, 8612, 8629, 3378, 1116, 6358, 265, 1611, 3441]

# Candidate 3: اگر دوست کند دست بر دل و کمان
# Token IDs: [710, 3523, 8605, 3313, 1116, 3378, 7814, 8574]

# Candidate 4: به جان که بر سر آتش از آن کس نباشد
# Token IDs: [1611, 2292, 8629, 1116, 4254, 26, 361, 187, 8509, 6901]

# Candidate 5: که من از دست و سر بر من می‌رود
# Token IDs: [8629, 6358, 361, 3313, 7814, 4254, 1116, 6358, 6649]
# !_____________________________bidirectional ENCODER__________________________
# Epoch 01 | Train loss 6.2973 | Val loss 5.3323 | Val PPL 206.92
# Best model saved!
# Epoch 02 | Train loss 5.8557 | Val loss 5.1879 | Val PPL 179.09
# Best model saved!
# Epoch 03 | Train loss 5.6860 | Val loss 5.0230 | Val PPL 151.86
# Best model saved!
# Epoch 04 | Train loss 5.5428 | Val loss 4.9710 | Val PPL 144.17
# Best model saved!
# Epoch 05 | Train loss 5.3948 | Val loss 4.9336 | Val PPL 138.88
# Best model saved!
# Epoch 06 | Train loss 5.2517 | Val loss 4.9113 | Val PPL 135.82
# Best model saved!
# Epoch 07 | Train loss 5.1122 | Val loss 4.8901 | Val PPL 132.97
# Best model saved!
# Epoch 08 | Train loss 4.9797 | Val loss 4.8710 | Val PPL 130.45
# Best model saved!
# Epoch 09 | Train loss 4.8527 | Val loss 4.9108 | Val PPL 135.75
# Early stopping counter: 1/7
# Epoch 10 | Train loss 4.7310 | Val loss 4.9181 | Val PPL 136.75
# Early stopping counter: 2/7
# Epoch 11 | Train loss 4.6059 | Val loss 4.9461 | Val PPL 140.63
# Early stopping counter: 3/7
# Epoch 12 | Train loss 4.4908 | Val loss 4.9688 | Val PPL 143.86
# Early stopping counter: 4/7
# Epoch 13 | Train loss 4.3287 | Val loss 4.9738 | Val PPL 144.57
# Early stopping counter: 5/7
# Epoch 14 | Train loss 4.2644 | Val loss 4.9884 | Val PPL 146.71
# Early stopping counter: 6/7
# Epoch 15 | Train loss 4.2052 | Val loss 5.0069 | Val PPL 149.44
# Early stopping counter: 7/7
# Early stopping at epoch 15
# Best model loaded successfully!

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: که با آن ره چو در این چه دانی ؟
# Token IDs: [8629, 752, 187, 3832, 8326, 3179, 736, 8320, 3161, 8]

# Candidate 2: که با تو در دل به خود بازآمد
# Token IDs: [8629, 752, 2198, 3179, 3378, 1611, 2989, 793]

# Candidate 3: که در سر دل ز دست یار
# Token IDs: [8629, 3179, 4254, 3378, 3950, 3313, 8986]

# Candidate 4: که در خانه تو بر سر و سر آید
# Token IDs: [8629, 3179, 2707, 2198, 1116, 4254, 7814, 4254, 265]

# Candidate 5: چو از وی بر هم نیاید به تیر
# Token IDs: [8326, 361, 7940, 1116, 7718, 7586, 1611, 2247]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: چو من از دل که هست به جان اوست
# Token IDs: [8326, 6358, 361, 3378, 8629, 7696, 1611, 2292, 683]

# Candidate 2: که در آن کس بود از من که تو دارد
# Token IDs: [8629, 3179, 187, 8509, 1649, 361, 6358, 8629, 2198, 3108]

# Candidate 3: که به دست از تو در سر و عالم اوست
# Token IDs: [8629, 1611, 3313, 361, 2198, 3179, 4254, 7814, 5071, 683]

# Candidate 4: به هر که چه کند که با دوست هست
# Token IDs: [1611, 7671, 8629, 8320, 8605, 8629, 752, 3523, 7696]

# Candidate 5: که بر او هر جا کند کسی که او اوست
# Token IDs: [8629, 1116, 679, 7671, 2281, 8605, 8520, 8629, 679, 683]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: به امید تو به دست آمد به خواب ماند
# Token IDs: [1611, 577, 2198, 1611, 3313, 165, 1611, 2915, 5860]

# Candidate 2: که در روی تو می‌رود بر جهان
# Token IDs: [8629, 3179, 3904, 2198, 6649, 1116, 2417]

# Candidate 3: که به جان آید تا سر در جهان ماند
# Token IDs: [8629, 1611, 2292, 265, 1989, 4254, 3179, 2417, 5860]

# Candidate 4: وز آن همه روز به در تو بازآمد
# Token IDs: [7880, 187, 7745, 3866, 1611, 3179, 2198, 793]

# Candidate 5: که به تو در سر من آن دل که مرا شدم
# Token IDs: [8629, 1611, 2198, 3179, 4254, 6358, 187, 3378, 8629, 6031, 4591]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: مرا خود به کار از او سر به دندان و رای
# Token IDs: [6031, 2989, 1611, 8373, 361, 679, 4254, 1611, 3457, 7814, 3677]

# Candidate 2: که در میان تو بود هر چه غم باشد
# Token IDs: [8629, 3179, 6533, 2198, 1649, 7671, 8320, 5339, 833]

# Candidate 3: به در عمر تو در وی چه سود ؟
# Token IDs: [1611, 3179, 5222, 2198, 3179, 7940, 8320, 4443, 8]

# Candidate 4: به یک سایه خود باشد که من در وی کنی
# Token IDs: [1611, 9041, 4183, 2989, 833, 8629, 6358, 3179, 7940, 8623]

# Candidate 5: نه بر آن که تو در این شهر در آید
# Token IDs: [7352, 1116, 187, 8629, 2198, 3179, 736, 4694, 3179, 265]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: یا بوی گل و چمن حیوان در دهان
# Token IDs: [8977, 1677, 8865, 7814, 8288, 2660, 3179, 3463]

# Candidate 2: یا سرو ماه به مشک و سرو بهار
# Token IDs: [8977, 4307, 5873, 1611, 6182, 7814, 4307, 1613]

# Candidate 3: که بوی و چشمه گل در کنار و خاک
# Token IDs: [8629, 1677, 7814, 8278, 8865, 3179, 8595, 7814, 2711]

# Candidate 4: که بر چمن گل و بوی خوش آید و ماه ست
# Token IDs: [8629, 1116, 8288, 8865, 7814, 1677, 3020, 265, 7814, 5873, 4202]

# Candidate 5: یا گل بر چمن بلبل گل بر بوی آید
# Token IDs: [8977, 8865, 1116, 8288, 1495, 8865, 1116, 1677, 265]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: گر چون تو در پای چشم او برد چو باد
# Token IDs: [8724, 8330, 2198, 3179, 7980, 8269, 679, 1192, 8326, 758]

# Candidate 2: به روز از روی تو بر من و من برخاست
# Token IDs: [1611, 3866, 361, 3904, 2198, 1116, 6358, 7814, 6358, 1175]

# Candidate 3: به هر چه روز کز آن عالم روان شد
# Token IDs: [1611, 7671, 8320, 3866, 8505, 187, 5071, 3849, 4588]

# Candidate 4: به گوش من که دل از تو در کنار
# Token IDs: [1611, 8933, 6358, 8629, 3378, 361, 2198, 3179, 8595]

# Candidate 5: که تو را شب در جهان و هر دو جهان شود
# Token IDs: [8629, 2198, 3649, 4562, 3179, 2417, 7814, 7671, 3489, 2417, 4713]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: و روی همه بر آن در ایوان سعد
# Token IDs: [7814, 3904, 7745, 1116, 187, 3179, 751, 4350]

# Candidate 2: به روی تو ، چه غم خود ما باشد
# Token IDs: [1611, 3904, 2198, 7, 8320, 5339, 2989, 5833, 833]

# Candidate 3: هر که به دست تو در عالم و خلق بر زمین
# Token IDs: [7671, 8629, 1611, 3313, 2198, 3179, 5071, 7814, 2888, 1116, 4050]

# Candidate 4: تا همه عالم در جهان بماند
# Token IDs: [1989, 7745, 5071, 3179, 2417, 1520]

# Candidate 5: به هیچ که در همه صورت این معنی ست
# Token IDs: [1611, 7805, 8629, 3179, 7745, 4898, 736, 6263, 4202]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: در میان تو در کوی تو در کنار
# Token IDs: [3179, 6533, 2198, 3179, 8667, 2198, 3179, 8595]

# Candidate 2: تا به قیامت که من در میان تو
# Token IDs: [1989, 1611, 5718, 8629, 6358, 3179, 6533, 2198]

# Candidate 3: که با او در شهر عشق یار نیست
# Token IDs: [8629, 752, 679, 3179, 4694, 5154, 8986, 7598]

# Candidate 4: در آن سخن که سعدی به جان بازآمد
# Token IDs: [3179, 187, 4240, 8629, 4352, 1611, 2292, 793]

# Candidate 5: که به هیچ آید ز سر بر من آید
# Token IDs: [8629, 1611, 7805, 265, 3950, 4254, 1116, 6358, 265]
# !________________________+cluster pairs_____________________
# Epoch 01 | Train loss 6.2978 | Val loss 5.3061 | Val PPL 201.57
# Best model saved!
# Epoch 02 | Train loss 5.8477 | Val loss 5.1725 | Val PPL 176.35
# Best model saved!
# Epoch 03 | Train loss 5.6824 | Val loss 5.0225 | Val PPL 151.79
# Best model saved!
# Epoch 04 | Train loss 5.5360 | Val loss 4.9810 | Val PPL 145.63
# Best model saved!
# Epoch 05 | Train loss 5.3887 | Val loss 4.9127 | Val PPL 136.01
# Best model saved!
# Epoch 06 | Train loss 5.2467 | Val loss 4.8940 | Val PPL 133.49
# Best model saved!
# Epoch 07 | Train loss 5.1145 | Val loss 4.8748 | Val PPL 130.94
# Best model saved!
# Epoch 08 | Train loss 4.9868 | Val loss 4.8861 | Val PPL 132.44
# Early stopping counter: 1/7
# Epoch 09 | Train loss 4.8606 | Val loss 4.8931 | Val PPL 133.37
# Early stopping counter: 2/7
# Epoch 10 | Train loss 4.7372 | Val loss 4.9001 | Val PPL 134.30
# Early stopping counter: 3/7
# Epoch 11 | Train loss 4.6170 | Val loss 4.9407 | Val PPL 139.86
# Early stopping counter: 4/7
# Epoch 12 | Train loss 4.4547 | Val loss 4.9454 | Val PPL 140.52
# Early stopping counter: 5/7
# Epoch 13 | Train loss 4.3863 | Val loss 4.9735 | Val PPL 144.53
# Early stopping counter: 6/7
# Epoch 14 | Train loss 4.3311 | Val loss 4.9863 | Val PPL 146.40
# Early stopping counter: 7/7
# Early stopping at epoch 14
# Best model loaded successfully!

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: بر سر و هر چه باشد که در این میان
# Token IDs: [1116, 4254, 7814, 7671, 8320, 833, 8629, 3179, 736, 6533]

# Candidate 2: که از سر تو در آن عالم
# Token IDs: [8629, 361, 4254, 2198, 3179, 187, 5071]

# Candidate 3: از ما در میان و ملک به گوش
# Token IDs: [361, 5833, 3179, 6533, 7814, 6339, 1611, 8933]

# Candidate 4: ز تو که در دل به جای ما از سر تو
# Token IDs: [3950, 2198, 8629, 3179, 3378, 1611, 2323, 5833, 361, 4254, 2198]

# Candidate 5: که در بند و خلق بر سر ماند
# Token IDs: [8629, 3179, 1548, 7814, 2888, 1116, 4254, 5860]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: که هر چه باشد که سعدی از آن عالم
# Token IDs: [8629, 7671, 8320, 833, 8629, 4352, 361, 187, 5071]

# Candidate 2: وز دوست که بر دل دشمن دوست اوست
# Token IDs: [7880, 3523, 8629, 1116, 3378, 3341, 3523, 683]

# Candidate 3: به پای تو از آن که تو بود این قدر دوست
# Token IDs: [1611, 7980, 2198, 361, 187, 8629, 2198, 1649, 736, 5631, 3523]

# Candidate 4: که بر وی تو در کنار او بر سر دوست
# Token IDs: [8629, 1116, 7940, 2198, 3179, 8595, 679, 1116, 4254, 3523]

# Candidate 5: که در همه شهر تو چون روی دوست
# Token IDs: [8629, 3179, 7745, 4694, 2198, 8330, 3904, 3523]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: که در پای تو بر سر و چشم من شدم
# Token IDs: [8629, 3179, 7980, 2198, 1116, 4254, 7814, 8269, 6358, 4591]

# Candidate 2: که از هر چه غم من به سر تو بر سر است
# Token IDs: [8629, 361, 7671, 8320, 5339, 6358, 1611, 4254, 2198, 1116, 4254, 374]

# Candidate 3: که با این نظر تو به یک که به گفتار
# Token IDs: [8629, 752, 736, 7185, 2198, 1611, 9041, 8629, 1611, 8844]

# Candidate 4: تا کی به هر که تو از نظر به سر می‌نرود
# Token IDs: [1989, 8673, 1611, 7671, 8629, 2198, 361, 7185, 1611, 4254, 6698]

# Candidate 5: که در این روی تو به چشم و عالم
# Token IDs: [8629, 3179, 736, 3904, 2198, 1611, 8269, 7814, 5071]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: نه از این هر که در جهان کند چه سود ؟
# Token IDs: [7352, 361, 736, 7671, 8629, 3179, 2417, 8605, 8320, 4443, 8]

# Candidate 2: به هر جز دو در کمند دوست بود
# Token IDs: [1611, 7671, 2348, 3489, 3179, 8586, 3523, 1649]

# Candidate 3: نه تا چه ندارد چه کار از غم تو را
# Token IDs: [7352, 1989, 8320, 7018, 8320, 8373, 361, 5339, 2198, 3649]

# Candidate 4: چو خود را به چشم تو باشد که بر ما
# Token IDs: [8326, 2989, 3649, 1611, 8269, 2198, 833, 8629, 1116, 5833]

# Candidate 5: چو از بهر تو رسد به تیغ کنی
# Token IDs: [8326, 361, 1625, 2198, 3741, 1611, 2260, 8623]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: نه در چشم تو سرو بود بالای سرو برخاست
# Token IDs: [7352, 3179, 8269, 2198, 4307, 1649, 859, 4307, 1175]

# Candidate 2: یا سرو که گل ست و بوی گل می‌رود
# Token IDs: [8977, 4307, 8629, 8865, 4202, 7814, 1677, 8865, 6649]

# Candidate 3: به بوی باغ گل و لاله و بادام و باد
# Token IDs: [1611, 1677, 845, 8865, 7814, 5750, 7814, 760, 7814, 758]

# Candidate 4: تو را که به دست از او چون چو برخاست ؟
# Token IDs: [2198, 3649, 8629, 1611, 3313, 361, 679, 8330, 8326, 1175, 8]

# Candidate 5: یا رب سرو است که در آب می‌رود
# Token IDs: [8977, 3685, 4307, 374, 8629, 3179, 10, 6649]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: تا به قیامت چه کند که در میان و ماند
# Token IDs: [1989, 1611, 5718, 8320, 8605, 8629, 3179, 6533, 7814, 5860]

# Candidate 2: تا چه کند به دست تو در جهان نباشد
# Token IDs: [1989, 8320, 8605, 1611, 3313, 2198, 3179, 2417, 6901]

# Candidate 3: گر به عمر تو را که در آغوش می‌گذرد
# Token IDs: [8724, 1611, 5222, 2198, 3649, 8629, 3179, 145, 6759]

# Candidate 4: که در پای تو از دل چو به چشم آمد
# Token IDs: [8629, 3179, 7980, 2198, 361, 3378, 8326, 1611, 8269, 165]

# Candidate 5: یا همه عالم به در جهان در میان
# Token IDs: [8977, 7745, 5071, 1611, 3179, 2417, 3179, 6533]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: وز در میان و ما به چشم و پادشاه
# Token IDs: [7880, 3179, 6533, 7814, 5833, 1611, 8269, 7814, 7955]

# Candidate 2: ما را به روی تو بر پای در تخت
# Token IDs: [5833, 3649, 1611, 3904, 2198, 1116, 7980, 3179, 2043]

# Candidate 3: هر که سرو شود در جهان ما نیز تو هست
# Token IDs: [7671, 8629, 4307, 4713, 3179, 2417, 5833, 7594, 2198, 7696]

# Candidate 4: آن را که بر زمین و سر و در آستان
# Token IDs: [187, 3649, 8629, 1116, 4050, 7814, 4254, 7814, 3179, 107]

# Candidate 5: تا تو در نظر به هر کسی که شود
# Token IDs: [1989, 2198, 3179, 7185, 1611, 7671, 8520, 8629, 4713]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: نه که چون تو دارد که در سر آید
# Token IDs: [7352, 8629, 8330, 2198, 3108, 8629, 3179, 4254, 265]

# Candidate 2: مگر در آن سخن که تو در کنار آید
# Token IDs: [6518, 3179, 187, 4240, 8629, 2198, 3179, 8595, 265]

# Candidate 3: تا ز دست تو رود که سر بر آن بازآمد
# Token IDs: [1989, 3950, 3313, 2198, 3863, 8629, 4254, 1116, 187, 793]

# Candidate 4: چون در جهان نظر باشد که تو باشم
# Token IDs: [8330, 3179, 2417, 7185, 833, 8629, 2198, 836]

# Candidate 5: که به یک سر آمد و هر جا که در جهان
# Token IDs: [8629, 1611, 9041, 4254, 165, 7814, 7671, 2281, 8629, 3179, 2417]
# !_______________________________new____________________________________
# Epoch 01 | Train loss 6.2842 | Val loss 5.6546 | Val PPL 285.60
# Best model saved!
# Epoch 02 | Train loss 5.8572 | Val loss 5.5143 | Val PPL 248.21
# Best model saved!
# Epoch 03 | Train loss 5.7070 | Val loss 5.4830 | Val PPL 240.57
# Best model saved!
# Epoch 04 | Train loss 5.5761 | Val loss 5.4321 | Val PPL 228.63
# Best model saved!
# Epoch 05 | Train loss 5.4390 | Val loss 5.4116 | Val PPL 223.98
# Best model saved!
# Epoch 06 | Train loss 5.3101 | Val loss 5.4021 | Val PPL 221.87
# Best model saved!
# Epoch 07 | Train loss 5.1819 | Val loss 5.4069 | Val PPL 222.95
# Early stopping counter: 1/7
# Epoch 08 | Train loss 5.0560 | Val loss 5.4141 | Val PPL 224.55
# Early stopping counter: 2/7
# Epoch 09 | Train loss 4.9330 | Val loss 5.4369 | Val PPL 229.73
# Early stopping counter: 3/7
# Epoch 10 | Train loss 4.8085 | Val loss 5.4507 | Val PPL 232.93
# Early stopping counter: 4/7
# Epoch 11 | Train loss 4.6468 | Val loss 5.4564 | Val PPL 234.25
# Early stopping counter: 5/7
# Epoch 12 | Train loss 4.5800 | Val loss 5.4688 | Val PPL 237.16
# Early stopping counter: 6/7
# Epoch 13 | Train loss 4.5200 | Val loss 5.4914 | Val PPL 242.61
# Early stopping counter: 7/7
# Early stopping at epoch 13
# Best model loaded successfully!

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: که به از وی ز دست ما در بند
# Token IDs: [8333, 1527, 343, 7659, 3811, 3189, 5610, 3056, 1464]

# Candidate 2: که به سر از سر و بر سر در دست آید
# Token IDs: [8333, 1527, 4106, 343, 4106, 7539, 1043, 4106, 3056, 3189, 255]

# Candidate 3: که در دست او چون تو به زندان ؟
# Token IDs: [8333, 3056, 3189, 614, 8041, 2096, 1527, 3924, 8]

# Candidate 4: که در میان و چشم او بر دل
# Token IDs: [8333, 3056, 6285, 7539, 7981, 614, 1043, 3250]

# Candidate 5: وگر به دست و هم در بند او
# Token IDs: [7655, 1527, 3189, 7539, 7446, 3056, 1464, 614]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: که مرا به هر چه کنم از دوست در دوست ؟
# Token IDs: [8333, 5798, 1527, 7400, 8031, 8316, 343, 3391, 3056, 3391, 8]

# Candidate 2: که تو در این نظر دل از من به دوست بود
# Token IDs: [8333, 2096, 3056, 670, 6926, 3250, 343, 6114, 1527, 3391, 1564]

# Candidate 3: که هر در عشق ما چه بر این دوست آید
# Token IDs: [8333, 7400, 3056, 4975, 5610, 8031, 1043, 670, 3391, 255]

# Candidate 4: به روی تو نتوان که بر دست ما دوست
# Token IDs: [1527, 3765, 2096, 6699, 8333, 1043, 3189, 5610, 3391]

# Candidate 5: چون از دل به در دوست در من است
# Token IDs: [8041, 343, 3250, 1527, 3056, 3391, 3056, 6114, 356]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: به گوش که سر ما از تو در او دارد
# Token IDs: [1527, 8628, 8333, 4106, 5610, 343, 2096, 3056, 614, 2986]

# Candidate 2: چو چشم و تو بر هر که به دست تو در دل کشم
# Token IDs: [8037, 7981, 7539, 2096, 1043, 7400, 8333, 1527, 3189, 2096, 3056, 3250, 8240]

# Candidate 3: در آن به که تو از سر و بر پای می‌رود
# Token IDs: [3056, 180, 1527, 8333, 2096, 343, 4106, 7539, 1043, 7698, 6398]

# Candidate 4: که بر دل و تو به جان و من ز تو باز
# Token IDs: [8333, 1043, 3250, 7539, 2096, 1527, 2189, 7539, 6114, 3811, 2096, 724]

# Candidate 5: به هیچ به جان تو بر دست من
# Token IDs: [1527, 7530, 1527, 2189, 2096, 1043, 3189, 6114]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: به هر دم که در دل از وی ، به هم است
# Token IDs: [1527, 7400, 3312, 8333, 3056, 3250, 343, 7659, 7, 1527, 7446, 356]

# Candidate 2: وگر بر من نیاید در سر و گفت
# Token IDs: [7655, 1043, 6114, 7319, 3056, 4106, 7539, 8538]

# Candidate 3: یکی در آن سخن که در او کرد و از دست
# Token IDs: [8742, 3056, 180, 4093, 8333, 3056, 614, 8173, 7539, 343, 3189]

# Candidate 4: به دست بر سر دشمن ، ز این جای کسی
# Token IDs: [1527, 3189, 1043, 4106, 3215, 7, 3811, 670, 2220, 8226]

# Candidate 5: به چه بر دست در ما از این سخن
# Token IDs: [1527, 8031, 1043, 3189, 3056, 5610, 343, 670, 4093]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: گر تو در من بر آن جا که چه سود است و گل
# Token IDs: [8424, 2096, 3056, 6114, 1043, 180, 2178, 8333, 8031, 4292, 356, 7539, 8560]

# Candidate 2: چو بر تو سرو سحر از سر به خاک برخاست
# Token IDs: [8037, 1043, 2096, 4159, 4081, 343, 4106, 1527, 2597, 1101]

# Candidate 3: گر به در دل و بر آتش در دهان روی تو
# Token IDs: [8424, 1527, 3056, 3250, 7539, 1043, 25, 3056, 3333, 3765, 2096]

# Candidate 4: گر چه دارد به آب روی گل باد
# Token IDs: [8424, 8031, 2986, 1527, 10, 3765, 8560, 692]

# Candidate 5: به یک جا که چون روی تو در گل ماند
# Token IDs: [1527, 8730, 2178, 8333, 8041, 3765, 2096, 3056, 8560, 5636]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: که در هر همه دل از آن که بر دل آید
# Token IDs: [8333, 3056, 7400, 7471, 3250, 343, 180, 8333, 1043, 3250, 255]

# Candidate 2: از ما چه در او در جهان در روی تو داری
# Token IDs: [343, 5610, 8031, 3056, 614, 3056, 2308, 3056, 3765, 2096, 2994]

# Candidate 3: که بر در او به دست از ما چه سود است ست
# Token IDs: [8333, 1043, 3056, 614, 1527, 3189, 343, 5610, 8031, 4292, 356, 4056]

# Candidate 4: در میان هر که بر سر تو در آغوش می‌رود
# Token IDs: [3056, 6285, 7400, 8333, 1043, 4106, 2096, 3056, 138, 6398]

# Candidate 5: بر او و چشم به دست در سر و بر آن روی
# Token IDs: [1043, 614, 7539, 7981, 1527, 3189, 3056, 4106, 7539, 1043, 180, 3765]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: ز بهر او بر این ، در تخت و گفت
# Token IDs: [3811, 1541, 614, 1043, 670, 7, 3056, 1947, 7539, 8538]

# Candidate 2: به چشم تو در او ، که بر ملک و دین آید
# Token IDs: [1527, 7981, 2096, 3056, 614, 7, 8333, 1043, 6097, 7539, 3469, 255]

# Candidate 3: که در پی او و در میان آید ،
# Token IDs: [8333, 3056, 7876, 614, 7539, 3056, 6285, 255, 7]

# Candidate 4: تو را به کس کند چه ، در سخن بود
# Token IDs: [2096, 3512, 1527, 8215, 8309, 8031, 7, 3056, 4093, 1564]

# Candidate 5: چه را بر تو در آن ملک و سخن
# Token IDs: [8031, 3512, 1043, 2096, 3056, 180, 6097, 7539, 4093]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: هر که بر آن کس که به هیچ چه باشم شود
# Token IDs: [7400, 8333, 1043, 180, 8215, 8333, 1527, 7530, 8031, 768, 4555]

# Candidate 2: چو به دست دوستان کنی به در دوست
# Token IDs: [8037, 1527, 3189, 3392, 8327, 1527, 3056, 3391]

# Candidate 3: ز روی تو نه از این که بی تو بود
# Token IDs: [3811, 3765, 2096, 7091, 343, 670, 8333, 1728, 2096, 1564]

# Candidate 4: که چه به در سر پای سر در کنار است
# Token IDs: [8333, 8031, 1527, 3056, 4106, 7698, 4106, 3056, 8300, 356]

# Candidate 5: به سر از تو در او چشم و ما است
# Token IDs: [1527, 4106, 343, 2096, 3056, 614, 7981, 7539, 5610, 356]

# !____________________________more data finetune __________________________________
# [phase 1: extra + Saadi] Epoch 01 | Train loss 5.6050 | Val loss 5.8964 | Val PPL 363.71
# Best model saved!
# [phase 1: extra + Saadi] Epoch 02 | Train loss 5.0235 | Val loss 5.8314 | Val PPL 340.83
# Best model saved!
# [phase 1: extra + Saadi] Epoch 03 | Train loss 4.7078 | Val loss 5.8634 | Val PPL 351.93
# Early stopping counter: 1/7
# [phase 1: extra + Saadi] Epoch 04 | Train loss 4.4549 | Val loss 5.9073 | Val PPL 367.70
# Early stopping counter: 2/7
# [phase 1: extra + Saadi] Epoch 05 | Train loss 4.2309 | Val loss 5.9436 | Val PPL 381.32
# Early stopping counter: 3/7
# [phase 1: extra + Saadi] Epoch 06 | Train loss 4.0207 | Val loss 5.9885 | Val PPL 398.80
# Early stopping counter: 4/7
# [phase 1: extra + Saadi] Epoch 07 | Train loss 3.7559 | Val loss 5.9874 | Val PPL 398.37
# Early stopping counter: 5/7
# [phase 1: extra + Saadi] Epoch 08 | Train loss 3.6304 | Val loss 6.0182 | Val PPL 410.85
# Early stopping counter: 6/7
# [phase 1: extra + Saadi] Epoch 09 | Train loss 3.5207 | Val loss 6.0248 | Val PPL 413.55
# Early stopping counter: 7/7
# Early stopping at epoch 9
# [phase 2: Saadi only] Epoch 01 | Train loss 5.4308 | Val loss 5.3056 | Val PPL 201.47
# Best model saved!
# [phase 2: Saadi only] Epoch 02 | Train loss 5.1133 | Val loss 5.3163 | Val PPL 203.64
# Early stopping counter: 1/7
# [phase 2: Saadi only] Epoch 03 | Train loss 4.8381 | Val loss 5.3581 | Val PPL 212.31
# Early stopping counter: 2/7
# [phase 2: Saadi only] Epoch 04 | Train loss 4.5657 | Val loss 5.4409 | Val PPL 230.64
# Early stopping counter: 3/7
# [phase 2: Saadi only] Epoch 05 | Train loss 4.2944 | Val loss 5.4938 | Val PPL 243.18
# Early stopping counter: 4/7
# [phase 2: Saadi only] Epoch 06 | Train loss 3.9156 | Val loss 5.5414 | Val PPL 255.04
# Early stopping counter: 5/7
# [phase 2: Saadi only] Epoch 07 | Train loss 3.7494 | Val loss 5.6059 | Val PPL 272.02
# Early stopping counter: 6/7
# [phase 2: Saadi only] Epoch 08 | Train loss 3.5992 | Val loss 5.6568 | Val PPL 286.22
# Early stopping counter: 7/7
# Early stopping at epoch 8
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase 2: Saadi only
# Best Epoch: 1
# Best Val Loss: 5.305645445762632

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: که با تو چه بود ای آن جا بگوی
# Token IDs: [8333, 686, 2096, 8031, 1564, 649, 180, 2178, 1713]

# Candidate 2: چو در پای تو یک ره به دام
# Token IDs: [8037, 3056, 7698, 2096, 8730, 3693, 1527, 3006]

# Candidate 3: تو بر او خود در آن زمان به دام ؟
# Token IDs: [2096, 1043, 614, 2868, 3056, 180, 3898, 1527, 3006, 8]

# Candidate 4: در چشم او به هم بر روی تست
# Token IDs: [3056, 7981, 614, 1527, 7446, 1043, 3765, 1990]

# Candidate 5: که در هر کس به یک شب از وی
# Token IDs: [8333, 3056, 7400, 8215, 1527, 8730, 4407, 343, 7659]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: به هیچ دوست که من از این عالم نیست
# Token IDs: [1527, 7530, 3391, 8333, 6114, 343, 670, 4900, 7331]

# Candidate 2: و‌گر تو به هم خود باشد نه هر که چه داری
# Token IDs: [7668, 2096, 1527, 7446, 2868, 765, 7091, 7400, 8333, 8031, 2994]

# Candidate 3: تو در این است کز هر شب و نظر داری
# Token IDs: [2096, 3056, 670, 356, 8211, 7400, 4407, 7539, 6926, 2994]

# Candidate 4: که در نظر تو بر وی بود هر کسی کس را
# Token IDs: [8333, 3056, 6926, 2096, 1043, 7659, 1564, 7400, 8226, 8215, 3512]

# Candidate 5: مرا در آن سخن که تو باشم ز من دوست
# Token IDs: [5798, 3056, 180, 4093, 8333, 2096, 768, 3811, 6114, 3391]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: که نه هر کسی از من خبر تو در جهان
# Token IDs: [8333, 7091, 7400, 8226, 343, 6114, 2608, 2096, 3056, 2308]

# Candidate 2: گر چه باشد که سر به جان برود
# Token IDs: [8424, 8031, 765, 8333, 4106, 1527, 2189, 1209]

# Candidate 3: که در چشم تو به جز من و سر دل دارم
# Token IDs: [8333, 3056, 7981, 2096, 1527, 2243, 6114, 7539, 4106, 3250, 2989]

# Candidate 4: گر چه دانی که در پای تو داری
# Token IDs: [8424, 8031, 3038, 8333, 3056, 7698, 2096, 2994]

# Candidate 5: که در نظر تو داری نه بی یار و هم
# Token IDs: [8333, 3056, 6926, 2096, 2994, 7091, 1728, 8680, 7539, 7446]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: به مردی و کرم از وی در جهان
# Token IDs: [1527, 5838, 7539, 8196, 343, 7659, 3056, 2308]

# Candidate 2: به هیچ خود کند از وی چه غم ؟
# Token IDs: [1527, 7530, 2868, 8309, 343, 7659, 8031, 5149, 8]

# Candidate 3: به خدمت و نیک ما ز رای من
# Token IDs: [1527, 2645, 7539, 7355, 5610, 3811, 3540, 6114]

# Candidate 4: چرا به نیکی نتوان گفت و مرد
# Token IDs: [7970, 1527, 7376, 6699, 8538, 7539, 5818]

# Candidate 5: به شمشیر و نیک در میان او
# Token IDs: [1527, 4500, 7539, 7355, 3056, 6285, 614]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: وین بوی مشک و لاله چون بوستان خوش ماند
# Token IDs: [7662, 1592, 5946, 7539, 5540, 8041, 1582, 2899, 5636]

# Candidate 2: چو بوی بلبل ز گلستان سرو بهار برخاست
# Token IDs: [8037, 1592, 1413, 3811, 8572, 4159, 1529, 1101]

# Candidate 3: گل است که چو سرو نباشد ز بوی یار
# Token IDs: [8560, 356, 8333, 8037, 4159, 6647, 3811, 1592, 8680]

# Candidate 4: گر بوی بوستان بر بالای باد ماند
# Token IDs: [8424, 1592, 1582, 1043, 791, 692, 5636]

# Candidate 5: به بوی بلبل از لب سرو خوش نباشد
# Token IDs: [1527, 1592, 1413, 343, 5546, 4159, 2899, 6647]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: وز روی یار من و بی تو چون دل در همه ماند
# Token IDs: [7600, 3765, 8680, 6114, 7539, 1728, 2096, 8041, 3250, 3056, 7471, 5636]

# Candidate 2: نه از این طرف که به چشم تو باشم ز سر برفت
# Token IDs: [7091, 343, 670, 4806, 8333, 1527, 7981, 2096, 768, 3811, 4106, 1158]

# Candidate 3: که در پای تو بر هر چه گفت است
# Token IDs: [8333, 3056, 7698, 2096, 1043, 7400, 8031, 8538, 356]

# Candidate 4: که به روی تو بود در این روز دگر شب شود
# Token IDs: [8333, 1527, 3765, 2096, 1564, 3056, 670, 3727, 3423, 4407, 4555]

# Candidate 5: وین که روز شب و چشم در او بود به یک دم
# Token IDs: [7662, 8333, 3727, 4407, 7539, 7981, 3056, 614, 1564, 1527, 8730, 3312]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: ز ما به سر در تو ملک و روی خوب
# Token IDs: [3811, 5610, 1527, 4106, 3056, 2096, 6097, 7539, 3765, 2858]

# Candidate 2: که در جهان کند به حسن او روی درویشان
# Token IDs: [8333, 3056, 2308, 8309, 1527, 2445, 614, 3765, 3146]

# Candidate 3: که با تو بر روی من داری ز ما خود
# Token IDs: [8333, 686, 2096, 1043, 3765, 6114, 2994, 3811, 5610, 2868]

# Candidate 4: که بر این کس بود در همه عالم نیست
# Token IDs: [8333, 1043, 670, 8215, 1564, 3056, 7471, 4900, 7331]

# Candidate 5: به هیچ خود ، که بر من ما را
# Token IDs: [1527, 7530, 2868, 7, 8333, 1043, 6114, 5610, 3512]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: ور تو به هیچ رسد که مرا در کمند یار نیست
# Token IDs: [7583, 2096, 1527, 7530, 3603, 8333, 5798, 3056, 8291, 8680, 7331]

# Candidate 2: گر دل و سر برود از این روز به جان برآید
# Token IDs: [8424, 3250, 7539, 4106, 1209, 343, 670, 3727, 1527, 2189, 1062]

# Candidate 3: که هر شب را سر بر وی رود به پایان
# Token IDs: [8333, 7400, 4407, 3512, 4106, 1043, 7659, 3724, 1527, 7701]

# Candidate 4: که در بند تو آید نه از دست جانان
# Token IDs: [8333, 3056, 1464, 2096, 255, 7091, 343, 3189, 2191]

# Candidate 5: به چشم و تو بر من در او چه کار آید
# Token IDs: [1527, 7981, 7539, 2096, 1043, 6114, 3056, 614, 8031, 8084, 255]

# *--------------------------------------------------------------------------------------hidden dim 768
# [phase 1: extra + Saadi] Epoch 01 | Train loss 5.5596 | Val loss 5.8817 | Val PPL 358.41
# Best model saved!
# [phase 1: extra + Saadi] Epoch 02 | Train loss 4.9463 | Val loss 5.8259 | Val PPL 338.96
# Best model saved!
# [phase 1: extra + Saadi] Epoch 03 | Train loss 4.6107 | Val loss 5.8673 | Val PPL 353.31
# Early stopping counter: 1/5
# [phase 1: extra + Saadi] Epoch 04 | Train loss 4.3301 | Val loss 5.9072 | Val PPL 367.68
# Early stopping counter: 2/5
# [phase 1: extra + Saadi] Epoch 05 | Train loss 4.0717 | Val loss 5.9905 | Val PPL 399.60
# Early stopping counter: 3/5
# [phase 1: extra + Saadi] Epoch 06 | Train loss 3.8192 | Val loss 6.0989 | Val PPL 445.35
# Early stopping counter: 4/5
# [phase 1: extra + Saadi] Epoch 07 | Train loss 3.4718 | Val loss 6.1551 | Val PPL 471.09
# Early stopping counter: 5/5
# Early stopping at epoch 7
# [phase 2: Saadi only] Epoch 01 | Train loss 5.3891 | Val loss 5.3132 | Val PPL 203.00
# Best model saved!
# [phase 2: Saadi only] Epoch 02 | Train loss 5.0279 | Val loss 5.3155 | Val PPL 203.47
# Early stopping counter: 1/5
# [phase 2: Saadi only] Epoch 03 | Train loss 4.6844 | Val loss 5.3917 | Val PPL 219.59
# Early stopping counter: 2/5
# [phase 2: Saadi only] Epoch 04 | Train loss 4.3372 | Val loss 5.5007 | Val PPL 244.86
# Early stopping counter: 3/5
# [phase 2: Saadi only] Epoch 05 | Train loss 3.9895 | Val loss 5.6484 | Val PPL 283.83
# Early stopping counter: 4/5
# [phase 2: Saadi only] Epoch 06 | Train loss 3.4828 | Val loss 5.7465 | Val PPL 313.11
# Early stopping counter: 5/5
# Early stopping at epoch 6
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase 2: Saadi only
# Best Epoch: 1
# Best Val Loss: 5.31318262958518

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: که چون تو را ز ما به سر نرود
# Token IDs: [8333, 8041, 2096, 3512, 3811, 5610, 1527, 4106, 6820]

# Candidate 2: که در این کس به خدمت توان بود
# Token IDs: [8333, 3056, 670, 8215, 1527, 2645, 2102, 1564]

# Candidate 3: به از دل در آغوش تو داری
# Token IDs: [1527, 343, 3250, 3056, 138, 2096, 2994]

# Candidate 4: ز دست تو در این است که چون موی
# Token IDs: [3811, 3189, 2096, 3056, 670, 356, 8333, 8041, 6234]

# Candidate 5: در او هر که خود به سر آید
# Token IDs: [3056, 614, 7400, 8333, 2868, 1527, 4106, 255]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: به هر که هیچ نیست جز در این نظر اوست
# Token IDs: [1527, 7400, 8333, 7530, 7331, 2243, 3056, 670, 6926, 618]

# Candidate 2: که این روز از آن نظر و ما بر او دارد
# Token IDs: [8333, 670, 3727, 343, 180, 6926, 7539, 5610, 1043, 614, 2986]

# Candidate 3: به امید تو که در این همه عالم نظر اوست
# Token IDs: [1527, 517, 2096, 8333, 3056, 670, 7471, 4900, 6926, 618]

# Candidate 4: به گوش خویش از تو خود چه غم دارد
# Token IDs: [1527, 8628, 2932, 343, 2096, 2868, 8031, 5149, 2986]

# Candidate 5: همه کس را مگر به پایان چه آید ؟
# Token IDs: [7471, 8215, 3512, 6270, 1527, 7701, 8031, 255, 8]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: اگر چه گویم به یک دم که تویی
# Token IDs: [644, 8031, 8648, 1527, 8730, 3312, 8333, 2134]

# Candidate 2: که چون تو به جان و من دارم ز سر می‌بری
# Token IDs: [8333, 8041, 2096, 1527, 2189, 7539, 6114, 2989, 3811, 4106, 6340]

# Candidate 3: که نه از تو بیرون نباشد به جای کسی
# Token IDs: [8333, 7091, 343, 2096, 1783, 6647, 1527, 2220, 8226]

# Candidate 4: بر دل من و به جان آمد اگر غم آید
# Token IDs: [1043, 3250, 6114, 7539, 1527, 2189, 158, 644, 5149, 255]

# Candidate 5: من در نظر و چه کنم که تو به پایان
# Token IDs: [6114, 3056, 6926, 7539, 8031, 8316, 8333, 2096, 1527, 7701]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: مرا در آن سخن به هیچ خود
# Token IDs: [5798, 3056, 180, 4093, 1527, 7530, 2868]

# Candidate 2: به یک ساعت از او در جهان عالم
# Token IDs: [1527, 8730, 4011, 343, 614, 3056, 2308, 4900]

# Candidate 3: ز رحمت ، در جهان روی زمین بر
# Token IDs: [3811, 3562, 7, 3056, 2308, 3765, 3909, 1043]

# Candidate 4: وگر قبول است و در سر کوی
# Token IDs: [7655, 5413, 356, 7539, 3056, 4106, 8370]

# Candidate 5: به از خود که در جهان بود بر این دو ؟
# Token IDs: [1527, 343, 2868, 8333, 3056, 2308, 1564, 1043, 670, 3358, 8]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: که بر سر دل و لاله به بوستان آید
# Token IDs: [8333, 1043, 4106, 3250, 7539, 5540, 1527, 1582, 255]

# Candidate 2: چو زر از خار بلبل ، یا سرو خوش است
# Token IDs: [8037, 3866, 343, 2552, 1413, 7, 8671, 4159, 2899, 356]

# Candidate 3: چو گل به مشک برآمد و بوی خار برخاست
# Token IDs: [8037, 8560, 1527, 5946, 1053, 7539, 1592, 2552, 1101]

# Candidate 4: بلبل چو به بوی تو از مشک برخاست
# Token IDs: [1413, 8037, 1527, 1592, 2096, 343, 5946, 1101]

# Candidate 5: یا درخت گل به لاله و بلبل در بوستان ست
# Token IDs: [8671, 3088, 8560, 1527, 5540, 7539, 1413, 3056, 1582, 4056]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: که بر باد و سر آتش دل به دریا نرود
# Token IDs: [8333, 1043, 692, 7539, 4106, 25, 3250, 1527, 3165, 6820]

# Candidate 2: که از تو به در چشم تو چه رسد دل ؟
# Token IDs: [8333, 343, 2096, 1527, 3056, 7981, 2096, 8031, 3603, 3250, 8]

# Candidate 3: که چون همه روز شب از من برون شد و روز
# Token IDs: [8333, 8041, 7471, 3727, 4407, 343, 6114, 1212, 4433, 7539, 3727]

# Candidate 4: که در آن سخن به جز او و روز می‌شود
# Token IDs: [8333, 3056, 180, 4093, 1527, 2243, 614, 7539, 3727, 6422]

# Candidate 5: که نه بر دل و لاله برآمد به بوی تو آید
# Token IDs: [8333, 7091, 1043, 3250, 7539, 5540, 1053, 1527, 1592, 2096, 255]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: به هیچ ملک و کرم بد ما نیز نیست
# Token IDs: [1527, 7530, 6097, 7539, 8196, 965, 5610, 7327, 7331]

# Candidate 2: ور نکنی به جز خود نیز این بنده خویش
# Token IDs: [7583, 7209, 1527, 2243, 2868, 7327, 670, 1470, 2932]

# Candidate 3: تا ماه بر زمین و دین و زر شود
# Token IDs: [1897, 5649, 1043, 3909, 7539, 3469, 7539, 3866, 4555]

# Candidate 4: تو را مگر ملک و ما بر او در این ماند
# Token IDs: [2096, 3512, 6270, 6097, 7539, 5610, 1043, 614, 3056, 670, 5636]

# Candidate 5: به رحمت تو از سر و کرم بر زمین کنیم
# Token IDs: [1527, 3562, 2096, 343, 4106, 7539, 8196, 1043, 3909, 8330]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: چه کند که در آن ره به جز وی بازآمد
# Token IDs: [8031, 8309, 8333, 3056, 180, 3693, 1527, 2243, 7659, 727]

# Candidate 2: به گوش تو در دل و پای جان برود
# Token IDs: [1527, 8628, 2096, 3056, 3250, 7539, 7698, 2189, 1209]

# Candidate 3: به جز دل که با تو بی دوست آید
# Token IDs: [1527, 2243, 3250, 8333, 686, 2096, 1728, 3391, 255]

# Candidate 4: به هر که دگر ره در آغوش آید
# Token IDs: [1527, 7400, 8333, 3423, 3693, 3056, 138, 255]

# Candidate 5: که بر دل نهد سر و جان آید و روز
# Token IDs: [8333, 1043, 3250, 7112, 4106, 7539, 2189, 255, 7539, 3727]
# ! hidden dim 1024
# [phase 1: extra + Saadi] Epoch 01 | Train loss 5.5169 | Val loss 5.8688 | Val PPL 353.81
# Best model saved!
# [phase 1: extra + Saadi] Epoch 02 | Train loss 4.9047 | Val loss 5.8099 | Val PPL 333.58
# Best model saved!
# [phase 1: extra + Saadi] Epoch 03 | Train loss 4.5524 | Val loss 5.8630 | Val PPL 351.78
# Early stopping counter: 1/5
# [phase 1: extra + Saadi] Epoch 04 | Train loss 4.2456 | Val loss 5.9119 | Val PPL 369.42
# Early stopping counter: 2/5
# [phase 1: extra + Saadi] Epoch 05 | Train loss 3.9556 | Val loss 6.0442 | Val PPL 421.64
# Early stopping counter: 3/5
# [phase 1: extra + Saadi] Epoch 06 | Train loss 3.6637 | Val loss 6.2335 | Val PPL 509.55
# Early stopping counter: 4/5
# [phase 1: extra + Saadi] Epoch 07 | Train loss 3.2487 | Val loss 6.3105 | Val PPL 550.30
# Early stopping counter: 5/5
# Early stopping at epoch 7
# [phase 2: Saadi only] Epoch 01 | Train loss 5.3463 | Val loss 5.3095 | Val PPL 202.25
# Best model saved!
# [phase 2: Saadi only] Epoch 02 | Train loss 4.9488 | Val loss 5.3128 | Val PPL 202.91
# Early stopping counter: 1/5
# [phase 2: Saadi only] Epoch 03 | Train loss 4.5510 | Val loss 5.4245 | Val PPL 226.89
# Early stopping counter: 2/5
# [phase 2: Saadi only] Epoch 04 | Train loss 4.1403 | Val loss 5.6027 | Val PPL 271.16
# Early stopping counter: 3/5
# [phase 2: Saadi only] Epoch 05 | Train loss 3.7244 | Val loss 5.7733 | Val PPL 321.60
# Early stopping counter: 4/5
# [phase 2: Saadi only] Epoch 06 | Train loss 3.1336 | Val loss 5.9168 | Val PPL 371.21
# Early stopping counter: 5/5
# Early stopping at epoch 6
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase 2: Saadi only
# Best Epoch: 1
# Best Val Loss: 5.309524939656633

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: از وی به که در جهان ماند
# Token IDs: [343, 7659, 1527, 8333, 3056, 2308, 5636]

# Candidate 2: که در زیر سر دل تو باشد
# Token IDs: [8333, 3056, 3973, 4106, 3250, 2096, 765]

# Candidate 3: که در بند عشق تو باشد
# Token IDs: [8333, 3056, 1464, 4975, 2096, 765]

# Candidate 4: که در وی ره به جز باز آید
# Token IDs: [8333, 3056, 7659, 3693, 1527, 2243, 724, 255]

# Candidate 5: که در وی چو روی تو داری ز دست
# Token IDs: [8333, 3056, 7659, 8037, 3765, 2096, 2994, 3811, 3189]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: که من و دل از دست تو در کنار است
# Token IDs: [8333, 6114, 7539, 3250, 343, 3189, 2096, 3056, 8300, 356]

# Candidate 2: که از چشم دوست در میان اوست
# Token IDs: [8333, 343, 7981, 3391, 3056, 6285, 618]

# Candidate 3: اگر هر چه در دل من این جا که بر او می‌گذرد
# Token IDs: [644, 7400, 8031, 3056, 3250, 6114, 670, 2178, 8333, 1043, 614, 6507]

# Candidate 4: چو او را که از دست تو باشم به روی دوست
# Token IDs: [8037, 614, 3512, 8333, 343, 3189, 2096, 768, 1527, 3765, 3391]

# Candidate 5: که هر کس به روی دیوار تو باشد
# Token IDs: [8333, 7400, 8215, 1527, 3765, 3475, 2096, 765]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: که در بند تو چون موی روی به دریا روند
# Token IDs: [8333, 3056, 1464, 2096, 8041, 6234, 3765, 1527, 3165, 3762]

# Candidate 2: هر کسی که ز روی تو بر سر زلف آید
# Token IDs: [7400, 8226, 8333, 3811, 3765, 2096, 1043, 4106, 3891, 255]

# Candidate 3: که در خانه همه وقت و آتش من است
# Token IDs: [8333, 3056, 2593, 7471, 7638, 7539, 25, 6114, 356]

# Candidate 4: ز خواب که در میان دل من دارم
# Token IDs: [3811, 2794, 8333, 3056, 6285, 3250, 6114, 2989]

# Candidate 5: که به هر وقت در آن دم به شب می‌نگرم
# Token IDs: [8333, 1527, 7400, 7638, 3056, 180, 3312, 1527, 4407, 6469]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: به خدمت و خداوند کرم ، خرد
# Token IDs: [1527, 2645, 7539, 2627, 8196, 7, 2667]

# Candidate 2: وگر بر زیردستان زنی
# Token IDs: [7655, 1043, 3976, 3942]

# Candidate 3: به از دوست در جهان ، ملک و جاه
# Token IDs: [1527, 343, 3391, 3056, 2308, 7, 6097, 7539, 2213]

# Candidate 4: به از خویشتن در این شهر و دین
# Token IDs: [1527, 343, 2934, 3056, 670, 4536, 7539, 3469]

# Candidate 5: نه از دست او بر سر کوی خویش
# Token IDs: [7091, 343, 3189, 614, 1043, 4106, 8370, 2932]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: در سر دل و خار شد چو بلبل برخاست
# Token IDs: [3056, 4106, 3250, 7539, 2552, 4433, 8037, 1413, 1101]

# Candidate 2: گر ماه در چمن و گل چون موی تو کرد
# Token IDs: [8424, 5649, 3056, 8000, 7539, 8560, 8041, 6234, 2096, 8173]

# Candidate 3: چو ماه از بلبل سبزه و لاله برخاست
# Token IDs: [8037, 5649, 343, 1413, 4045, 7539, 5540, 1101]

# Candidate 4: به هر جا که سرو بود در چمن زد شد از این لب برخاست
# Token IDs: [1527, 7400, 2178, 8333, 4159, 1564, 3056, 8000, 3856, 4433, 343, 670, 5546, 1101]

# Candidate 5: یا نه سرو که با قد و بالای بالا
# Token IDs: [8671, 7091, 4159, 8333, 686, 5423, 7539, 791, 787]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: ز خواب و صبح تا در جهان شب به تو برخاست
# Token IDs: [3811, 2794, 7539, 4670, 1897, 3056, 2308, 4407, 1527, 2096, 1101]

# Candidate 2: که تو در کنار و شب به چشم باز ست
# Token IDs: [8333, 2096, 3056, 8300, 7539, 4407, 1527, 7981, 724, 4056]

# Candidate 3: کز او به چشم تو بر من چه رسد در بهشت
# Token IDs: [8211, 614, 1527, 7981, 2096, 1043, 6114, 8031, 3603, 3056, 1547]

# Candidate 4: ز چشم خواب که در هر روز به شب می‌نگرم
# Token IDs: [3811, 7981, 2794, 8333, 3056, 7400, 3727, 1527, 4407, 6469]

# Candidate 5: نه از بهر خواب و شب به در خم تو ماند
# Token IDs: [7091, 343, 1541, 2794, 7539, 4407, 1527, 3056, 2779, 2096, 5636]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: که آن در جهان نباشد به هیچ درویشان
# Token IDs: [8333, 180, 3056, 2308, 6647, 1527, 7530, 3146]

# Candidate 2: هر دو جهان را به که ما بر تو ماند
# Token IDs: [7400, 3358, 2308, 3512, 1527, 8333, 5610, 1043, 2096, 5636]

# Candidate 3: که هر وقت تو در جهان ما و نقش تست
# Token IDs: [8333, 7400, 7638, 2096, 3056, 2308, 5610, 7539, 6977, 1990]

# Candidate 4: که از ملک و ذکر تو در این همه عالم
# Token IDs: [8333, 343, 6097, 7539, 3506, 2096, 3056, 670, 7471, 4900]

# Candidate 5: که ما را به سر در تو بر هم نباشد
# Token IDs: [8333, 5610, 3512, 1527, 4106, 3056, 2096, 1043, 7446, 6647]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: هر که در این همه گویند ز تو باشم
# Token IDs: [7400, 8333, 3056, 670, 7471, 8651, 3811, 2096, 768]

# Candidate 2: گر نه دل به هر جا که جهان باشد
# Token IDs: [8424, 7091, 3250, 1527, 7400, 2178, 8333, 2308, 765]

# Candidate 3: گر کسی بر او پای تو باشم
# Token IDs: [8424, 8226, 1043, 614, 7698, 2096, 768]

# Candidate 4: از این طرف که در شهر آید و همه عالم داری
# Token IDs: [343, 670, 4806, 8333, 3056, 4536, 255, 7539, 7471, 4900, 2994]

# Candidate 5: به که روی تو در جهان باشد و من
# Token IDs: [1527, 8333, 3765, 2096, 3056, 2308, 765, 7539, 6114]
