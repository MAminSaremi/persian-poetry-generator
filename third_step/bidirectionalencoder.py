# !pip install hazm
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

DATA_PATH = Path('/content/saadi_clean.txt')

WORD2VEC_PATH = Path('/content/word2vec_checkpoint_cross_cluster.pt')
EMBEDDING_PATH = Path('/content/saadi_embeddings_cross_cluster.pt')
EXTRA_DATA = Path('/content/synthetic_free.txt')
HAFEZ_DATA = Path('/content/hafez_train.txt')
MOLAVI_DATA = Path('/content/molavi_train.txt')
ALL_DATA = Path('/content/poems_train.txt')

SEQ_LEN = 25
BATCH_SIZE = 32
EMBED_DIM = 300
HIDDEN_DIM = 768


EPOCHS = 100

LEARNING_RATE = 0.0005
PATIENCE = 3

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
print(f'using device: {DEVICE}')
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

    def load_encoded_pairs(path, word_to_id):

        if not path.exists():
            print(f"File not found: {path}")
            return []

        with path.open("r", encoding="utf-8") as f:
            lines = [
                line.strip()
                for line in f
                if line.strip()
                and not line.strip().startswith("number of beyts:")
            ]

        if len(lines) % 2 != 0:
            raise ValueError(
                f"{path.name}: Odd number of lines: {len(lines)}"
            )

        encoded_pairs = []

        for i in range(0, len(lines), 2):

            source = normalizer.normalize(lines[i])
            target = normalizer.normalize(lines[i + 1])

            source_ids = encode_sentense(source, word_to_id)
            target_ids = encode_sentense(target, word_to_id)

           
            if not source_ids or not target_ids:
                continue

            encoded_pairs.append((source_ids, target_ids))

        print(
            f"{path.name}: "
            f"{len(lines)//2} pairs read, "
            f"{len(encoded_pairs)} pairs kept"
        )

        return encoded_pairs
    extra_encoded = load_encoded_pairs(EXTRA_DATA, word_to_id)

    all_encoded = load_encoded_pairs(ALL_DATA, word_to_id)

    hafez_encoded = load_encoded_pairs(HAFEZ_DATA, word_to_id)

    molavi_encoded = load_encoded_pairs(MOLAVI_DATA, word_to_id)
    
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
        shuffle=True,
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
                patience=2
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
            encoded_beyts+extra_encoded+hafez_encoded+ molavi_encoded,
            sos_id,
            eos_id
        )
        mixed_loader = DataLoader(
            mixed_dataset,
            batch_size=BATCH_SIZE,
            collate_fn=collate_fn
            )
        all_dataset = Seq2SeqDataset(
            all_encoded,
            sos_id,
            eos_id
        )
        all_loader = DataLoader(
            all_dataset,
            batch_size=BATCH_SIZE,
            collate_fn=collate_fn
        )

        
        train_phase("phase 1: ALL" , all_loader , LEARNING_RATE , EPOCHS , PATIENCE)
        model.load_state_dict(
            torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=True
            )["state_dict"]
             )
        train_phase("phase 2: extra + Saadi + hafez + molavi" , mixed_loader , LEARNING_RATE , EPOCHS , PATIENCE)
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

# !____________________________more data finetune __________________________________
# [phase 1: extra + Saadi] Epoch 01 | Train loss 5.6062 | Val loss 5.9418 | Val PPL 380.62
# Best model saved!
# [phase 1: extra + Saadi] Epoch 02 | Train loss 5.0253 | Val loss 5.8300 | Val PPL 340.35
# Best model saved!
# [phase 1: extra + Saadi] Epoch 03 | Train loss 4.6990 | Val loss 5.8194 | Val PPL 336.77
# Best model saved!
# [phase 1: extra + Saadi] Epoch 04 | Train loss 4.4357 | Val loss 5.8556 | Val PPL 349.17
# Early stopping counter: 1/7
# [phase 1: extra + Saadi] Epoch 05 | Train loss 4.2027 | Val loss 5.9221 | Val PPL 373.18
# Early stopping counter: 2/7
# [phase 1: extra + Saadi] Epoch 06 | Train loss 3.9848 | Val loss 5.9929 | Val PPL 400.59
# Early stopping counter: 3/7
# [phase 1: extra + Saadi] Epoch 07 | Train loss 3.7754 | Val loss 6.0405 | Val PPL 420.12
# Early stopping counter: 4/7
# [phase 1: extra + Saadi] Epoch 08 | Train loss 3.5138 | Val loss 5.9962 | Val PPL 401.91
# Early stopping counter: 5/7
# [phase 1: extra + Saadi] Epoch 09 | Train loss 3.3958 | Val loss 6.0124 | Val PPL 408.46
# Early stopping counter: 6/7
# [phase 1: extra + Saadi] Epoch 10 | Train loss 3.2874 | Val loss 6.0326 | Val PPL 416.79
# Early stopping counter: 7/7
# Early stopping at epoch 10
# [phase 2: Saadi only] Epoch 01 | Train loss 5.2388 | Val loss 5.2996 | Val PPL 200.25
# Best model saved!
# [phase 2: Saadi only] Epoch 02 | Train loss 4.8909 | Val loss 5.3180 | Val PPL 203.98
# Early stopping counter: 1/7
# [phase 2: Saadi only] Epoch 03 | Train loss 4.5779 | Val loss 5.3438 | Val PPL 209.31
# Early stopping counter: 2/7
# [phase 2: Saadi only] Epoch 04 | Train loss 4.2733 | Val loss 5.4456 | Val PPL 231.75
# Early stopping counter: 3/7
# [phase 2: Saadi only] Epoch 05 | Train loss 3.9759 | Val loss 5.5528 | Val PPL 257.95
# Early stopping counter: 4/7
# [phase 2: Saadi only] Epoch 06 | Train loss 3.5721 | Val loss 5.5914 | Val PPL 268.11
# Early stopping counter: 5/7
# [phase 2: Saadi only] Epoch 07 | Train loss 3.3993 | Val loss 5.6363 | Val PPL 280.42
# Early stopping counter: 6/7
# [phase 2: Saadi only] Epoch 08 | Train loss 3.2471 | Val loss 5.6833 | Val PPL 293.92
# Early stopping counter: 7/7
# Early stopping at epoch 8
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase 2: Saadi only
# Best Epoch: 1
# Best Val Loss: 5.299550163079493

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: که چون مار بر سر کوی آید
# Token IDs: [8333, 8041, 5624, 1043, 4106, 8370, 255]

# Candidate 2: نه از بهر او در نظر ماند
# Token IDs: [7091, 343, 1541, 614, 3056, 6926, 5636]

# Candidate 3: که من از دست تو بر سر نهد
# Token IDs: [8333, 6114, 343, 3189, 2096, 1043, 4106, 7112]

# Candidate 4: به هر دم که دیگر کنی هم را
# Token IDs: [1527, 7400, 3312, 8333, 3489, 8327, 7446, 3512]

# Candidate 5: به گفتار و گفت در آن کس که هست
# Token IDs: [1527, 8540, 7539, 8538, 3056, 180, 8215, 8333, 7425]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: که به دست تو باشم از من چه کنم ؟
# Token IDs: [8333, 1527, 3189, 2096, 768, 343, 6114, 8031, 8316, 8]

# Candidate 2: به جز آن‌که در این جهان از او بر نمی‌آید
# Token IDs: [1527, 2243, 201, 3056, 670, 2308, 343, 614, 1043, 7014]

# Candidate 3: تو خود به دو عالم نه ما هم در نظر اوست
# Token IDs: [2096, 2868, 1527, 3358, 4900, 7091, 5610, 7446, 3056, 6926, 618]

# Candidate 4: که هر کسی از تو به دست دوست کند
# Token IDs: [8333, 7400, 8226, 343, 2096, 1527, 3189, 3391, 8309]

# Candidate 5: به گوش تو در جهان نظر از او نکوست
# Token IDs: [1527, 8628, 2096, 3056, 2308, 6926, 343, 614, 7214]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: تو از دست به خواب و سحر خوش است
# Token IDs: [2096, 343, 3189, 1527, 2794, 7539, 4081, 2899, 356]

# Candidate 2: به دست خویش از من خود چه کنم
# Token IDs: [1527, 3189, 2932, 343, 6114, 2868, 8031, 8316]

# Candidate 3: که بر روی تو از او به چه غم کند هزار
# Token IDs: [8333, 1043, 3765, 2096, 343, 614, 1527, 8031, 5149, 8309, 7416]

# Candidate 4: وز آن روز که بر خاک دل دارم
# Token IDs: [7600, 180, 3727, 8333, 1043, 2597, 3250, 2989]

# Candidate 5: که نه بر من و دل به جان برود از دست
# Token IDs: [8333, 7091, 1043, 6114, 7539, 3250, 1527, 2189, 1209, 343, 3189]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: چو مردان عیب بد بدی
# Token IDs: [8037, 5821, 5083, 965, 1032]

# Candidate 2: به دست خود کن و‌گر قبول کند
# Token IDs: [1527, 3189, 2868, 8299, 7668, 5413, 8309]

# Candidate 3: به رحمت و پاکیزه نیکی ، نیک رای
# Token IDs: [1527, 3562, 7539, 7697, 7376, 7, 7355, 3540]

# Candidate 4: که ما را نبود نام بد نیک و بس
# Token IDs: [8333, 5610, 3512, 6679, 6593, 965, 7355, 7539, 1292]

# Candidate 5: ز بد ، کرم کن و‌گر حق نیک گیر
# Token IDs: [3811, 965, 7, 8196, 8299, 7668, 2470, 7355, 8662]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: یا رب سرو روان در کنار دارم
# Token IDs: [8671, 3548, 4159, 3710, 3056, 8300, 2989]

# Candidate 2: که بوی گل و لاله بر باد آید
# Token IDs: [8333, 1592, 8560, 7539, 5540, 1043, 692, 255]

# Candidate 3: تا به سر در دل این جای گل آید
# Token IDs: [1897, 1527, 4106, 3056, 3250, 670, 2220, 8560, 255]

# Candidate 4: که بلبل از دهان و لب بر دل می‌رود
# Token IDs: [8333, 1413, 343, 3333, 7539, 5546, 1043, 3250, 6398]

# Candidate 5: بلبل از ناله آتش به لب خوش است
# Token IDs: [1413, 343, 6587, 25, 1527, 5546, 2899, 356]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: که شب صبح از خیال تو روز آید
# Token IDs: [8333, 4407, 4670, 343, 2944, 2096, 3727, 255]

# Candidate 2: وز او دیده ز ما به روی تو افتاد
# Token IDs: [7600, 614, 3457, 3811, 5610, 1527, 3765, 2096, 418]

# Candidate 3: گر به دست تو چه حاجت که خواب شد
# Token IDs: [8424, 1527, 3189, 2096, 8031, 2369, 8333, 2794, 4433]

# Candidate 4: از عشق و هر چه بود به دگر جان برد
# Token IDs: [343, 4975, 7539, 7400, 8031, 1564, 1527, 3423, 2189, 1118]

# Candidate 5: از خواب و روز بر روی تو می‌رود به گوش
# Token IDs: [343, 2794, 7539, 3727, 1043, 3765, 2096, 6398, 1527, 8628]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: در جهان هیچ ملک نباشد
# Token IDs: [3056, 2308, 7530, 6097, 6647]

# Candidate 2: که در زیر پای تو بر سر کوی تست
# Token IDs: [8333, 3056, 3973, 7698, 2096, 1043, 4106, 8370, 1990]

# Candidate 3: در میان دو عالم به حقیقت بازآمد
# Token IDs: [3056, 6285, 3358, 4900, 1527, 2481, 727]

# Candidate 4: به هر که جهان عالم نباشد در او
# Token IDs: [1527, 7400, 8333, 2308, 4900, 6647, 3056, 614]

# Candidate 5: که تو را خود همه عالم به جز این نیست
# Token IDs: [8333, 2096, 3512, 2868, 7471, 4900, 1527, 2243, 670, 7331]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: که تو را با ما نباشد در آن عالم
# Token IDs: [8333, 2096, 3512, 686, 5610, 6647, 3056, 180, 4900]

# Candidate 2: که نه خود به هر کس از سر و پا بر کنار
# Token IDs: [8333, 7091, 2868, 1527, 7400, 8215, 343, 4106, 7539, 7669, 1043, 8300]

# Candidate 3: که نه دست دارد ز سر کوی کمان
# Token IDs: [8333, 7091, 3189, 2986, 3811, 4106, 8370, 8280]

# Candidate 4: که ز روی او در کمند جان شود
# Token IDs: [8333, 3811, 3765, 614, 3056, 8291, 2189, 4555]

# Candidate 5: ور چه کنم که بر من خود به لب می‌بری
# Token IDs: [7583, 8031, 8316, 8333, 1043, 6114, 2868, 1527, 5546, 6340]

# !embedding = 300
# [phase 1: extra + Saadi] Epoch 01 | Train loss 5.4829 | Val loss 5.8545 | Val PPL 348.79
# Best model saved!
# [phase 1: extra + Saadi] Epoch 02 | Train loss 4.8179 | Val loss 5.7682 | Val PPL 319.97
# Best model saved!
# [phase 1: extra + Saadi] Epoch 03 | Train loss 4.4362 | Val loss 5.8004 | Val PPL 330.43
# Early stopping counter: 1/5
# [phase 1: extra + Saadi] Epoch 04 | Train loss 4.1161 | Val loss 5.8416 | Val PPL 344.32
# Early stopping counter: 2/5
# [phase 1: extra + Saadi] Epoch 05 | Train loss 3.8236 | Val loss 5.9163 | Val PPL 371.05
# Early stopping counter: 3/5
# [phase 1: extra + Saadi] Epoch 06 | Train loss 3.5519 | Val loss 6.0427 | Val PPL 421.04
# Early stopping counter: 4/5
# [phase 1: extra + Saadi] Epoch 07 | Train loss 3.2139 | Val loss 6.0067 | Val PPL 406.16
# Early stopping counter: 5/5
# Early stopping at epoch 7
# [phase 2: Saadi only] Epoch 01 | Train loss 5.2299 | Val loss 5.2575 | Val PPL 192.00
# Best model saved!
# [phase 2: Saadi only] Epoch 02 | Train loss 4.8188 | Val loss 5.2771 | Val PPL 195.81
# Early stopping counter: 1/5
# [phase 2: Saadi only] Epoch 03 | Train loss 4.4319 | Val loss 5.3770 | Val PPL 216.38
# Early stopping counter: 2/5
# [phase 2: Saadi only] Epoch 04 | Train loss 4.0476 | Val loss 5.4655 | Val PPL 236.40
# Early stopping counter: 3/5
# [phase 2: Saadi only] Epoch 05 | Train loss 3.6711 | Val loss 5.5953 | Val PPL 269.17
# Early stopping counter: 4/5
# [phase 2: Saadi only] Epoch 06 | Train loss 3.1820 | Val loss 5.7038 | Val PPL 300.01
# Early stopping counter: 5/5
# Early stopping at epoch 6
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase 2: Saadi only
# Best Epoch: 1
# Best Val Loss: 5.257496113502021

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: که دیگر به فضل آید چو در جهان است
# Token IDs: [8333, 3489, 1527, 5346, 255, 8037, 3056, 2308, 356]

# Candidate 2: در زیر هر لحظه که از او به جان رسد
# Token IDs: [3056, 3973, 7400, 5558, 8333, 343, 614, 1527, 2189, 3603]

# Candidate 3: که در آن سایه بر او آید چو روی و
# Token IDs: [8333, 3056, 180, 4039, 1043, 614, 255, 8037, 3765, 7539]

# Candidate 4: که در میان دل خلق جهان باشد
# Token IDs: [8333, 3056, 6285, 3250, 2768, 2308, 765]

# Candidate 5: که بر سر سودای او جای نیست
# Token IDs: [8333, 1043, 4106, 4295, 614, 2220, 7331]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: نه بس که در جهان این همه صورت و تو اوست
# Token IDs: [7091, 1292, 8333, 3056, 2308, 670, 7471, 4731, 7539, 2096, 618]

# Candidate 2: چو من اندر نظر تو باشد مگر آن کس که اوست
# Token IDs: [8037, 6114, 559, 6926, 2096, 765, 6270, 180, 8215, 8333, 618]

# Candidate 3: تو را که در میان همه عالم و ما به دوست
# Token IDs: [2096, 3512, 8333, 3056, 6285, 7471, 4900, 7539, 5610, 1527, 3391]

# Candidate 4: تو در هر که نظر از این جهان به کس اوست
# Token IDs: [2096, 3056, 7400, 8333, 6926, 343, 670, 2308, 1527, 8215, 618]

# Candidate 5: که تو را بر سر ما نیز به هیچ نیست دوست
# Token IDs: [8333, 2096, 3512, 1043, 4106, 5610, 7327, 1527, 7530, 7331, 3391]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: از آن روی مرا به شب و روز دگر
# Token IDs: [343, 180, 3765, 5798, 1527, 4407, 7539, 3727, 3423]

# Candidate 2: که بامداد در چشم و آب بر سر ریش
# Token IDs: [8333, 800, 3056, 7981, 7539, 10, 1043, 4106, 3804]

# Candidate 3: که بامداد برآمد به سر من
# Token IDs: [8333, 800, 1053, 1527, 4106, 6114]

# Candidate 4: چه غم دارد که سر به جان آید
# Token IDs: [8031, 5149, 2986, 8333, 4106, 1527, 2189, 255]

# Candidate 5: که شب در روز عشق تو گویی خواب ست
# Token IDs: [8333, 4407, 3056, 3727, 4975, 2096, 8654, 2794, 4056]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: تو را به هر جا که گویم سخن
# Token IDs: [2096, 3512, 1527, 7400, 2178, 8333, 8648, 4093]

# Candidate 2: به یک روز ، با من و نیک از وی
# Token IDs: [1527, 8730, 3727, 7, 686, 6114, 7539, 7355, 343, 7659]

# Candidate 3: که پیش بد کنی و نیک و حق داری
# Token IDs: [8333, 7910, 965, 8327, 7539, 7355, 7539, 2470, 2994]

# Candidate 4: ز من که به قهر و نیک بد کنی و‌گر
# Token IDs: [3811, 6114, 8333, 1527, 5495, 7539, 7355, 965, 8327, 7668]

# Candidate 5: وگر چه کند بر وی ، به خود هیچ می‌کنی
# Token IDs: [7655, 8031, 8309, 1043, 7659, 7, 1527, 2868, 7530, 6500]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: که چو ابر از گل و بلبل به بوی یار برخاست
# Token IDs: [8333, 8037, 269, 343, 8560, 7539, 1413, 1527, 1592, 8680, 1101]

# Candidate 2: گل خوش است چو باد بر سر آید به بوی دوست
# Token IDs: [8560, 2899, 356, 8037, 692, 1043, 4106, 255, 1527, 1592, 3391]

# Candidate 3: که سرو بر قامت و چمن به سر آمد
# Token IDs: [8333, 4159, 1043, 5399, 7539, 8000, 1527, 4106, 158]

# Candidate 4: گر به هر چه سرو روان برخاست شد
# Token IDs: [8424, 1527, 7400, 8031, 4159, 3710, 1101, 4433]

# Candidate 5: چو گل در میان بلبل به جان آید یا بوی خوش
# Token IDs: [8037, 8560, 3056, 6285, 1413, 1527, 2189, 255, 8671, 1592, 2899]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: که چون ابر برآمد به هر سو برخاست
# Token IDs: [8333, 8041, 269, 1053, 1527, 7400, 4281, 1101]

# Candidate 2: که در آن شهر ندارد خبر از این جا بود
# Token IDs: [8333, 3056, 180, 4536, 6763, 2608, 343, 670, 2178, 1564]

# Candidate 3: گر به دست تو در میان جان و سر آید
# Token IDs: [8424, 1527, 3189, 2096, 3056, 6285, 2189, 7539, 4106, 255]

# Candidate 4: چو روز از دیده در سر سودای تو برخاست
# Token IDs: [8037, 3727, 343, 3457, 3056, 4106, 4295, 2096, 1101]

# Candidate 5: که از بهر تو چون همه شب سحر برخاست
# Token IDs: [8333, 343, 1541, 2096, 8041, 7471, 4407, 4081, 1101]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: در آن همه عمر و نه به هیچ کس
# Token IDs: [3056, 180, 7471, 5041, 7539, 7091, 1527, 7530, 8215]

# Candidate 2: چون تو در میان خلق جهان و تو بر ما
# Token IDs: [8041, 2096, 3056, 6285, 2768, 2308, 7539, 2096, 1043, 5610]

# Candidate 3: که در زیر عالم به جز روی تو بر ما و گل
# Token IDs: [8333, 3056, 3973, 4900, 1527, 2243, 3765, 2096, 1043, 5610, 7539, 8560]

# Candidate 4: هر دو جهان و یکی به سر بر ما رود
# Token IDs: [7400, 3358, 2308, 7539, 8742, 1527, 4106, 1043, 5610, 3724]

# Candidate 5: هر روز که در عالم نظر نباشد
# Token IDs: [7400, 3727, 8333, 3056, 4900, 6926, 6647]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: چو گل در کمند و جان به دل دارد
# Token IDs: [8037, 8560, 3056, 8291, 7539, 2189, 1527, 3250, 2986]

# Candidate 2: گر دل ز دست دشمن چو تو در آغوش
# Token IDs: [8424, 3250, 3811, 3189, 3215, 8037, 2096, 3056, 138]

# Candidate 3: به چه سود که تو را غم از دل آید تا
# Token IDs: [1527, 8031, 4292, 8333, 2096, 3512, 5149, 343, 3250, 255, 1897]

# Candidate 4: که هر دو جهان بر من آمد از آن کس به سر نیست
# Token IDs: [8333, 7400, 3358, 2308, 1043, 6114, 158, 343, 180, 8215, 1527, 4106, 7331]

# Candidate 5: چه کنم به دل که در جهان باز کنی یا چند
# Token IDs: [8031, 8316, 1527, 3250, 8333, 3056, 2308, 724, 8327, 8671, 8013]

# !---------------------------- hidden dim = 768 , emb_dim = 300
# [phase 1: extra + Saadi] Epoch 01 | Train loss 5.4586 | Val loss 5.8412 | Val PPL 344.18
# Best model saved!
# [phase 1: extra + Saadi] Epoch 02 | Train loss 4.7510 | Val loss 5.7837 | Val PPL 324.97
# Best model saved!
# [phase 1: extra + Saadi] Epoch 03 | Train loss 4.3249 | Val loss 5.8149 | Val PPL 335.26
# Early stopping counter: 1/5
# [phase 1: extra + Saadi] Epoch 04 | Train loss 3.9597 | Val loss 5.9127 | Val PPL 369.70
# Early stopping counter: 2/5
# [phase 1: extra + Saadi] Epoch 05 | Train loss 3.6133 | Val loss 6.0539 | Val PPL 425.78
# Early stopping counter: 3/5
# [phase 1: extra + Saadi] Epoch 06 | Train loss 3.2750 | Val loss 6.1877 | Val PPL 486.70
# Early stopping counter: 4/5
# [phase 1: extra + Saadi] Epoch 07 | Train loss 2.8438 | Val loss 6.2085 | Val PPL 496.94
# Early stopping counter: 5/5
# Early stopping at epoch 7
# [phase 2: Saadi only] Epoch 01 | Train loss 5.1850 | Val loss 5.2296 | Val PPL 186.72
# Best model saved!
# [phase 2: Saadi only] Epoch 02 | Train loss 4.6961 | Val loss 5.2863 | Val PPL 197.62
# Early stopping counter: 1/5
# [phase 2: Saadi only] Epoch 03 | Train loss 4.2154 | Val loss 5.4140 | Val PPL 224.52
# Early stopping counter: 2/5
# [phase 2: Saadi only] Epoch 04 | Train loss 3.7163 | Val loss 5.5759 | Val PPL 263.99
# Early stopping counter: 3/5
# [phase 2: Saadi only] Epoch 05 | Train loss 3.2169 | Val loss 5.7540 | Val PPL 315.45
# Early stopping counter: 4/5
# [phase 2: Saadi only] Epoch 06 | Train loss 2.5842 | Val loss 5.8946 | Val PPL 363.08
# Early stopping counter: 5/5
# Early stopping at epoch 6
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase 2: Saadi only
# Best Epoch: 1
# Best Val Loss: 5.229609287614623

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: که با تو خود از من و ما در جهان
# Token IDs: [8333, 686, 2096, 2868, 343, 6114, 7539, 5610, 3056, 2308]

# Candidate 2: که در آن ره به گردن نرود
# Token IDs: [8333, 3056, 180, 3693, 1527, 8442, 6820]

# Candidate 3: به از دست او روی در قفا است
# Token IDs: [1527, 343, 3189, 614, 3765, 3056, 5468, 356]

# Candidate 4: که در هر دو کس بر وی روند
# Token IDs: [8333, 3056, 7400, 3358, 8215, 1043, 7659, 3762]

# Candidate 5: ز من به چشم خوب و روی در
# Token IDs: [3811, 6114, 1527, 7981, 2858, 7539, 3765, 3056]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: که در میان هر دو جهان با تو مهربان اوست
# Token IDs: [8333, 3056, 6285, 7400, 3358, 2308, 686, 2096, 6183, 618]

# Candidate 2: که آن را به سر من این روز جهان باشم
# Token IDs: [8333, 180, 3512, 1527, 4106, 6114, 670, 3727, 2308, 768]

# Candidate 3: تو بر همه عالم نظر باشد که من از آن
# Token IDs: [2096, 1043, 7471, 4900, 6926, 765, 8333, 6114, 343, 180]

# Candidate 4: من آن را که تو بر هر چه می‌رود ز نظر
# Token IDs: [6114, 180, 3512, 8333, 2096, 1043, 7400, 8031, 6398, 3811, 6926]

# Candidate 5: که از دل من بر دلم پیمان تو دارم
# Token IDs: [8333, 343, 3250, 6114, 1043, 3289, 7934, 2096, 2989]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: که بر من به از دست تو در دل برود
# Token IDs: [8333, 1043, 6114, 1527, 343, 3189, 2096, 3056, 3250, 1209]

# Candidate 2: که روز از آن بامداد و در خواب آید
# Token IDs: [8333, 3727, 343, 180, 800, 7539, 3056, 2794, 255]

# Candidate 3: تو را به جز آن که خبر نباشد ز او
# Token IDs: [2096, 3512, 1527, 2243, 180, 8333, 2608, 6647, 3811, 614]

# Candidate 4: که در چشم تو روز دل به پایان ماند
# Token IDs: [8333, 3056, 7981, 2096, 3727, 3250, 1527, 7701, 5636]

# Candidate 5: مگر به خواب وصل تو در سر آید
# Token IDs: [6270, 1527, 2794, 7620, 2096, 3056, 4106, 255]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: تو را‌گر به تیغ جفا کشی اگر بنوازی
# Token IDs: [2096, 3547, 1527, 2157, 2259, 8246, 644, 1513]

# Candidate 2: به دست مردی و تو خود نیز در خویش
# Token IDs: [1527, 3189, 5838, 7539, 2096, 2868, 7327, 3056, 2932]

# Candidate 3: تو از دست خویش بر وی که نیک است
# Token IDs: [2096, 343, 3189, 2932, 1043, 7659, 8333, 7355, 356]

# Candidate 4: چه جای دولت که با تو در میان آید
# Token IDs: [8031, 2220, 3408, 8333, 686, 2096, 3056, 6285, 255]

# Candidate 5: به گوش نیک رای من و بد کند
# Token IDs: [1527, 8628, 7355, 3540, 6114, 7539, 965, 8309]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: که در دل آتش به سر گل و ریحان
# Token IDs: [8333, 3056, 3250, 25, 1527, 4106, 8560, 7539, 3791]

# Candidate 2: چه کار رفت از باغ که بوی گل و چمن است
# Token IDs: [8031, 8084, 3636, 343, 777, 8333, 1592, 8560, 7539, 8000, 356]

# Candidate 3: چه باک کرد و بلبل از باغ صبا برفت
# Token IDs: [8031, 814, 8173, 7539, 1413, 343, 777, 4667, 1158]

# Candidate 4: از ناله گل و خوش برفت به چمن بستان
# Token IDs: [343, 6587, 8560, 7539, 2899, 1158, 1527, 8000, 1299]

# Candidate 5: به سرو قد و ماه از آن بوی خوش است
# Token IDs: [1527, 4159, 5423, 7539, 5649, 343, 180, 1592, 2899, 356]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: که شب به سر زلف تو در پای تست
# Token IDs: [8333, 4407, 1527, 4106, 3891, 2096, 3056, 7698, 1990]

# Candidate 2: که از وی به در هر شبی خواب و شب بر کنار دارم
# Token IDs: [8333, 343, 7659, 1527, 3056, 7400, 4418, 2794, 7539, 4407, 1043, 8300, 2989]

# Candidate 3: به از چشم بد در او هر چه که بر وی آیند
# Token IDs: [1527, 343, 7981, 965, 3056, 614, 7400, 8031, 8333, 1043, 7659, 260]

# Candidate 4: که در روز شب عمر و بامداد بازآمد
# Token IDs: [8333, 3056, 3727, 4407, 5041, 7539, 800, 727]

# Candidate 5: به چه سود کز او بر سر و جان می‌رود
# Token IDs: [1527, 8031, 4292, 8211, 614, 1043, 4106, 7539, 2189, 6398]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: که در پای تو دست و ما را به اختیار
# Token IDs: [8333, 3056, 7698, 2096, 3189, 7539, 5610, 3512, 1527, 312]

# Candidate 2: مگر که نام نیک و آدم کند یا زنگار
# Token IDs: [6270, 8333, 6593, 7355, 7539, 42, 8309, 8671, 3940]

# Candidate 3: که به کام تو در دل و ما نظر می‌کند
# Token IDs: [8333, 1527, 8117, 2096, 3056, 3250, 7539, 5610, 6926, 6494]

# Candidate 4: به هیچ کار تو دارد این ملک پادشاه
# Token IDs: [1527, 7530, 8084, 2096, 2986, 670, 6097, 7674]

# Candidate 5: به زیر پای تو در بند و دولت که درویشان
# Token IDs: [1527, 3973, 7698, 2096, 3056, 1464, 7539, 3408, 8333, 3146]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: به دست تو چون غم دارد که در نظر ماند
# Token IDs: [1527, 3189, 2096, 8041, 5149, 2986, 8333, 3056, 6926, 5636]

# Candidate 2: دل از دست یار که در جهان آید دگر
# Token IDs: [3250, 343, 3189, 8680, 8333, 3056, 2308, 255, 3423]

# Candidate 3: به کام دل عشق که دگر روز آید
# Token IDs: [1527, 8117, 3250, 4975, 8333, 3423, 3727, 255]

# Candidate 4: به سر کوی تو تا چه غم که دگر را
# Token IDs: [1527, 4106, 8370, 2096, 1897, 8031, 5149, 8333, 3423, 3512]

# Candidate 5: که ز دست عشق تو تا خود به سر آمد
# Token IDs: [8333, 3811, 3189, 4975, 2096, 1897, 2868, 1527, 4106, 158]
# !________________embdim = 300 , hidden dim = 512 , saadi hafez extra
# hafez beyts read: 3850
# hafez beyts kept: 3850
# Source: اول دفتر به نام ایزد دانا
# Source IDs: [628, 3244, 1527, 6593, 660, 3018]
# Target: صانع پروردگار حی توانا
# Target IDs: [4666, 7782, 2529, 2103]
# Base vocab: 8755
# New vocab: 8758
# Embedding shape: torch.Size([8758, 300])
# SOS ID: 8755
# EOS ID: 8756
# UNK ID: 0
# torch.Size([8758, 300])
# Source shape: torch.Size([32, 9])
# Decoder input shape: torch.Size([32, 10])
# Decoder output shape: torch.Size([32, 10])
# Device: cuda
# Vocabulary size: 8758
# Train samples: 13608
# Validation samples: 1513
# [phase 1: extra + Saadi+hafez] Epoch 01 | Train loss 5.4860 | Val loss 5.4620 | Val PPL 235.57
# Best model saved!
# [phase 1: extra + Saadi+hafez] Epoch 02 | Train loss 4.8423 | Val loss 5.3402 | Val PPL 208.56
# Best model saved!
# [phase 1: extra + Saadi+hafez] Epoch 03 | Train loss 4.4759 | Val loss 5.3422 | Val PPL 208.97
# Early stopping counter: 1/3
# [phase 1: extra + Saadi+hafez] Epoch 04 | Train loss 4.1630 | Val loss 5.4023 | Val PPL 221.91
# Early stopping counter: 2/3
# [phase 1: extra + Saadi+hafez] Epoch 05 | Train loss 3.8817 | Val loss 5.4860 | Val PPL 241.29
# Early stopping counter: 3/3
# Early stopping at epoch 5
# [phase 2: Saadi only] Epoch 01 | Train loss 5.2112 | Val loss 5.2400 | Val PPL 188.67
# Best model saved!
# [phase 2: Saadi only] Epoch 02 | Train loss 4.7948 | Val loss 5.2595 | Val PPL 192.39
# Early stopping counter: 1/3
# [phase 2: Saadi only] Epoch 03 | Train loss 4.4036 | Val loss 5.3448 | Val PPL 209.51
# Early stopping counter: 2/3
# [phase 2: Saadi only] Epoch 04 | Train loss 4.0153 | Val loss 5.4677 | Val PPL 236.92
# Early stopping counter: 3/3
# Early stopping at epoch 4
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase 2: Saadi only
# Best Epoch: 1
# Best Val Loss: 5.239989807715413

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: به یک دم از سر و ما بر زمین
# Token IDs: [1527, 8730, 3312, 343, 4106, 7539, 5610, 1043, 3909]

# Candidate 2: که بی تو خود را به جز هیچ دگر
# Token IDs: [8333, 1728, 2096, 2868, 3512, 1527, 2243, 7530, 3423]

# Candidate 3: به هر کس که چون تو باشی در میان ؟
# Token IDs: [1527, 7400, 8215, 8333, 8041, 2096, 770, 3056, 6285, 8]

# Candidate 4: به امید در جهان بر وی برند
# Token IDs: [1527, 517, 3056, 2308, 1043, 7659, 1182]

# Candidate 5: تا چه باشد از خود به هیچ باز
# Token IDs: [1897, 8031, 765, 343, 2868, 1527, 7530, 724]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: نه در میان آن است که این جا به جهان ماند
# Token IDs: [7091, 3056, 6285, 180, 356, 8333, 670, 2178, 1527, 2308, 5636]

# Candidate 2: تو به روی خوب و در جهان از او اوست
# Token IDs: [2096, 1527, 3765, 2858, 7539, 3056, 2308, 343, 614, 618]

# Candidate 3: که هر همه کس نباشد به جز این سخن
# Token IDs: [8333, 7400, 7471, 8215, 6647, 1527, 2243, 670, 4093]

# Candidate 4: اگر من او به دست تو چون در چشم اوست
# Token IDs: [644, 6114, 614, 1527, 3189, 2096, 8041, 3056, 7981, 618]

# Candidate 5: که بر همه عالم به جهان ماند و تو باشم
# Token IDs: [8333, 1043, 7471, 4900, 1527, 2308, 5636, 7539, 2096, 768]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: که در دل ما روز به خواب آید تو
# Token IDs: [8333, 3056, 3250, 5610, 3727, 1527, 2794, 255, 2096]

# Candidate 2: به هر روز که در او نظر بود
# Token IDs: [1527, 7400, 3727, 8333, 3056, 614, 6926, 1564]

# Candidate 3: نه از من به چه رفت که در میان آید
# Token IDs: [7091, 343, 6114, 1527, 8031, 3636, 8333, 3056, 6285, 255]

# Candidate 4: که ز خلق به در تو باز آید
# Token IDs: [8333, 3811, 2768, 1527, 3056, 2096, 724, 255]

# Candidate 5: که نه در آن جا از دست تو دارم جان به من
# Token IDs: [8333, 7091, 3056, 180, 2178, 343, 3189, 2096, 2989, 2189, 1527, 6114]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: به یک کار با خلق از بهر بد است
# Token IDs: [1527, 8730, 8084, 686, 2768, 343, 1541, 965, 356]

# Candidate 2: به دست از خود ، بد بر خویشتن
# Token IDs: [1527, 3189, 343, 2868, 7, 965, 1043, 2934]

# Candidate 3: که خود را با تو بی دوست نباشد
# Token IDs: [8333, 2868, 3512, 686, 2096, 1728, 3391, 6647]

# Candidate 4: به از دست درویش ، سر خویش
# Token IDs: [1527, 343, 3189, 3145, 7, 4106, 2932]

# Candidate 5: به دوزخ رسد ای برادر که بد
# Token IDs: [1527, 3387, 3603, 649, 1067, 8333, 965]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: سرو چمن که گل و لاله به لب آمد
# Token IDs: [4159, 8000, 8333, 8560, 7539, 5540, 1527, 5546, 158]

# Candidate 2: که بر خاک زلف تو چون درخت باد
# Token IDs: [8333, 1043, 2597, 3891, 2096, 8041, 3088, 692]

# Candidate 3: گل از باغ چشمه در گلستان خوش شود
# Token IDs: [8560, 343, 777, 7990, 3056, 8572, 2899, 4555]

# Candidate 4: که سرو بستان به بوستان ماند
# Token IDs: [8333, 4159, 1299, 1527, 1582, 5636]

# Candidate 5: بوی سرو خوش و گل در باغ آید
# Token IDs: [1592, 4159, 2899, 7539, 8560, 3056, 777, 255]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: که روز به شب و صبح از خواب برآید
# Token IDs: [8333, 3727, 1527, 4407, 7539, 4670, 343, 2794, 1062]

# Candidate 2: به شب آن روز که با تو نه خواب و بیدار است
# Token IDs: [1527, 4407, 180, 3727, 8333, 686, 2096, 7091, 2794, 7539, 1776, 356]

# Candidate 3: تا قیامت به بامداد آید از جهان
# Token IDs: [1897, 5509, 1527, 800, 255, 343, 2308]

# Candidate 4: گر چه در میان او بود و آن جا از لب دارد
# Token IDs: [8424, 8031, 3056, 6285, 614, 1564, 7539, 180, 2178, 343, 5546, 2986]

# Candidate 5: به خواب از شب و روز سحر در آغوش
# Token IDs: [1527, 2794, 343, 4407, 7539, 3727, 4081, 3056, 138]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: که با تو در همه عالم چه کنند ؟
# Token IDs: [8333, 686, 2096, 3056, 7471, 4900, 8031, 8318, 8]

# Candidate 2: که ما را از تو به جز جهان باز ماند
# Token IDs: [8333, 5610, 3512, 343, 2096, 1527, 2243, 2308, 724, 5636]

# Candidate 3: در سرای ملک دولت و دیوان و تخت
# Token IDs: [3056, 4125, 6097, 3408, 7539, 3478, 7539, 1947]

# Candidate 4: به دولت خدای را که او بر زمین ماند
# Token IDs: [1527, 3408, 2635, 3512, 8333, 614, 1043, 3909, 5636]

# Candidate 5: به سر و ما از تو ملک محمد
# Token IDs: [1527, 4106, 7539, 5610, 343, 2096, 6097, 5745]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: تا به سر آید که چون در پی آمد و غم
# Token IDs: [1897, 1527, 4106, 255, 8333, 8041, 3056, 7876, 158, 7539, 5149]

# Candidate 2: به که پای تو بر سر کوی دوست
# Token IDs: [1527, 8333, 7698, 2096, 1043, 4106, 8370, 3391]

# Candidate 3: گر چه آید دل به هر شب که در سر نرود
# Token IDs: [8424, 8031, 255, 3250, 1527, 7400, 4407, 8333, 3056, 4106, 6820]

# Candidate 4: به امید آن که در همه عالم نرود
# Token IDs: [1527, 517, 180, 8333, 3056, 7471, 4900, 6820]

# Candidate 5: به هیچ عالم که در جهان نباشد
# Token IDs: [1527, 7530, 4900, 8333, 3056, 2308, 6647]
# !________________________emb dim = 300 hidden dim = 512 hafez extra saadi molavi
# [phase 1: extra + Saadi+hafez+molavi] Epoch 01 | Train loss 5.4506 | Val loss 5.6301 | Val PPL 278.69
# Best model saved!
# [phase 1: extra + Saadi+hafez+molavi] Epoch 02 | Train loss 4.8300 | Val loss 5.5623 | Val PPL 260.41
# Best model saved!
# [phase 1: extra + Saadi+hafez+molavi] Epoch 03 | Train loss 4.4765 | Val loss 5.5818 | Val PPL 265.55
# Early stopping counter: 1/3
# [phase 1: extra + Saadi+hafez+molavi] Epoch 04 | Train loss 4.1742 | Val loss 5.6418 | Val PPL 281.97
# Early stopping counter: 2/3
# [phase 1: extra + Saadi+hafez+molavi] Epoch 05 | Train loss 3.8985 | Val loss 5.7014 | Val PPL 299.29
# Early stopping counter: 3/3
# Early stopping at epoch 5
# [phase 2: Saadi only] Epoch 01 | Train loss 5.2129 | Val loss 5.2255 | Val PPL 185.96
# Best model saved!
# [phase 2: Saadi only] Epoch 02 | Train loss 4.7826 | Val loss 5.2486 | Val PPL 190.29
# Early stopping counter: 1/3
# [phase 2: Saadi only] Epoch 03 | Train loss 4.3842 | Val loss 5.3252 | Val PPL 205.45
# Early stopping counter: 2/3
# [phase 2: Saadi only] Epoch 04 | Train loss 3.9956 | Val loss 5.4574 | Val PPL 234.48
# Early stopping counter: 3/3
# Early stopping at epoch 4
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase 2: Saadi only
# Best Epoch: 1
# Best Val Loss: 5.225540464473185

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: تا قیامت کند به هیچ
# Token IDs: [1897, 5509, 8309, 1527, 7530]

# Candidate 2: به هر دم کز او ره در عالم و بس
# Token IDs: [1527, 7400, 3312, 8211, 614, 3693, 3056, 4900, 7539, 1292]

# Candidate 3: که در بند خلق باشد و به دست
# Token IDs: [8333, 3056, 1464, 2768, 765, 7539, 1527, 3189]

# Candidate 4: که سلطان ز مردم نهان نیست
# Token IDs: [8333, 4236, 3811, 5824, 7107, 7331]

# Candidate 5: به خود از او در جهان چون تو است
# Token IDs: [1527, 2868, 343, 614, 3056, 2308, 8041, 2096, 356]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: به هر کسی که تو بر وی همه عمر اوست
# Token IDs: [1527, 7400, 8226, 8333, 2096, 1043, 7659, 7471, 5041, 618]

# Candidate 2: که به چشم و روی تو در این صورت اوست
# Token IDs: [8333, 1527, 7981, 7539, 3765, 2096, 3056, 670, 4731, 618]

# Candidate 3: که در او همه کس از این سخن و بس اوست
# Token IDs: [8333, 3056, 614, 7471, 8215, 343, 670, 4093, 7539, 1292, 618]

# Candidate 4: گر چه سرو و روان بر تو هم باشم
# Token IDs: [8424, 8031, 4159, 7539, 3710, 1043, 2096, 7446, 768]

# Candidate 5: به هر چه که در آیینه نباشد این همه اوست دوست
# Token IDs: [1527, 7400, 8031, 8333, 3056, 264, 6647, 670, 7471, 618, 3391]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: که من از دست تو بر سر دل ما دارد
# Token IDs: [8333, 6114, 343, 3189, 2096, 1043, 4106, 3250, 5610, 2986]

# Candidate 2: که دیده به هر شب و روز از آن نباشد
# Token IDs: [8333, 3457, 1527, 7400, 4407, 7539, 3727, 343, 180, 6647]

# Candidate 3: گر نه چه باشد که من بی تو داری
# Token IDs: [8424, 7091, 8031, 765, 8333, 6114, 1728, 2096, 2994]

# Candidate 4: چه باک است که روز هجران تو بود
# Token IDs: [8031, 814, 356, 8333, 3727, 7393, 2096, 1564]

# Candidate 5: که در همه شب سحر از روز تو برخاست
# Token IDs: [8333, 3056, 7471, 4407, 4081, 343, 3727, 2096, 1101]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: که این قدر از من و تو بد است ، نه خوی
# Token IDs: [8333, 670, 5427, 343, 6114, 7539, 2096, 965, 356, 7, 7091, 2929]

# Candidate 2: به حق نیک بد ، ای خداوند خویش
# Token IDs: [1527, 2470, 7355, 965, 7, 649, 2627, 2932]

# Candidate 3: که خود را در جهان چون تو داری
# Token IDs: [8333, 2868, 3512, 3056, 2308, 8041, 2096, 2994]

# Candidate 4: که بد نیک داری و بد از من
# Token IDs: [8333, 965, 7355, 2994, 7539, 965, 343, 6114]

# Candidate 5: که‌گر او به قهر بد داری تو
# Token IDs: [8342, 614, 1527, 5495, 965, 2994, 2096]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: که سرو بستان و خوش شد از آب زلف
# Token IDs: [8333, 4159, 1299, 7539, 2899, 4433, 343, 10, 3891]

# Candidate 2: که خوش است از بوی تو در گلستان و گل
# Token IDs: [8333, 2899, 356, 343, 1592, 2096, 3056, 8572, 7539, 8560]

# Candidate 3: که سرو بر آب و لاله چون موی
# Token IDs: [8333, 4159, 1043, 10, 7539, 5540, 8041, 6234]

# Candidate 4: ز باغ چمن گل و بالای تو برخاست
# Token IDs: [3811, 777, 8000, 8560, 7539, 791, 2096, 1101]

# Candidate 5: به هر سرو که در چمن آید چو ماه
# Token IDs: [1527, 7400, 4159, 8333, 3056, 8000, 255, 8037, 5649]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: به جز خواب از دل و روز سحر برخاست
# Token IDs: [1527, 2243, 2794, 343, 3250, 7539, 3727, 4081, 1101]

# Candidate 2: گر چه سود است و روز از آن جا به شب ماند
# Token IDs: [8424, 8031, 4292, 356, 7539, 3727, 343, 180, 2178, 1527, 4407, 5636]

# Candidate 3: که روز شب و صبح به زیر دریا ماند
# Token IDs: [8333, 3727, 4407, 7539, 4670, 1527, 3973, 3165, 5636]

# Candidate 4: به خواب از آن شب و روز در خیال تو
# Token IDs: [1527, 2794, 343, 180, 4407, 7539, 3727, 3056, 2944, 2096]

# Candidate 5: که شب روز در خم دام و دامن
# Token IDs: [8333, 4407, 3727, 3056, 2779, 3006, 7539, 3009]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: تو را هر چه در عالم و آن معنی ماند
# Token IDs: [2096, 3512, 7400, 8031, 3056, 4900, 7539, 180, 6025, 5636]

# Candidate 2: نه هر چه به عالم که در آن معنی ماند
# Token IDs: [7091, 7400, 8031, 1527, 4900, 8333, 3056, 180, 6025, 5636]

# Candidate 3: به زیر روی دوست ، در او هیچ نبود
# Token IDs: [1527, 3973, 3765, 3391, 7, 3056, 614, 7530, 6679]

# Candidate 4: که در عالم همه عمر به حسن و ماه
# Token IDs: [8333, 3056, 4900, 7471, 5041, 1527, 2445, 7539, 5649]

# Candidate 5: در میان خلق و نام ما نباشد
# Token IDs: [3056, 6285, 2768, 7539, 6593, 5610, 6647]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: ز دست دوست و دل از سر کوی تو باشم
# Token IDs: [3811, 3189, 3391, 7539, 3250, 343, 4106, 8370, 2096, 768]

# Candidate 2: به هر که در جهان راه شود
# Token IDs: [1527, 7400, 8333, 3056, 2308, 3534, 4555]

# Candidate 3: گر به سر دل خویش باشد بر آستان
# Token IDs: [8424, 1527, 4106, 3250, 2932, 765, 1043, 100]

# Candidate 4: نه از هر طرف که در او بود و ما بر سر خویش
# Token IDs: [7091, 343, 7400, 4806, 8333, 3056, 614, 1564, 7539, 5610, 1043, 4106, 2932]

# Candidate 5: مگر آن‌که به روی تو از وی نظر
# Token IDs: [6270, 201, 1527, 3765, 2096, 343, 7659, 6926]
#*__________________emb dim 300 , hidden dim 768 hafez saddi , molavi extra
# [phase 1: extra + Saadi+hafez+molavi] Epoch 01 | Train loss 5.4074 | Val loss 5.6262 | Val PPL 277.59
# Best model saved!
# [phase 1: extra + Saadi+hafez+molavi] Epoch 02 | Train loss 4.7389 | Val loss 5.5991 | Val PPL 270.18
# Best model saved!
# [phase 1: extra + Saadi+hafez+molavi] Epoch 03 | Train loss 4.3271 | Val loss 5.6660 | Val PPL 288.88
# Early stopping counter: 1/3
# [phase 1: extra + Saadi+hafez+molavi] Epoch 04 | Train loss 3.9656 | Val loss 5.7684 | Val PPL 320.03
# Early stopping counter: 2/3
# [phase 1: extra + Saadi+hafez+molavi] Epoch 05 | Train loss 3.6230 | Val loss 5.9159 | Val PPL 370.87
# Early stopping counter: 3/3
# Early stopping at epoch 5
# [phase 2: Saadi only] Epoch 01 | Train loss 5.1248 | Val loss 5.2054 | Val PPL 182.26
# Best model saved!
# [phase 2: Saadi only] Epoch 02 | Train loss 4.5964 | Val loss 5.2597 | Val PPL 192.43
# Early stopping counter: 1/3
# [phase 2: Saadi only] Epoch 03 | Train loss 4.0707 | Val loss 5.4104 | Val PPL 223.72
# Early stopping counter: 2/3
# [phase 2: Saadi only] Epoch 04 | Train loss 3.5392 | Val loss 5.6005 | Val PPL 270.55
# Early stopping counter: 3/3
# Early stopping at epoch 4
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase 2: Saadi only
# Best Epoch: 1
# Best Val Loss: 5.205427971224467

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: که در عالم به هیچ آید و دیگر
# Token IDs: [8333, 3056, 4900, 1527, 7530, 255, 7539, 3489]

# Candidate 2: که در هر دو عالم به یک جو و شر
# Token IDs: [8333, 3056, 7400, 3358, 4900, 1527, 8730, 2328, 7539, 4442]

# Candidate 3: بر سر و رحمت به دست از او باشد
# Token IDs: [1043, 4106, 7539, 3562, 1527, 3189, 343, 614, 765]

# Candidate 4: که بر آتش به دندان چو گوی
# Token IDs: [8333, 1043, 25, 1527, 3327, 8037, 8643]

# Candidate 5: که بر آستان او در پای تو
# Token IDs: [8333, 1043, 100, 614, 3056, 7698, 2096]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: تو در بند او کز هر چه بر کنار می‌گذرد
# Token IDs: [2096, 3056, 1464, 614, 8211, 7400, 8031, 1043, 8300, 6507]

# Candidate 2: که او در تو باشد بر آن چشم که یک دم اوست
# Token IDs: [8333, 614, 3056, 2096, 765, 1043, 180, 7981, 8333, 8730, 3312, 618]

# Candidate 3: که از او بر سر می‌رود و ز یاد دشمن اوست
# Token IDs: [8333, 343, 614, 1043, 4106, 6398, 7539, 3811, 8675, 3215, 618]

# Candidate 4: من آن است که سعدی به از دوست بر او می‌رود
# Token IDs: [6114, 180, 356, 8333, 4204, 1527, 343, 3391, 1043, 614, 6398]

# Candidate 5: که یاد او بود بر دل خلق و دیگر اوست
# Token IDs: [8333, 8675, 614, 1564, 1043, 3250, 2768, 7539, 3489, 618]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: نه چون تو در آتش دلم به سر زلف است
# Token IDs: [7091, 8041, 2096, 3056, 25, 3289, 1527, 4106, 3891, 356]

# Candidate 2: و‌گر بر سر آید به خواب و صبح در جهان من
# Token IDs: [7668, 1043, 4106, 255, 1527, 2794, 7539, 4670, 3056, 2308, 6114]

# Candidate 3: تو از دیده من آن کز این روز و شب در ضمیر
# Token IDs: [2096, 343, 3457, 6114, 180, 8211, 670, 3727, 7539, 4407, 3056, 4763]

# Candidate 4: که تو در چشم من به شب و روز جهان
# Token IDs: [8333, 2096, 3056, 7981, 6114, 1527, 4407, 7539, 3727, 2308]

# Candidate 5: نه کز بهر تو شب و روز از وی می‌رود
# Token IDs: [7091, 8211, 1541, 2096, 4407, 7539, 3727, 343, 7659, 6398]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: به دست حق خود از خدای نباشد
# Token IDs: [1527, 3189, 2470, 2868, 343, 2635, 6647]

# Candidate 2: نه مردی به نعمت کرم کن و نیک
# Token IDs: [7091, 5838, 1527, 6947, 8196, 8299, 7539, 7355]

# Candidate 3: وگر زهر بد از بهر حق چه کار ؟
# Token IDs: [7655, 3945, 965, 343, 1541, 2470, 8031, 8084, 8]

# Candidate 4: چه داند که در عالم به نیکی و مال ؟
# Token IDs: [8031, 3024, 8333, 3056, 4900, 1527, 7376, 7539, 5628, 8]

# Candidate 5: وگر خود در این سایه از بهر خدا
# Token IDs: [7655, 2868, 3056, 670, 4039, 343, 1541, 2624]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: چون صبح سرو در دهان چمن است این بوی
# Token IDs: [8041, 4670, 4159, 3056, 3333, 8000, 356, 670, 1592]

# Candidate 2: کز عشق تو بر سر آن گل که سرو روان شد
# Token IDs: [8211, 4975, 2096, 1043, 4106, 180, 8560, 8333, 4159, 3710, 4433]

# Candidate 3: کز گل و چمن صبح خوش می‌گذرد برخاست
# Token IDs: [8211, 8560, 7539, 8000, 4670, 2899, 6507, 1101]

# Candidate 4: یا بلبل خوش و بوی گل است از دهان او
# Token IDs: [8671, 1413, 2899, 7539, 1592, 8560, 356, 343, 3333, 614]

# Candidate 5: که بلبل خوش است این سرو و لب در کنار
# Token IDs: [8333, 1413, 2899, 356, 670, 4159, 7539, 5546, 3056, 8300]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: گر چه می‌خواهی که روز در جهان بود
# Token IDs: [8424, 8031, 6366, 8333, 3727, 3056, 2308, 1564]

# Candidate 2: تا چه شب از دیده روز به یک دم چو در آغوش
# Token IDs: [1897, 8031, 4407, 343, 3457, 3727, 1527, 8730, 3312, 8037, 3056, 138]

# Candidate 3: که خواب خوش است تا سحر در آغوش تو بود
# Token IDs: [8333, 2794, 2899, 356, 1897, 4081, 3056, 138, 2096, 1564]

# Candidate 4: که روز به سحر از آن شب و صبح در این دیار
# Token IDs: [8333, 3727, 1527, 4081, 343, 180, 4407, 7539, 4670, 3056, 670, 3436]

# Candidate 5: کز این روز به شب برآمد که در آغوش تو داری
# Token IDs: [8211, 670, 3727, 1527, 4407, 1053, 8333, 3056, 138, 2096, 2994]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: تا هیچ کس کند که نام بد و ملک نیک بود
# Token IDs: [1897, 7530, 8215, 8309, 8333, 6593, 965, 7539, 6097, 7355, 1564]

# Candidate 2: تا قیامت در عالم و همه عالم می‌رود
# Token IDs: [1897, 5509, 3056, 4900, 7539, 7471, 4900, 6398]

# Candidate 3: یا مگر در بند او چون تو فرزند درویشان
# Token IDs: [8671, 6270, 3056, 1464, 614, 8041, 2096, 5258, 3146]

# Candidate 4: یا به رحمت و بنده این کرم که بر او می‌گذرد
# Token IDs: [8671, 1527, 3562, 7539, 1470, 670, 8196, 8333, 1043, 614, 6507]

# Candidate 5: از ملک و فضل خدا بر آستان تو باد
# Token IDs: [343, 6097, 7539, 5346, 2624, 1043, 100, 2096, 692]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: ز غم دل عشق و جان است که در پای تو ماند
# Token IDs: [3811, 5149, 3250, 4975, 7539, 2189, 356, 8333, 3056, 7698, 2096, 5636]

# Candidate 2: نه آن جا که باشد به سر جان بر اوفتد
# Token IDs: [7091, 180, 2178, 8333, 765, 1527, 4106, 2189, 1043, 624]

# Candidate 3: اگر تو بر آستان آید که چه دانی ز دوست
# Token IDs: [644, 2096, 1043, 100, 255, 8333, 8031, 3038, 3811, 3391]

# Candidate 4: نه بر سنگ دل مسکین به یغما برآید
# Token IDs: [7091, 1043, 4260, 3250, 5909, 1527, 8713, 1062]

# Candidate 5: که این قدر نیست الا به جز آن کس
# Token IDs: [8333, 670, 5427, 7331, 472, 1527, 2243, 180, 8215]
# ! emb dim 300 saadi hafez extra hidden 768
# [phase 1: extra + Saadi+hafez] Epoch 01 | Train loss 5.4442 | Val loss 5.4411 | Val PPL 230.70
# Best model saved!
# [phase 1: extra + Saadi+hafez] Epoch 02 | Train loss 4.7513 | Val loss 5.3314 | Val PPL 206.73
# Best model saved!
# [phase 1: extra + Saadi+hafez] Epoch 03 | Train loss 4.3310 | Val loss 5.3579 | Val PPL 212.27
# Early stopping counter: 1/3
# [phase 1: extra + Saadi+hafez] Epoch 04 | Train loss 3.9566 | Val loss 5.4344 | Val PPL 229.17
# Early stopping counter: 2/3
# [phase 1: extra + Saadi+hafez] Epoch 05 | Train loss 3.6051 | Val loss 5.6151 | Val PPL 274.55
# Early stopping counter: 3/3
# Early stopping at epoch 5
# [phase 2: Saadi only] Epoch 01 | Train loss 5.1298 | Val loss 5.2399 | Val PPL 188.64
# Best model saved!
# [phase 2: Saadi only] Epoch 02 | Train loss 4.6118 | Val loss 5.2849 | Val PPL 197.32
# Early stopping counter: 1/3
# [phase 2: Saadi only] Epoch 03 | Train loss 4.0968 | Val loss 5.4059 | Val PPL 222.71
# Early stopping counter: 2/3
# [phase 2: Saadi only] Epoch 04 | Train loss 3.5700 | Val loss 5.5959 | Val PPL 269.31
# Early stopping counter: 3/3
# Early stopping at epoch 4
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase 2: Saadi only
# Best Epoch: 1
# Best Val Loss: 5.239858631997998

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: که هر جا دو را در خانه اوست
# Token IDs: [8333, 7400, 2178, 3358, 3512, 3056, 2593, 618]

# Candidate 2: که بر آتش آید به گوش
# Token IDs: [8333, 1043, 25, 255, 1527, 8628]

# Candidate 3: در سایه تو چون سرو بستانی
# Token IDs: [3056, 4039, 2096, 8041, 4159, 1303]

# Candidate 4: که در رقص و آتش چو باران برآید
# Token IDs: [8333, 3056, 3663, 7539, 25, 8037, 706, 1062]

# Candidate 5: که در این عالم به نیکی و کرم
# Token IDs: [8333, 3056, 670, 4900, 1527, 7376, 7539, 8196]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: به یک کس که تو داری و‌گر نه من نکوست دوست
# Token IDs: [1527, 8730, 8215, 8333, 2096, 2994, 7668, 7091, 6114, 7214, 3391]

# Candidate 2: که در بند او از سر و پای خود باشم
# Token IDs: [8333, 3056, 1464, 614, 343, 4106, 7539, 7698, 2868, 768]

# Candidate 3: که روی تو در هر دو جهان اوست دوست
# Token IDs: [8333, 3765, 2096, 3056, 7400, 3358, 2308, 618, 3391]

# Candidate 4: که آن باد و در این بحر است بر وی نکوست
# Token IDs: [8333, 180, 692, 7539, 3056, 670, 895, 356, 1043, 7659, 7214]

# Candidate 5: که از او کس جهان در وی اوست و دوست
# Token IDs: [8333, 343, 614, 8215, 2308, 3056, 7659, 618, 7539, 3391]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: تو بر من چه کنم که روز محشر برآید
# Token IDs: [2096, 1043, 6114, 8031, 8316, 8333, 3727, 5737, 1062]

# Candidate 2: که روز به شب و لاله از دست برآید
# Token IDs: [8333, 3727, 1527, 4407, 7539, 5540, 343, 3189, 1062]

# Candidate 3: که شب از روز به پایان نرود
# Token IDs: [8333, 4407, 343, 3727, 1527, 7701, 6820]

# Candidate 4: که شب روز قیامت همی آید به خواب
# Token IDs: [8333, 4407, 3727, 5509, 7482, 255, 1527, 2794]

# Candidate 5: من خود نیز در آن روز که تو را دیده بر او
# Token IDs: [6114, 2868, 7327, 3056, 180, 3727, 8333, 2096, 3512, 3457, 1043, 614]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: وگر بد باشد به روی خوب و منی
# Token IDs: [7655, 965, 765, 1527, 3765, 2858, 7539, 6166]

# Candidate 2: به مردی و خداوند رای تست
# Token IDs: [1527, 5838, 7539, 2627, 3540, 1990]

# Candidate 3: و‌گر خود نیز بد را از خدای باشد
# Token IDs: [7668, 2868, 7327, 965, 3512, 343, 2635, 765]

# Candidate 4: و‌گر نه شکر و مردی که در ملک ماند
# Token IDs: [7668, 7091, 4580, 7539, 5838, 8333, 3056, 6097, 5636]

# Candidate 5: تو را که در پای مردان کشی و رای
# Token IDs: [2096, 3512, 8333, 3056, 7698, 5821, 8246, 7539, 3540]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: چه دانی که سرو بالای زیبا شد
# Token IDs: [8031, 3038, 8333, 4159, 791, 3966, 4433]

# Candidate 2: که مرغ گلستان و بهار برخاست
# Token IDs: [8333, 5843, 8572, 7539, 1529, 1101]

# Candidate 3: که بوی خوش مرغ در بوستان آید
# Token IDs: [8333, 1592, 2899, 5843, 3056, 1582, 255]

# Candidate 4: مگر سرو بالای تو بر قامت و بناگوش
# Token IDs: [6270, 4159, 791, 2096, 1043, 5399, 7539, 1462]

# Candidate 5: چو بوی خوش بود یا گلستان برخاست
# Token IDs: [8037, 1592, 2899, 1564, 8671, 8572, 1101]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: که آن روز به شب از عمر در او بازآمد
# Token IDs: [8333, 180, 3727, 1527, 4407, 343, 5041, 3056, 614, 727]

# Candidate 2: چو برق شد در روز صبح برآید
# Token IDs: [8037, 1168, 4433, 3056, 3727, 4670, 1062]

# Candidate 3: که شب تا قیامت به سحر می‌آید
# Token IDs: [8333, 4407, 1897, 5509, 1527, 4081, 6325]

# Candidate 4: گر چه سود که شب بامداد برخاست
# Token IDs: [8424, 8031, 4292, 8333, 4407, 800, 1101]

# Candidate 5: که از آن همه روز برآید چه غم آید
# Token IDs: [8333, 343, 180, 7471, 3727, 1062, 8031, 5149, 255]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: وین همه عالم ندارد و ما نیز
# Token IDs: [7662, 7471, 4900, 6763, 7539, 5610, 7327]

# Candidate 2: گر تو در بند و هوای تو نه یا هم
# Token IDs: [8424, 2096, 3056, 1464, 7539, 7509, 2096, 7091, 8671, 7446]

# Candidate 3: یا رب که تو گویی و بد به رای ماند
# Token IDs: [8671, 3548, 8333, 2096, 8654, 7539, 965, 1527, 3540, 5636]

# Candidate 4: که از تو در خانه و معنی به جای خدای
# Token IDs: [8333, 343, 2096, 3056, 2593, 7539, 6025, 1527, 2220, 2635]

# Candidate 5: وین همه معنی که تو در جهان می‌رود
# Token IDs: [7662, 7471, 6025, 8333, 2096, 3056, 2308, 6398]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: به زیر پای تو تا چه می‌خواهی ؟
# Token IDs: [1527, 3973, 7698, 2096, 1897, 8031, 6366, 8]

# Candidate 2: که در خانه دوستان نباشد
# Token IDs: [8333, 3056, 2593, 3392, 6647]

# Candidate 3: به امید دوست که باز بگذرد چو گوی
# Token IDs: [1527, 517, 3391, 8333, 724, 1664, 8037, 8643]

# Candidate 4: مگر اندر همه عالم که به شوخی می‌رود
# Token IDs: [6270, 559, 7471, 4900, 8333, 1527, 4553, 6398]

# Candidate 5: هنوز را ز سر سودای تو نباشد
# Token IDs: [7498, 3512, 3811, 4106, 4295, 2096, 6647]

# * three phase good poet 768 300
# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: به چشم تو خود در این دو عالم
# Token IDs: [1527, 7981, 2096, 2868, 3056, 670, 3358, 4900]

# Candidate 2: که دیگر بماند به دست شاه
# Token IDs: [8333, 3489, 1437, 1527, 3189, 4391]

# Candidate 3: به دنیا و آخرت بر وی
# Token IDs: [1527, 3329, 7539, 39, 1043, 7659]

# Candidate 4: که بر وی کنند از کبر و کرم
# Token IDs: [8333, 1043, 7659, 8318, 343, 8140, 7539, 8196]

# Candidate 5: ز مردم به نیکی برند
# Token IDs: [3811, 5824, 1527, 7376, 1182]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: که از وی می‌رود به هر جا در جهان اوست
# Token IDs: [8333, 343, 7659, 6398, 1527, 7400, 2178, 3056, 2308, 618]

# Candidate 2: که من از این هر دو جهان در وی اوست
# Token IDs: [8333, 6114, 343, 670, 7400, 3358, 2308, 3056, 7659, 618]

# Candidate 3: به یاد دوست بر این جای که در او نکوست
# Token IDs: [1527, 8675, 3391, 1043, 670, 2220, 8333, 3056, 614, 7214]

# Candidate 4: که هر چه در او بود و از جهان اوست دوست
# Token IDs: [8333, 7400, 8031, 3056, 614, 1564, 7539, 343, 2308, 618, 3391]

# Candidate 5: به یاد دوست ز دشمن جفا و جان اوست
# Token IDs: [1527, 8675, 3391, 3811, 3215, 2259, 7539, 2189, 618]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: که شب و روز از این راه به خواب می‌رود
# Token IDs: [8333, 4407, 7539, 3727, 343, 670, 3534, 1527, 2794, 6398]

# Candidate 2: که در روز وصل تو روزی شبی بود
# Token IDs: [8333, 3056, 3727, 7620, 2096, 3746, 4418, 1564]

# Candidate 3: که به یک روز از او تا شب در کنار من
# Token IDs: [8333, 1527, 8730, 3727, 343, 614, 1897, 4407, 3056, 8300, 6114]

# Candidate 4: که در چشم تو شب از خواب و روز آید
# Token IDs: [8333, 3056, 7981, 2096, 4407, 343, 2794, 7539, 3727, 255]

# Candidate 5: که به دست هجر تو چه کنم روز وصال
# Token IDs: [8333, 1527, 3189, 7392, 2096, 8031, 8316, 3727, 7611]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: مرا خود چه دانی از من که کار دارد ؟
# Token IDs: [5798, 2868, 8031, 3038, 343, 6114, 8333, 8084, 2986, 8]

# Candidate 2: نه آن است که نیک باشد ، به نیکی برند
# Token IDs: [7091, 180, 356, 8333, 7355, 765, 7, 1527, 7376, 1182]

# Candidate 3: ز دنیا و ملک نیک نیکو بود
# Token IDs: [3811, 3329, 7539, 6097, 7355, 7371, 1564]

# Candidate 4: به نیکی نشاید که بد با وی مکن
# Token IDs: [1527, 7376, 6869, 8333, 965, 686, 7659, 6262]

# Candidate 5: به تیغ غمزه دل و دست از تو
# Token IDs: [1527, 2157, 5157, 3250, 7539, 3189, 343, 2096]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: از آن زلف که در چمن سروی چه دانی
# Token IDs: [343, 180, 3891, 8333, 3056, 8000, 4174, 8031, 3038]

# Candidate 2: که در چمن بوستان بستان به بوی خوش شد
# Token IDs: [8333, 3056, 8000, 1582, 1299, 1527, 1592, 2899, 4433]

# Candidate 3: به بوی گل چو مرغ از ناله من برخاست
# Token IDs: [1527, 1592, 8560, 8037, 5843, 343, 6587, 6114, 1101]

# Candidate 4: گر دل به جان شیرین آمد ز دست رفت
# Token IDs: [8424, 3250, 1527, 2189, 4635, 158, 3811, 3189, 3636]

# Candidate 5: ز بوی چمن خوش که بلبل گل و لاله شد
# Token IDs: [3811, 1592, 8000, 2899, 8333, 1413, 8560, 7539, 5540, 4433]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: که روز از شب عمر به پایان روند
# Token IDs: [8333, 3727, 343, 4407, 5041, 1527, 7701, 3762]

# Candidate 2: چو شمع در ایام او ره شب به پایان نرود
# Token IDs: [8037, 4502, 3056, 652, 614, 3693, 4407, 1527, 7701, 6820]

# Candidate 3: به وقت سحر که روز شب و سال نباشد
# Token IDs: [1527, 7638, 4081, 8333, 3727, 4407, 7539, 4021, 6647]

# Candidate 4: که روز شب از عمر در جهان می‌رود
# Token IDs: [8333, 3727, 4407, 343, 5041, 3056, 2308, 6398]

# Candidate 5: گر به یک روز از این جا که جهان گردد
# Token IDs: [8424, 1527, 8730, 3727, 343, 670, 2178, 8333, 2308, 8439]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: کس را تو از ما جهان و بد داری
# Token IDs: [8215, 3512, 2096, 343, 5610, 2308, 7539, 965, 2994]

# Candidate 2: تو را از همه عالم به هیچ عقبی
# Token IDs: [2096, 3512, 343, 7471, 4900, 1527, 7530, 5007]

# Candidate 3: صورت و معنی از روی نیکو و محمد
# Token IDs: [4731, 7539, 6025, 343, 3765, 7371, 7539, 5745]

# Candidate 4: در میان دو جهان صورت تو نباشد
# Token IDs: [3056, 6285, 3358, 2308, 4731, 2096, 6647]

# Candidate 5: که نه هر جا این عالم و نام تو داری
# Token IDs: [8333, 7091, 7400, 2178, 670, 4900, 7539, 6593, 2096, 2994]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: چو بر کنار آید ز دست دوستان
# Token IDs: [8037, 1043, 8300, 255, 3811, 3189, 3392]

# Candidate 2: که چون تو سر بر وی رود بار غم دارد
# Token IDs: [8333, 8041, 2096, 4106, 1043, 7659, 3724, 705, 5149, 2986]

# Candidate 3: نه عجب است که خون دارد و هم هزار بار
# Token IDs: [7091, 4919, 356, 8333, 2920, 2986, 7539, 7446, 7416, 705]


# Candidate 5: که چون تیر وصل تو هم در نظر نرود
# Token IDs: [8333, 8041, 2144, 7620, 2096, 7446, 3056, 6926, 6820]
# ! same hypr