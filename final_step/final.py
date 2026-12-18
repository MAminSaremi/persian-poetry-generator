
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
HAFEZ_DATA = Path(__file__).with_name('hafez_train.txt')
MOLAVI_DATA = Path(__file__).with_name('molavi_train.txt')
ALL_DATA = Path(__file__).with_name('poems_train.txt')

SEQ_LEN = 25
BATCH_SIZE = 32
EMBED_DIM = 300
HIDDEN_DIM = 768

EPOCHS = 100

LEARNING_RATE = 0.0003
PATIENCE = 3

MIN_FREQ = 2


DROPOUT = 0.1
WEIGHT_DECAY = 0.01


TRANSFORMER_LAYERS = 1
TRANSFORMER_HEADS = 4
TRANSFORMER_FF_DIM = HIDDEN_DIM * 2
TRANSFORMER_DROPOUT = 0.2


DEC_LAYERS = 2
DEC_HEADS = 4
DEC_FF_DIM = HIDDEN_DIM * 2
DEC_DROPOUT = 0.2
MAX_TGT_LEN = 18        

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
# 5. BiLSTM + TRANSFORMER ENCODER, TRANSFORMER DECODER
# =====================================================

# NEW: Luong (general) attention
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

        # (B, T, S)
        scores = torch.bmm(
            decoder_output,
            keys.transpose(1, 2)
        )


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

class TransformerSeq2Seq(nn.Module):


    def __init__(self, embedding_layer, hidden_dim, vocab_size, dropout=DROPOUT):
        super().__init__()

        emb_dim = embedding_layer.embedding_dim

        self.embedding = embedding_layer
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.embed_dropout = nn.Dropout(dropout)
        self.input_vector_attention = InputVectorAttention(
            emb_dim, hidden_dim
            )
        self.input_context_proj = nn.Linear(
            emb_dim, hidden_dim
        )

        # ---------------- Encoder ----------------
        self.encoder = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim // 2,
            batch_first=True,
            bidirectional=True
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=TRANSFORMER_HEADS,
            dim_feedforward=TRANSFORMER_FF_DIM,
            dropout=TRANSFORMER_DROPOUT,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=TRANSFORMER_LAYERS,
            norm=nn.LayerNorm(hidden_dim),
            enable_nested_tensor=False
        )

        # ---------------- Decoder ----------------
        # word vectors (300) -> model width (768) + learned positions
        self.decoder_input_proj = nn.Linear(emb_dim, hidden_dim)
        self.position_embedding = nn.Embedding(MAX_TGT_LEN, hidden_dim)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=DEC_HEADS,
            dim_feedforward=DEC_FF_DIM,
            dropout=DEC_DROPOUT,
            batch_first=True,
            norm_first=True
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=DEC_LAYERS,
            norm=nn.LayerNorm(hidden_dim)
        )

        self.hidden_to_vocab = nn.Linear(hidden_dim, vocab_size)

    def encode(self, source, source_lengths):
        source_mask = (source != pad_id)          # True = real token

        source_embedded = self.embed_dropout(self.embedding(source))
        packed = pack_padded_sequence(
            source_embedded,
            source_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )
        packed_outputs, _ = self.encoder(packed)
        encoder_outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=source.size(1)
        )

        memory = self.transformer(
            encoder_outputs,
            src_key_padding_mask=~source_mask
        )
        return memory, source_mask,source_embedded

    def decode(self, decoder_input, memory,source_embedded, source_mask):

        T = decoder_input.size(1)
        positions = torch.arange(T, device=decoder_input.device).clamp(max=MAX_TGT_LEN - 1)

        x = self.decoder_input_proj(
            self.embed_dropout(self.embedding(decoder_input))
        )
        x = x + self.position_embedding(positions).unsqueeze(0)


        causal_mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=decoder_input.device),
            diagonal=1
        )
        

        out = self.decoder(
            x,
            memory,
            tgt_mask=causal_mask,
            memory_key_padding_mask=~source_mask
        )
        context , weight = self.input_vector_attention(out , source_embedded , source_mask )
        context = self.input_context_proj(context)
        out = out+ context
        return self.hidden_to_vocab(out)

    def forward(self, source, decoder_input, source_lengths, decoder_lengths):
        memory, source_mask , source_embedded = self.encode(source, source_lengths)
        return self.decode(decoder_input, memory,source_embedded, source_mask)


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
    top_p = 0.85,
    repetition_penalty=GEN_REPETITION_PENALTY,
    min_tokens=GEN_MIN_TOKENS
):

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")



    model.eval()
    new_tokens = min(new_tokens, MAX_TGT_LEN - 1)

    prompt = normalizer.normalize(prompt)
    words = tokenize(prompt)

    if not words:
        raise ValueError("Prompt is empty.")

    source_ids = [word_to_id.get(word, unk_id) for word in words]

    source = torch.tensor([source_ids], dtype=torch.long, device=DEVICE)
    source_lengths = torch.tensor([len(source_ids)], dtype=torch.long)

    # The source line is encoded once and shared by all candidates
    memory, source_mask , source_embedded = model.encode(source, source_lengths)

    all_candidates = []
    all_candidate_ids = []

    for _ in range(5):

        generated_ids = []

        for step in range(new_tokens):


            decoder_input = torch.tensor(
                [[sos_id] + generated_ids],
                dtype=torch.long,
                device=DEVICE
            )

            logits = model.decode(decoder_input, memory,source_embedded, source_mask)[0, -1, :]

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
            sorted_score , sorted_indice = torch.sort(scores , descending=True)
            sorted_probs = torch.softmax(sorted_score , dim=-1)
            cumulative_sum = torch.cumsum(sorted_probs , dim=-1)
            sorted_indice_to_remove = cumulative_sum > top_p
            sorted_indice_to_remove[1:] = sorted_indice_to_remove[:-1].clone()
            sorted_indice_to_remove[0] = False
            sorted_score[sorted_indice_to_remove] = -float('inf')
            probs = torch.softmax(sorted_score, dim=-1)
            choice = torch.multinomial(probs, 1)
            next_id = sorted_indice[choice].item()

            if next_id == eos_id:
                break

            generated_ids.append(next_id)

        all_candidates.append(" ".join(vocab[i] for i in generated_ids))
        all_candidate_ids.append(generated_ids.copy())

    return all_candidates, all_candidate_ids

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
"نگفتمت که به یغما رود دلت سعدی",
'به شوق دیدن رویت ز خواب بیدار شدم',
'اگرچه فاصله افتاده میان من و تو',
'غروب خسته به دامان کوه پناه آورد',
'نسیم صبح خبر از شکفتن گل‌ها داد',
'به زیر سایه این سرو پیر نشستم',
'جهان به چشم خردمند قصه‌ای گذراست',
'کسی که مهر نکارید چه خوشه‌ای چیند',
'میان دانستن و فهمیدن فاصله بسیار است',
'چراغ خانه خاموش و پنجره رو به باد',
'به هر طرف که دویدم نشان راه نبود',
'چه سود از آن‌که بدانی ولی عمل نکنی'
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

    def load_encoded_pairs(path, name):
        pairs = []
        if not path.exists():
            print(f"{name}: file not found -> {path}")
            return pairs
        with path.open("r", encoding="utf-8") as f:
            data = [
                line.strip() for line in f
                if line.strip() and not line.startswith("number of beyts:")
            ]
        for i in range(0, len(data) - 1, 2):
            src_ids = encode_sentense(normalizer.normalize(data[i]), word_to_id)
            tgt_ids = encode_sentense(normalizer.normalize(data[i + 1]), word_to_id)
            if src_ids and tgt_ids:
                pairs.append((src_ids, tgt_ids))
        print(f"{name}: read {len(data) // 2} beyts, kept {len(pairs)}")
        return pairs

    extra_encoded = load_encoded_pairs(EXTRA_DATA, "extra")
    hafez_encoded = load_encoded_pairs(HAFEZ_DATA, "hafez")
    molavi_encoded = load_encoded_pairs(MOLAVI_DATA, "molavi")
    ALL_encoded = load_encoded_pairs(ALL_DATA, "ALL")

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

    model = TransformerSeq2Seq(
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
        "TRANSFORMER_DECODER_seq2seqCROSS_model.pt"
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
                            "transformer_layers": TRANSFORMER_LAYERS,
                            "transformer_heads": TRANSFORMER_HEADS,
                            "dec_layers": DEC_LAYERS,
                            "dec_heads": DEC_HEADS,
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
    extra_all = extra_encoded + hafez_encoded + molavi_encoded

    if extra_all:
        mixed_dataset = Seq2SeqDataset(
            encoded_beyts + extra_all,
            sos_id,
            eos_id
        )
        mixed_loader = DataLoader(
            mixed_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=collate_fn
        )
        all_dataset = Seq2SeqDataset(ALL_encoded , sos_id , eos_id)
        all_loader = DataLoader(all_dataset,batch_size=BATCH_SIZE,shuffle=True,collate_fn=collate_fn)
        train_phase("phase 1: All", all_loader, LEARNING_RATE, EPOCHS, PATIENCE)
        model.load_state_dict(
            torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=True
            )["state_dict"]
        )
        train_phase("phase 2: local poets", mixed_loader, LEARNING_RATE, EPOCHS, PATIENCE)
        model.load_state_dict(
            torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=True
            )["state_dict"]
        )
        train_phase("phase3 :Saadi only", train_loader, LEARNING_RATE, EPOCHS, PATIENCE)
        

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
            top_p=0.85,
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

# using device: cuda
# Number of lines: 30242
# First 10 lines: ['اول دفتر به نام ایزد دانا', 'صانع پروردگار حی توانا', 'اکبر و اعظم خدای عالم و آدم', 'صورت خوب آفرید و سیرت زیبا', 'از در بخشندگی و بنده نوازی', 'مرغ هوا را نصیب و ماهی دریا', 'قسمت خود می خورند منعم و درویش', 'روزی خود می برند پشه و عنقا', 'حاجت موری به علم غیب بداند', 'در بن چاهی به زیر صخره صما']
# Even number of lines: True
# Number of beyts: 15121
# Train beyts: 13608
# Validation beyts: 1513
# extra: read 20000 beyts, kept 20000
# hafez: read 3850 beyts, kept 3850
# molavi: read 4000 beyts, kept 4000
# ALL: read 789407 beyts, kept 789406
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
# [phase 1: All] Epoch 01 | Train loss 5.0645 | Val loss 5.2617 | Val PPL 192.81
# Best model saved!
# [phase 1: All] Epoch 02 | Train loss 4.7153 | Val loss 4.9999 | Val PPL 148.41
# Best model saved!
# [phase 1: All] Epoch 03 | Train loss 4.5059 | Val loss 4.7459 | Val PPL 115.11
# Best model saved!
# [phase 1: All] Epoch 04 | Train loss 4.3512 | Val loss 4.5776 | Val PPL 97.28
# Best model saved!
# [phase 1: All] Epoch 05 | Train loss 4.2284 | Val loss 4.4733 | Val PPL 87.65
# Best model saved!
# [phase 1: All] Epoch 06 | Train loss 4.1348 | Val loss 4.3489 | Val PPL 77.40
# Best model saved!
# [phase 1: All] Epoch 07 | Train loss 4.0579 | Val loss 4.2602 | Val PPL 70.83
# Best model saved!
# [phase 1: All] Epoch 08 | Train loss 3.9904 | Val loss 4.1705 | Val PPL 64.75
# Best model saved!
# [phase 1: All] Epoch 09 | Train loss 3.9333 | Val loss 4.1015 | Val PPL 60.43
# Best model saved!
# [phase 1: All] Epoch 10 | Train loss 3.8864 | Val loss 4.0273 | Val PPL 56.11
# Best model saved!
# [phase 1: All] Epoch 11 | Train loss 3.8458 | Val loss 3.9654 | Val PPL 52.74
# Best model saved!
# [phase 1: All] Epoch 12 | Train loss 3.8105 | Val loss 3.9236 | Val PPL 50.58
# Best model saved!
# [phase 1: All] Epoch 13 | Train loss  | Val loss  | Val PPL 48.93
# Best model saved!
# [phase 1: All] Epoch 14 | Train loss | Val loss  | Val PPL 44.82
# Best model saved!
# [phase 1: All] Epoch 15 | Train loss | Val loss  | Val PPL 41.89
# Best model saved!
# [phase 1: All] Epoch 16 | Train loss | Val loss  | Val PPL 
# Best model saved!

# [phase 2: local poets] Epoch 01 | Train loss 3.7359 | Val loss 3.5173 | Val PPL 33.69
# Best model saved!
# [phase 2: local poets] Epoch 02 | Train loss 3.1748 | Val loss 3.5216 | Val PPL 33.84
# Early stopping counter: 1/3
# [phase 2: local poets] Epoch 03 | Train loss 2.8249 | Val loss 3.5813 | Val PPL 35.92
# Early stopping counter: 2/3
# [phase 2: local poets] Epoch 04 | Train loss 2.5401 | Val loss 3.6928 | Val PPL 40.16
# Early stopping counter: 3/3
# Early stopping at epoch 4
# [phase3 :Saadi only] Epoch 01 | Train loss 3.0571 | Val loss 3.4900 | Val PPL 32.79
# Best model saved!
# [phase3 :Saadi only] Epoch 02 | Train loss 2.5213 | Val loss 3.5238 | Val PPL 33.91
# Early stopping counter: 1/3
# [phase3 :Saadi only] Epoch 03 | Train loss 2.1026 | Val loss 3.5988 | Val PPL 36.55
# Early stopping counter: 2/3
# [phase3 :Saadi only] Epoch 04 | Train loss 1.7664 | Val loss 3.7226 | Val PPL 41.37
# Early stopping counter: 3/3
# Early stopping at epoch 4
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase3 :Saadi only
# Best Epoch: 1
# Best Val Loss: 3.4900089319587795

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: که خود را پای بند از هم نباشد
# Token IDs: [8333, 2868, 3512, 7698, 1464, 343, 7446, 6647]

# Candidate 2: که جوی شیر پستان مادر خویش
# Token IDs: [8333, 2356, 4630, 7806, 5620, 2932]

# Candidate 3: ز دانای برایشان پوست
# Token IDs: [3811, 3022, 1087, 7861]

# Candidate 4: که میخواران از دل مست است و خوش
# Token IDs: [8333, 6294, 343, 3250, 5879, 356, 7539, 2899]

# Candidate 5: که میخواران از برای مصلحت نیست
# Token IDs: [8333, 6294, 343, 1086, 5961, 7331]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: این همه لطف و کرم با تو به هر کس که بود
# Token IDs: [670, 7471, 5567, 7539, 8196, 686, 2096, 1527, 7400, 8215, 8333, 1564]

# Candidate 2: وین نه آنی که تو با ما نظری از من اوست
# Token IDs: [7662, 7091, 197, 8333, 2096, 686, 5610, 6934, 343, 6114, 618]

# Candidate 3: که نه در پای تو چون سرو روان می‌گذرد
# Token IDs: [8333, 7091, 3056, 7698, 2096, 8041, 4159, 3710, 6507]

# Candidate 4: که به تدبیر تو در عالم بالا دارم
# Token IDs: [8333, 1527, 1953, 2096, 3056, 4900, 787, 2989]

# Candidate 5: که نه هر کس به جهان ملک و جاه از تو بود
# Token IDs: [8333, 7091, 7400, 8215, 1527, 2308, 6097, 7539, 2213, 343, 2096, 1564]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: ز جور چشم تو دل می‌برد که من دارم
# Token IDs: [3811, 2343, 7981, 2096, 3250, 6336, 8333, 6114, 2989]

# Candidate 2: به عذر آنکه تو گویی هنوز دانه توست
# Token IDs: [1527, 4939, 194, 2096, 8654, 7498, 3034, 2126]

# Candidate 3: به شب فراق تو را باد در کنار آید
# Token IDs: [1527, 4407, 5233, 2096, 3512, 692, 3056, 8300, 255]

# Candidate 4: شب فراق تو را کرده ست و روز وصال
# Token IDs: [4407, 5233, 2096, 3512, 8184, 4056, 7539, 3727, 7611]

# Candidate 5: به آب‌دیده سعدی کنار می‌گیرد
# Token IDs: [1527, 24, 4204, 8300, 6522]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: که تو خویشتن بگیری به نکویی و سان
# Token IDs: [8333, 2096, 2934, 1726, 1527, 7219, 7539, 4035]

# Candidate 2: تو نظر به لطف داری که دگر نمی‌گذاری
# Token IDs: [2096, 6926, 1527, 5567, 2994, 8333, 3423, 7064]

# Candidate 3: نه چو تو پادشاهی و چه چون گدا نباشد
# Token IDs: [7091, 8037, 2096, 7676, 7539, 8031, 8041, 8400, 6647]

# Candidate 4: نه چو من حریف باشم که تو پادشاه داری
# Token IDs: [7091, 8037, 6114, 2438, 768, 8333, 2096, 7674, 2994]

# Candidate 5: چه کند که دوست داری و مرا شکیبایی
# Token IDs: [8031, 8309, 8333, 3391, 2994, 7539, 5798, 4619]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: گل از چمن بوستان به صحرا شد
# Token IDs: [8560, 343, 8000, 1582, 1527, 4683, 4433]

# Candidate 2: به بوی خوش آن چمن در خزان شد
# Token IDs: [1527, 1592, 2899, 180, 8000, 3056, 2700, 4433]

# Candidate 3: گل از گریبان به رویش قبا شد
# Token IDs: [8560, 343, 8490, 1527, 3771, 5406, 4433]

# Candidate 4: ز بوی گل و لاله در چمن گم شد
# Token IDs: [3811, 1592, 8560, 7539, 5540, 3056, 8000, 8587, 4433]

# Candidate 5: صبا بوی خوش غالیه بوست شد
# Token IDs: [4667, 1592, 2899, 5106, 1581, 4433]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: در چراغ صبحدم بنشین که روز عید شد
# Token IDs: [3056, 7972, 4671, 1493, 8333, 3727, 5089, 4433]

# Candidate 2: به جست و جوی آن ماه دلستان باز آمدم
# Token IDs: [1527, 2249, 7539, 2356, 180, 5649, 3278, 724, 162]

# Candidate 3: شب دراز است تا روز قیامت سحر گردد
# Token IDs: [4407, 3067, 356, 1897, 3727, 5509, 4081, 8439]

# Candidate 4: که شب تاریک را در چشم بیداران دیدمی
# Token IDs: [8333, 4407, 1912, 3512, 3056, 7981, 1777, 3452]

# Candidate 5: بعد از آن کز من نظر بر حال پریشانم مکن
# Token IDs: [1385, 343, 180, 8211, 6114, 6926, 1043, 2382, 7800, 6262]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: عالم و دین آفرید بر همه مغیلان
# Token IDs: [4900, 7539, 3469, 144, 1043, 7471, 6040]

# Candidate 2: تا همه عالم بدین صفت که محمد
# Token IDs: [1897, 7471, 4900, 1041, 4705, 8333, 5745]

# Candidate 3: هست پری پیکری و چشمه حیوان
# Token IDs: [7425, 7793, 7954, 7539, 7990, 2547]

# Candidate 4: تا تو ندانی که هست و اوست محمد
# Token IDs: [1897, 2096, 6780, 8333, 7425, 7539, 618, 5745]

# Candidate 5: هر دو جهان در یکی نظر به محمد
# Token IDs: [7400, 3358, 2308, 3056, 8742, 6926, 1527, 5745]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: که دل ز دست تو باشد بدین قدر خوردن
# Token IDs: [8333, 3250, 3811, 3189, 2096, 765, 1041, 5427, 2883]

# Candidate 2: که چون کنند رفیقان به هیچ تنهایی
# Token IDs: [8333, 8041, 8318, 3659, 1527, 7530, 2074]

# Candidate 3: که ترک صحبت یاران پارسا گیرد
# Token IDs: [8333, 1980, 4682, 8682, 7681, 8664]

# Candidate 4: که از کمند تو باشد به زیر پای افتاد
# Token IDs: [8333, 343, 8291, 2096, 765, 1527, 3973, 7698, 418]

# Candidate 5: بیا که دست به دامن کش اوفتد یغما
# Token IDs: [1729, 8333, 3189, 1527, 3009, 8228, 624, 8713]

# ============================================================
# Prompt 9: به شوق دیدن رویت ز خواب بیدار شدم

# Generated Candidates:

# Candidate 1: مرا چه فایده چون خواب پاسبان انداخت
# Token IDs: [5798, 8031, 5196, 8041, 2794, 7688, 547]

# Candidate 2: که خوابم از همه عالم به خواب برخیزد
# Token IDs: [8333, 2797, 343, 7471, 4900, 1527, 2794, 1114]

# Candidate 3: چو شمع در سر کویت به خواب می‌سوزد
# Token IDs: [8037, 4502, 3056, 4106, 8371, 1527, 2794, 6417]

# Candidate 4: که بوی یار مرا با تو می‌کند چه عتاب
# Token IDs: [8333, 1592, 8680, 5798, 686, 2096, 6494, 8031, 4916]

# Candidate 5: چه خوش بود که به خواب آمدی خوابی
# Token IDs: [8031, 2899, 1564, 8333, 1527, 2794, 170, 2799]

# ============================================================
# Prompt 10: اگرچه فاصله افتاده میان من و تو

# Generated Candidates:

# Candidate 1: که بار غم ز دل من نهان نمی‌آید
# Token IDs: [8333, 705, 5149, 3811, 3250, 6114, 7107, 7014]

# Candidate 2: مرا تفاوتی از روی او نمی‌دانم
# Token IDs: [5798, 2024, 343, 3765, 614, 7040]

# Candidate 3: به آب‌دیده چو طفلان میان شیرین بود
# Token IDs: [1527, 24, 8037, 4822, 6285, 4635, 1564]

# Candidate 4: که همچو من نتوانم به هیچ کار آید
# Token IDs: [8333, 7478, 6114, 6702, 1527, 7530, 8084, 255]

# Candidate 5: به حسن و خوبی شیرین که هست با هر کس
# Token IDs: [1527, 2445, 7539, 2866, 4635, 8333, 7425, 686, 7400, 8215]

# ============================================================
# Prompt 11: غروب خسته به دامان کوه پناه آورد

# Generated Candidates:

# Candidate 1: که آن زمان ز گریبان کوه و صحرا شد
# Token IDs: [8333, 180, 3898, 3811, 8490, 8364, 7539, 4683, 4433]

# Candidate 2: که ابر رحمت آن کشته در گریبان است
# Token IDs: [8333, 269, 3562, 180, 8233, 3056, 8490, 356]

# Candidate 3: که در شمایل او کوه بیستون ماند
# Token IDs: [8333, 3056, 4492, 614, 8364, 1788, 5636]

# Candidate 4: به خون مردم خونخوار خویش چون نکنند
# Token IDs: [1527, 2920, 5824, 2923, 2932, 8041, 7208]

# Candidate 5: که هر دو دست بگیرد به هیچ کار آید
# Token IDs: [8333, 7400, 3358, 3189, 1722, 1527, 7530, 8084, 255]

# ============================================================
# Prompt 12: نسیم صبح خبر از شکفتن گل‌ها داد

# Generated Candidates:

# Candidate 1: هنوز ناله مرغان چمن ز گلستان داد
# Token IDs: [7498, 6587, 5844, 8000, 3811, 8572, 2969]

# Candidate 2: که چشم شوخ تو با خنده خار کرد هنوز
# Token IDs: [8333, 7981, 4551, 2096, 686, 2789, 2552, 8173, 7498]

# Candidate 3: هنوز توبه کنان بر دهان غنچه بوست
# Token IDs: [7498, 2119, 8306, 1043, 3333, 5167, 1581]

# Candidate 4: به کنج خانه که آن سرو بوستان انداخت
# Token IDs: [1527, 8307, 2593, 8333, 180, 4159, 1582, 547]

# Candidate 5: که عهد سبز تو بشکست و پیمان داشت
# Token IDs: [8333, 5071, 4044, 2096, 1362, 7539, 7934, 2997]

# ============================================================
# Prompt 13: به زیر سایه این سرو پیر نشستم

# Generated Candidates:

# Candidate 1: به سایه تو که مانده‌ام چو سرو ندیدم
# Token IDs: [1527, 4039, 2096, 8333, 5640, 8037, 4159, 6791]

# Candidate 2: و‌گر به سرو ندیدم که روی خوب نکردم
# Token IDs: [7668, 1527, 4159, 6791, 8333, 3765, 2858, 7194]

# Candidate 3: به هیچ‌کس نتوانم که پادشاه نکردم
# Token IDs: [1527, 7537, 6702, 8333, 7674, 7194]

# Candidate 4: ز آه سوختگان بی‌خبر که آب برآمد
# Token IDs: [3811, 202, 4290, 1858, 8333, 10, 1053]

# Candidate 5: به یاد کرد جوانی جوان ز دامن دوران
# Token IDs: [1527, 8675, 8173, 2340, 2335, 3811, 3009, 3379]

# ============================================================
# Prompt 14: جهان به چشم خردمند قصه‌ای گذراست

# Generated Candidates:

# Candidate 1: که ترک صحبت اهل مروت است این دیوان
# Token IDs: [8333, 1980, 4682, 613, 5855, 356, 670, 3478]

# Candidate 2: که چشم مست تو باشد خلاف عقل جوان
# Token IDs: [8333, 7981, 5879, 2096, 765, 2761, 5010, 2335]

# Candidate 3: که بی تو هر دو جهان در پناه درویشان است
# Token IDs: [8333, 1728, 2096, 7400, 3358, 2308, 3056, 7829, 3146, 356]

# Candidate 4: که پیش تیر قضا گوی می‌کند بازی
# Token IDs: [8333, 7910, 2144, 5460, 8643, 6494, 762]

# Candidate 5: که عشق صورت بی دوست در نمی‌گنجد
# Token IDs: [8333, 4975, 4731, 1728, 3391, 3056, 7067]

# ============================================================
# Prompt 15: کسی که مهر نکارید چه خوشه‌ای چیند

# Generated Candidates:

# Candidate 1: که بر کنار رود نیل می‌گذرد
# Token IDs: [8333, 1043, 8300, 3724, 7343, 6507]

# Candidate 2: ز خاک ره نزند بر کنار جان زنهار
# Token IDs: [3811, 2597, 3693, 6836, 1043, 8300, 2189, 3938]

# Candidate 3: کسی نگفت که هنگام تنگدستی نیست
# Token IDs: [8226, 7264, 8333, 7501, 2081, 7331]

# Candidate 4: چه خوشه کرد که بر خرمن آورد باران
# Token IDs: [8031, 2909, 8173, 8333, 1043, 2686, 226, 706]

# Candidate 5: کسی که دید ندارد به سالها پنهان
# Token IDs: [8226, 8333, 3443, 6763, 1527, 4027, 7850]

# ============================================================
# Prompt 16: میان دانستن و فهمیدن فاصله بسیار است

# Generated Candidates:

# Candidate 1: که باز می‌دهد این را نه صبر و آرام است
# Token IDs: [8333, 724, 6384, 670, 3512, 7091, 4673, 7539, 55, 356]

# Candidate 2: که سر به پیش تو دشوار و مشکل است آن را
# Token IDs: [8333, 4106, 1527, 7910, 2096, 3228, 7539, 5949, 356, 180, 3512]

# Candidate 3: به ترک و هندو اسب از آن طرف می‌گشت
# Token IDs: [1527, 1980, 7539, 7492, 351, 343, 180, 4806, 6515]

# Candidate 4: میان جمع و کمر را نشاید این پیکار
# Token IDs: [6285, 2286, 7539, 8287, 3512, 6869, 670, 7950]

# Candidate 5: اگر چه بیش بگیری تو خویشتن دانی
# Token IDs: [644, 8031, 1790, 1726, 2096, 2934, 3038]

# ============================================================
# Prompt 17: چراغ خانه خاموش و پنجره رو به باد

# Generated Candidates:

# Candidate 1: مرا دمی که تو گویی به زیر پای توام
# Token IDs: [5798, 3322, 8333, 2096, 8654, 1527, 3973, 7698, 2099]

# Candidate 2: که هر چه هست در آن جا رضای ما باشد
# Token IDs: [8333, 7400, 8031, 7425, 3056, 180, 2178, 3623, 5610, 765]

# Candidate 3: که عشق و وصل تو با صد هزار برگیرم
# Token IDs: [8333, 4975, 7539, 7620, 2096, 686, 4687, 7416, 1254]

# Candidate 4: که روشنایی از خورشید و مه نمی‌آید
# Token IDs: [8333, 3751, 343, 2893, 7539, 6173, 7014]

# Candidate 5: چراغ خلوت ما را به جز نمی‌تابد
# Token IDs: [7972, 2774, 5610, 3512, 1527, 2243, 7027]

# ============================================================
# Prompt 18: به هر طرف که دویدم نشان راه نبود

# Generated Candidates:

# Candidate 1: مگر کسی که به سوی تو ره کند مقبل
# Token IDs: [6270, 8226, 8333, 1527, 4317, 2096, 3693, 8309, 6058]

# Candidate 2: چه جای دوست که در پای من غبار کشم
# Token IDs: [8031, 2220, 3391, 8333, 3056, 7698, 6114, 5112, 8240]

# Candidate 3: به دست خویش بگویم که خاک راه تو باشم
# Token IDs: [1527, 3189, 2932, 1715, 8333, 2597, 3534, 2096, 768]

# Candidate 4: چو دوست رفت که هرگز حدیث ما نبود
# Token IDs: [8037, 3391, 3636, 8333, 7412, 2413, 5610, 6679]

# Candidate 5: به هیچ طرف که دلم نیست جای صبر و قرار
# Token IDs: [1527, 7530, 4806, 8333, 3289, 7331, 2220, 4673, 7539, 5439]

# ============================================================
# Prompt 19: چه سود از آن‌که بدانی ولی عمل نکنی

# Generated Candidates:

# Candidate 1: که در محبت او هیچ کار نتوان کرد
# Token IDs: [8333, 3056, 5718, 614, 7530, 8084, 6699, 8173]

# Candidate 2: که در طبیعت دانا و آدمی آموخت
# Token IDs: [8333, 3056, 4800, 3018, 7539, 43, 172]

# Candidate 3: به اختیار که از دست رفت و باز آمد
# Token IDs: [1527, 312, 8333, 343, 3189, 3636, 7539, 724, 158]

# Candidate 4: که احتمال نباشد ز دوستان بردن
# Token IDs: [8333, 299, 6647, 3811, 3392, 1132]

# Candidate 5: تو را که دوست میسر نمی‌شود یاری
# Token IDs: [2096, 3512, 8333, 3391, 6304, 7051, 8691]