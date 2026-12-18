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
from relation_attention import RelationAwareAttention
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
GRAPH_PATH = Path('/content/saadi_graph.pt')
SEQ_LEN = 25
BATCH_SIZE = 32
EMBED_DIM = 300
HIDDEN_DIM = 768

EPOCHS = 100
# CHANGED: higher learning rate, paired with a LR scheduler below
LEARNING_RATE = 0.0003
PATIENCE = 3

MIN_FREQ = 2

# NEW: regularization (the model overfits after ~epoch 30)
DROPOUT = 0.1
WEIGHT_DECAY = 0.01

# NEW: Transformer block placed on top of the BiLSTM encoder outputs
TRANSFORMER_LAYERS = 1
TRANSFORMER_HEADS = 4
TRANSFORMER_FF_DIM = HIDDEN_DIM * 2
TRANSFORMER_DROPOUT = 0.2

# NEW: Transformer decoder (replaces the LSTM decoder)
DEC_LAYERS = 2
DEC_HEADS = 4
DEC_FF_DIM = HIDDEN_DIM * 2
DEC_DROPOUT = 0.2
MAX_TGT_LEN = 18        # longest decoder sequence (learned positions)

# NEW: generation settings (now actually used by main())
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
# !________________________________________________________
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

class TransformerSeq2Seq(nn.Module):
    """BiLSTM encoder -> Transformer encoder block -> Transformer decoder."""

    def __init__(self, embedding_layer, hidden_dim, vocab_size, dropout=DROPOUT , graph = None):
        super().__init__()

        emb_dim = embedding_layer.embedding_dim

        self.embedding = embedding_layer
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.embed_dropout = nn.Dropout(dropout)
        self.input_vector_attention = InputVectorAttention(
            emb_dim, hidden_dim
            )
        self.graph_attention = None
        self.graph_attention = RelationAwareAttention(
            graph,
            embedding_layer.weight.detach().clone(),   # the Word2Vec vectors at construction time
            hidden_dim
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

    def decode(self, decoder_input, memory,source_embedded, source_mask , source):

        T = decoder_input.size(1)
        positions = torch.arange(T, device=decoder_input.device).clamp(max=MAX_TGT_LEN - 1)

        x = self.decoder_input_proj(
            self.embed_dropout(self.embedding(decoder_input))
        )
        x = x + self.position_embedding(positions).unsqueeze(0)

        # True = position may NOT be attended (future tokens)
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
        context_aware , weigh = self.graph_attention(out, source, source_mask)
        context = self.input_context_proj(context)
        context = context_aware+context
        out = out+ context
        return self.hidden_to_vocab(out)

    def forward(self, source, decoder_input, source_lengths, decoder_lengths):
        memory, source_mask , source_embedded = self.encode(source, source_lengths)
        return self.decode(decoder_input, memory,source_embedded, source_mask  , source)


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

            # No cache: the whole prefix is re-run each step (lines are short)
            decoder_input = torch.tensor(
                [[sos_id] + generated_ids],
                dtype=torch.long,
                device=DEVICE
            )

            logits = model.decode(decoder_input, memory,source_embedded, source_mask , source)[0, -1, :]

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


    # CHANGED: shuffle=True for training (validation stays False)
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
    graph = None
    
    graph = torch.load(GRAPH_PATH, map_location="cpu", weights_only=True)
    assert graph["num_words"] == len(base_vocab), (
        "The graph was built with a different vocabulary: rerun build_graph.py."
    )
    print(f"Graph: {GRAPH_PATH.name} ({graph['mode']}) | relations: {graph['relation_names']}")
    model = TransformerSeq2Seq(
        embedding_layer,
        HIDDEN_DIM,
        len(vocab),
        graph=graph
    ).to(DEVICE)

    # # CHANGED: AdamW with weight decay (regularization)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # NEW: halve the learning rate when validation loss stalls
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
    
            # # CHANGED: AdamW with weight decay (regularization)
            optimizer = optim.AdamW(
                model.parameters(),
                lr=learning_rate,
                weight_decay=WEIGHT_DECAY
            )
    
            # NEW: halve the learning rate when validation loss stalls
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
        model.load_state_dict(
            torch.load(
                '/content/TRANSFORMER_DECODER_seq2seqCROSS_model.pt',
                map_location=DEVICE,
                weights_only=True
            )["state_dict"]
        )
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

        # CHANGED: generation settings now come from the config
        # (previously temperature=1.0, top_k=20 were hardcoded here
        # and silently overrode the function defaults)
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

# [phase 2: local poets] Epoch 01 | Train loss 3.7462 | Val loss 3.6096 | Val PPL 36.95
# Best model saved!
# [phase 2: local poets] Epoch 02 | Train loss 3.2240 | Val loss 3.6321 | Val PPL 37.79
# Early stopping counter: 1/3
# [phase 2: local poets] Epoch 03 | Train loss 2.8915 | Val loss 3.7061 | Val PPL 40.69
# Early stopping counter: 2/3
# [phase 2: local poets] Epoch 04 | Train loss 2.6193 | Val loss 3.7843 | Val PPL 44.01
# Early stopping counter: 3/3
# Early stopping at epoch 4
# [phase3 :Saadi only] Epoch 01 | Train loss 3.1667 | Val loss 3.6022 | Val PPL 36.68
# Best model saved!
# [phase3 :Saadi only] Epoch 02 | Train loss 2.6503 | Val loss 3.6312 | Val PPL 37.76
# Early stopping counter: 1/3
# [phase3 :Saadi only] Epoch 03 | Train loss 2.2376 | Val loss 3.7132 | Val PPL 40.99
# Early stopping counter: 2/3
# [phase3 :Saadi only] Epoch 04 | Train loss 1.9035 | Val loss 3.8200 | Val PPL 45.60
# Early stopping counter: 3/3
# Early stopping at epoch 4
# Best model loaded successfully!
# Best model loaded successfully!
# Phase: phase3 :Saadi only
# Best Epoch: 1
# Best Val Loss: 3.602234688400954

# Generated text:


# ============================================================
# Prompt 1: بنی‌آدم اعضای یکدیگرند

# Generated Candidates:

# Candidate 1: اگر یک دم از خاک ما بر خوری
# Token IDs: [644, 8730, 3312, 343, 2597, 5610, 1043, 2898]

# Candidate 2: به از خاکی و حسرت برآورده گرد
# Token IDs: [1527, 343, 2605, 7539, 2444, 1060, 8434]

# Candidate 3: به هر حال در خواب خوش می‌روی
# Token IDs: [1527, 7400, 2382, 3056, 2794, 2899, 6402]

# Candidate 4: چو هر یک ز صد گونه دارند باک
# Token IDs: [8037, 7400, 8730, 3811, 4687, 8639, 2990, 814]

# Candidate 5: مبادا که در عالم بالا روند
# Token IDs: [5667, 8333, 3056, 4900, 787, 3762]

# ============================================================
# Prompt 2: به جهان خرم از آنم که جهان خرم از اوست

# Generated Candidates:

# Candidate 1: جز من از دوست ندانم که جهانم به اوست
# Token IDs: [2243, 6114, 343, 3391, 6777, 8333, 2315, 1527, 618]

# Candidate 2: این همه حسن به از من دگری یاد کند
# Token IDs: [670, 7471, 2445, 1527, 343, 6114, 3433, 8675, 8309]

# Candidate 3: هیچ شک نیست که جز تو کسی محرم دوست
# Token IDs: [7530, 4575, 7331, 8333, 2243, 2096, 8226, 5732, 3391]

# Candidate 4: یا تو آنی که من از وی به جهان می‌نگرم
# Token IDs: [8671, 2096, 197, 8333, 6114, 343, 7659, 1527, 2308, 6469]

# Candidate 5: گر تو با ما به همه عالم غم ازوست
# Token IDs: [8424, 2096, 686, 5610, 1527, 7471, 4900, 5149, 348]

# ============================================================
# Prompt 3: دلم به یاد تو هر شب بهانه می‌گیرد

# Generated Candidates:

# Candidate 1: وگر به شب نرویم چاره فردا نیست
# Token IDs: [7655, 1527, 4407, 6824, 7958, 5251, 7331]

# Candidate 2: هنوز در سر آتش نهند و ریحان را
# Token IDs: [7498, 3056, 4106, 25, 7116, 7539, 3791, 3512]

# Candidate 3: بر آسمان نتوان زد که در کنار آید
# Token IDs: [1043, 110, 6699, 3856, 8333, 3056, 8300, 255]

# Candidate 4: هزار جامه به یک ره بر آستان انداخت
# Token IDs: [7416, 2186, 1527, 8730, 3693, 1043, 100, 547]

# Candidate 5: به نیم شب که ندارم شبی به‌روز آرم
# Token IDs: [1527, 7345, 4407, 8333, 6765, 4418, 1556, 71]

# ============================================================
# Prompt 4: اگر خردمند باشی و نیک اندیشی

# Generated Candidates:

# Candidate 1: که هیچ کار نیاید ز مرد نادان
# Token IDs: [8333, 7530, 8084, 7319, 3811, 5818, 6547]

# Candidate 2: و‌گر به نیکی بپرهیز و نیک نستانی
# Token IDs: [7668, 1527, 7376, 1607, 7539, 7355, 6846]

# Candidate 3: به حق خویش پسندد که نام نیک کند
# Token IDs: [1527, 2470, 2932, 7811, 8333, 6593, 7355, 8309]

# Candidate 4: ز هر دو چیز ندارد یکی بهره به هیچ
# Token IDs: [3811, 7400, 3358, 8060, 6763, 8742, 1543, 1527, 7530]

# Candidate 5: چه کار اگر نکنی با تو بد کردار
# Token IDs: [8031, 8084, 644, 7209, 686, 2096, 965, 8174]

# ============================================================
# Prompt 5: بهار آمد و گل در چمن شکوفا شد

# Generated Candidates:

# Candidate 1: چو عندلیب به بلبل هزار بازآمد
# Token IDs: [8037, 5065, 1527, 1413, 7416, 727]

# Candidate 2: که من ز سرو روان در هوای او
# Token IDs: [8333, 6114, 3811, 4159, 3710, 3056, 7509, 614]

# Candidate 3: ز روی شاهد گل لاله بر کنار آمد
# Token IDs: [3811, 3765, 4394, 8560, 5540, 1043, 8300, 158]

# Candidate 4: هزار بلبل مسکین به بوی گل ماند
# Token IDs: [7416, 1413, 5909, 1527, 1592, 8560, 5636]

# Candidate 5: درخت گل همه بستان نوبهار آمد
# Token IDs: [3088, 8560, 7471, 1299, 7139, 158]

# ============================================================
# Prompt 6: در این شب تاریک به دنبال روشنایی می‌گشتم

# Generated Candidates:

# Candidate 1: که چشم از خواب برخیزد چو بر دیوار افتاده
# Token IDs: [8333, 7981, 343, 2794, 1114, 8037, 1043, 3475, 422]

# Candidate 2: که با او آشنایی هست و ما بی تو حیرانم
# Token IDs: [8333, 686, 614, 130, 7425, 7539, 5610, 1728, 2096, 2537]

# Candidate 3: ولی هرگز ندیدم روی در آیینه سیما را
# Token IDs: [7650, 7412, 6791, 3765, 3056, 264, 4365, 3512]

# Candidate 4: به یک ساعت که بی ما دست در آغوش می‌بینم
# Token IDs: [1527, 8730, 4011, 8333, 1728, 5610, 3189, 3056, 138, 6349]

# Candidate 5: که من با صد چراغ از پیش یار خویشتن دارم
# Token IDs: [8333, 6114, 686, 4687, 7972, 343, 7910, 8680, 2934, 2989]

# ============================================================
# Prompt 7: اکبر و اعظم خدای عالم و آدم

# Generated Candidates:

# Candidate 1: مجلس ما کرد و نام او همه عالم
# Token IDs: [5703, 5610, 8173, 7539, 6593, 614, 7471, 4900]

# Candidate 2: هیچ ندارد به قول و رای تو دردم
# Token IDs: [7530, 6763, 1527, 5501, 7539, 3540, 2096, 3099]

# Candidate 3: قوت بازوی یار آدم و حوا
# Token IDs: [5498, 756, 8680, 42, 7539, 2511]

# Candidate 4: جمله جهان آفرید و عالم سراسر
# Token IDs: [2290, 2308, 144, 7539, 4900, 4114]

# Candidate 5: روی زمین سعد و بخت راکب
# Token IDs: [3765, 3909, 4202, 7539, 902, 3539]

# ============================================================
# Prompt 8: نگفتمت که به یغما رود دلت سعدی

# Generated Candidates:

# Candidate 1: چه جای قلب که در شهر ما رود یغما
# Token IDs: [8031, 2220, 5480, 8333, 3056, 4536, 5610, 3724, 8713]

# Candidate 2: مکن که جان عزیزش کند به یغما را
# Token IDs: [6262, 8333, 2189, 4968, 8309, 1527, 8713, 3512]

# Candidate 3: چو آفتاب که این را بود به پیرامن
# Token IDs: [8037, 142, 8333, 670, 3512, 1564, 1527, 7888]

# Candidate 4: دعای دولت ما را چرا خبر گیرند
# Token IDs: [3237, 3408, 5610, 3512, 7970, 2608, 8666]

# Candidate 5: چو شاهدی که در آید ز ما برون آیی
# Token IDs: [8037, 4398, 8333, 3056, 255, 3811, 5610, 1212, 262]

# ============================================================
# Prompt 9: به شوق دیدن رویت ز خواب بیدار شدم

# Generated Candidates:

# Candidate 1: چنانکه دیده به دیدار یار غار شدم
# Token IDs: [8009, 3457, 1527, 3444, 8680, 5097, 4436]

# Candidate 2: کنون که روز قیامت هنوز خواب شدم
# Token IDs: [8323, 8333, 3727, 5509, 7498, 2794, 4436]

# Candidate 3: به زیر سایه زلف تو خواب بیداری
# Token IDs: [1527, 3973, 4039, 3891, 2096, 2794, 1780]

# Candidate 4: امید وصل تو بر چشم من خیال برفت
# Token IDs: [517, 7620, 2096, 1043, 7981, 6114, 2944, 1158]

# Candidate 5: چنان‌که دیده به دیدار یار غار شدم
# Token IDs: [8011, 3457, 1527, 3444, 8680, 5097, 4436]

# ============================================================
# Prompt 10: اگرچه فاصله افتاده میان من و تو

# Generated Candidates:

# Candidate 1: چو بازگشت به کارم چه کار برگردد
# Token IDs: [8037, 759, 1527, 8091, 8031, 8084, 1238]

# Candidate 2: اسیر عشق تو افتاده ست و سر می‌گشت
# Token IDs: [381, 4975, 2096, 422, 4056, 7539, 4106, 6515]

# Candidate 3: خیال روی تو دیدم خلاف رای توام
# Token IDs: [2944, 3765, 2096, 3450, 2761, 3540, 2099]

# Candidate 4: مرا ز دست تو افتاد و در کنار منست
# Token IDs: [5798, 3811, 3189, 2096, 418, 7539, 3056, 8300, 6137]

# Candidate 5: به هر چه می‌نگرم پیش ما سپر گیرند
# Token IDs: [1527, 7400, 8031, 6469, 7910, 5610, 4327, 8666]

# ============================================================
# Prompt 11: غروب خسته به دامان کوه پناه آورد

# Generated Candidates:

# Candidate 1: ز من که کوه خرامان به زیر دامن اوست
# Token IDs: [3811, 6114, 8333, 8364, 2662, 1527, 3973, 3009, 618]

# Candidate 2: هزار صید گرفتار بامداد کنند
# Token IDs: [7416, 4745, 8464, 800, 8318]

# Candidate 3: به شهر وحشت اگر دانه در جهان آری
# Token IDs: [1527, 4536, 7576, 644, 3034, 3056, 2308, 75]

# Candidate 4: چو باغ من به سر کوه می‌رود زنجیر
# Token IDs: [8037, 777, 6114, 1527, 4106, 8364, 6398, 3916]

# Candidate 5: ز خواب صبح بناگوش نیکوان روشن
# Token IDs: [3811, 2794, 4670, 1462, 7372, 3750]

# ============================================================
# Prompt 12: نسیم صبح خبر از شکفتن گل‌ها داد

# Generated Candidates:

# Candidate 1: که بوی یار پریشان روزگار آرد
# Token IDs: [8333, 1592, 8680, 7799, 3739, 61]

# Candidate 2: مگر نسیم صبا بوی یار من دارد
# Token IDs: [6270, 6856, 4667, 1592, 8680, 6114, 2986]

# Candidate 3: به بوی آنکه نه چون یار مهربان ماند
# Token IDs: [1527, 1592, 194, 7091, 8041, 8680, 6183, 5636]

# Candidate 4: که خنده گل ببرد بوی یار خار برفت
# Token IDs: [8333, 2789, 8560, 839, 1592, 8680, 2552, 1158]

# Candidate 5: که بوی خوش بود و خوشتر شکوفه می‌بینم
# Token IDs: [8333, 1592, 2899, 1564, 7539, 2903, 4615, 6349]

# ============================================================
# Prompt 13: به زیر سایه این سرو پیر نشستم

# Generated Candidates:

# Candidate 1: به گردن درش آمد چو سرو بر بستم
# Token IDs: [1527, 8442, 3110, 158, 8037, 4159, 1043, 1307]

# Candidate 2: چو سرو دیدم و خونم گرفت در رویم
# Token IDs: [8037, 4159, 3450, 7539, 2925, 8463, 3056, 3772]

# Candidate 3: به ناله سحری یاد کرد و گفت :
# Token IDs: [1527, 6587, 4087, 8675, 8173, 7539, 8538, 4]

# Candidate 4: به پیش قامت او سر نهاده دیدم
# Token IDs: [1527, 7910, 5399, 614, 4106, 7099, 3450]

# Candidate 5: بر آن صفت که ندارم دگر چه کنم
# Token IDs: [1043, 180, 4705, 8333, 6765, 3423, 8031, 8316]

# ============================================================
# Prompt 14: جهان به چشم خردمند قصه‌ای گذراست

# Generated Candidates:

# Candidate 1: چه جای دل که به دیدار آشنا ماند
# Token IDs: [8031, 2220, 3250, 8333, 1527, 3444, 127, 5636]

# Candidate 2: که چشم مست تو در خانه خمار آورد
# Token IDs: [8333, 7981, 5879, 2096, 3056, 2593, 2780, 226]

# Candidate 3: که آب‌دیده ما را به هیچ باب کنند
# Token IDs: [8333, 24, 5610, 3512, 1527, 7530, 687, 8318]

# Candidate 4: که روی خوب تو در چشم ما به مثل است
# Token IDs: [8333, 3765, 2858, 2096, 3056, 7981, 5610, 1527, 5694, 356]

# Candidate 5: که باد صبح به هر گوشه‌ای دلی دارد
# Token IDs: [8333, 692, 4670, 1527, 7400, 8634, 3295, 2986]

# ============================================================
# Prompt 15: کسی که مهر نکارید چه خوشه‌ای چیند

# Generated Candidates:

# Candidate 1: مرا به هیچ دلی نیست بر گمان زنهار
# Token IDs: [5798, 1527, 7530, 3295, 7331, 1043, 8591, 3938]

# Candidate 2: که جان به گریه و آه سحر ز حیرانی
# Token IDs: [8333, 2189, 1527, 8502, 7539, 202, 4081, 3811, 2539]

# Candidate 3: چو دانه‌ای که بر او دام می‌زند خرمن
# Token IDs: [8037, 3035, 8333, 1043, 614, 3006, 6408, 2686]

# Candidate 4: که دانه‌ای به خرمن رسید و دانه نگفت
# Token IDs: [8333, 3035, 1527, 2686, 3613, 7539, 3034, 7264]

# Candidate 5: در این دو دانه که یک دانه‌ای برآورده ست
# Token IDs: [3056, 670, 3358, 3034, 8333, 8730, 3035, 1060, 4056]

# ============================================================
# Prompt 16: میان دانستن و فهمیدن فاصله بسیار است

# Generated Candidates:

# Candidate 1: تفاوتی نکند بر کنار ما نرسد
# Token IDs: [2024, 7204, 1043, 8300, 5610, 6807]

# Candidate 2: تفاوتی نکند کز درش کنار آید
# Token IDs: [2024, 7204, 8211, 3110, 8300, 255]

# Candidate 3: کسی که عمر ندارد زیان نمی‌باشد
# Token IDs: [8226, 8333, 5041, 6763, 3963, 7018]

# Candidate 4: میان اهل مروت که یار غار منست
# Token IDs: [6285, 613, 5855, 8333, 8680, 5097, 6137]

# Candidate 5: کنار چشمه حیوان در این میان آری
# Token IDs: [8300, 7990, 2547, 3056, 670, 6285, 75]

# ============================================================
# Prompt 17: چراغ خانه خاموش و پنجره رو به باد

# Generated Candidates:

# Candidate 1: که عشق خانه به جز گرد خویشتن داری
# Token IDs: [8333, 4975, 2593, 1527, 2243, 8434, 2934, 2994]

# Candidate 2: که بی تو روی زمین و چراغ از چشمش
# Token IDs: [8333, 1728, 2096, 3765, 3909, 7539, 7972, 343, 7988]

# Candidate 3: که شمع و آتش سودای یار گردیدیم
# Token IDs: [8333, 4502, 7539, 25, 4295, 8680, 8456]

# Candidate 4: که در جهان نفسی می‌رود به خانه و حور
# Token IDs: [8333, 3056, 2308, 6964, 6398, 1527, 2593, 7539, 2514]

# Candidate 5: چه غم خورد چو شب و روز است اگر شبی بیدار
# Token IDs: [8031, 5149, 2881, 8037, 4407, 7539, 3727, 356, 644, 4418, 1776]

# ============================================================
# Prompt 18: به هر طرف که دویدم نشان راه نبود

# Generated Candidates:

# Candidate 1: به ترک من که مرا زهره در میان انداخت
# Token IDs: [1527, 1980, 6114, 8333, 5798, 3949, 3056, 6285, 547]

# Candidate 2: به ترک آنکه حکایت کنان ز سر می‌گشت
# Token IDs: [1527, 1980, 194, 2521, 8306, 3811, 4106, 6515]

# Candidate 3: ولی نشنیدم که در میان انداخت
# Token IDs: [7650, 6894, 8333, 3056, 6285, 547]

# Candidate 4: که هر دو روی ندیدم به هیچ جای دگر
# Token IDs: [8333, 7400, 3358, 3765, 6791, 1527, 7530, 2220, 3423]

# Candidate 5: به هیچ وجه ندیدم که در جهان دیدم
# Token IDs: [1527, 7530, 7567, 6791, 8333, 3056, 2308, 3450]

# ============================================================
# Prompt 19: چه سود از آن‌که بدانی ولی عمل نکنی

# Generated Candidates:

# Candidate 1: که سر به کوی تو دادن همی دهند زیان
# Token IDs: [8333, 4106, 1527, 8370, 2096, 2977, 7482, 3351, 3963]

# Candidate 2: که هر چه درد بود از برای یار آید
# Token IDs: [8333, 7400, 8031, 3093, 1564, 343, 1086, 8680, 255]

# Candidate 3: که دوستی همه عمر از جهان نمی‌آید
# Token IDs: [8333, 3400, 7471, 5041, 343, 2308, 7014]

# Candidate 4: که از ازل به قیامت در آسمان آری
# Token IDs: [8333, 343, 346, 1527, 5509, 3056, 110, 75]

# Candidate 5: که هر چه مایه بگوید ز نیکوان آری
# Token IDs: [8333, 7400, 8031, 5659, 1714, 3811, 7372, 75]