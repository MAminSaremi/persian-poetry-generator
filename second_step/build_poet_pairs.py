
from collections import Counter
from pathlib import Path
import torch
from hazm import Normalizer, WordTokenizer

SAADI_PATH = Path("saadi_clean.txt")                     
VOCAB_CHECKPOINT = Path("word2vec_checkpoint_cross_cluster.pt")   
POETS = {"hafez": Path("hafez_train.txt"), "molavi": Path("molavi_train.txt")}
WINDOWSIZE = 3
MIN_FREQ = 2
BUILD_SYNTAX = True      
SAVE_EVERY = 500         

normalizer = Normalizer()
tokenizer = WordTokenizer()


def tokenize(text):
    return tokenizer.tokenize(normalizer.normalize(text))


def load_word_to_id():
    
    if VOCAB_CHECKPOINT.exists():
        word_to_id = torch.load(VOCAB_CHECKPOINT)["word_to_id"]
        print(f"Vocabulary loaded from {VOCAB_CHECKPOINT}: {len(word_to_id)} words")
        return word_to_id
    
    lines = [l.strip() for l in SAADI_PATH.open(encoding="utf-8") if l.strip()]
    lines = [l for l in lines if not l.startswith("number of beyts:")]

    train_lines = lines[:int(len(lines) * 0.9)]

    count = Counter(w for l in train_lines for w in tokenize(l))
    vocab = ["<unk>"] + sorted(w for w, c in count.items() if c >= MIN_FREQ)

    return {w: i for i, w in enumerate(vocab)}


def cooccurrence(lines, word_to_id):
    
    ids = [word_to_id.get(w, 0) for l in lines for w in tokenize(l)]
    pairs = []
    for i, c in enumerate(ids):
        if c == 0:
            continue
        for j in range(max(0, i - WINDOWSIZE), min(len(ids), i + WINDOWSIZE + 1)):
            if i != j and ids[j] != 0:
                pairs.append((c, ids[j]))
    return pairs


def rhyme(lines, word_to_id):
    
    pairs = []
    for i in range(0, len(lines) - 1, 2):
        a = [word_to_id.get(w, 0) for w in tokenize(lines[i])]
        b = [word_to_id.get(w, 0) for w in tokenize(lines[i + 1])]
        if a and b and a[-1] != 0 and b[-1] != 0:
            pairs += [(a[-1], b[-1]), (b[-1], a[-1])]
    return pairs


def syntax(name, lines, word_to_id):
    from hazm import POSTagger, DependencyParser
    from tqdm import tqdm
    tagger = POSTagger(repo_id="roshan-research/hazm-postagger", model_filename="pos_tagger.model")
    parser = DependencyParser(tagger=tagger, lemmatizer=None, repo_id="roshan-research/hazm-dependency-parser",
                              model_filename="langModel.mco")
    partial = Path(f"{name}_syntax_partial.pt")
    pairs, start = [], 0

    if partial.exists():
        state = torch.load(partial)
        pairs, start = state["pairs"], state["next_line"]
        print(f"{name}: resuming the syntax pairs from line {start}")
        
    for idx in tqdm(range(start, len(lines)), desc=f"Parsing {name}", unit="mesra", initial=start, total=len(lines)):
        words = tokenize(lines[idx])
        if words:
            try:
                graph = parser.parse(words)
                for node in graph.nodes.values():
                    head = node["head"]
                    if head is not None and head != 0:
                        h = word_to_id.get(graph.nodes[head]["word"], 0)
                        d = word_to_id.get(node["word"], 0)
                        if h != 0 and d != 0:
                            pairs.append((h, d))
            except RuntimeError:
                print(f"Parser failed for line: {lines[idx][:80]}")
        if (idx + 1) % SAVE_EVERY == 0:
            torch.save({"pairs": pairs, "next_line": idx + 1}, partial)
    return pairs


def main():
    word_to_id = load_word_to_id()
    id_to_word = {i: w for w, i in word_to_id.items()}

    for name, path in POETS.items():

        lines = [l.strip() for l in path.open(encoding="utf-8") if l.strip()]
        assert len(lines) % 2 == 0, f"{path}: odd number of lines ({len(lines)})"

        cooc, cross = cooccurrence(lines, word_to_id), rhyme(lines, word_to_id)

        tokens = sum(len(tokenize(l)) for l in lines)
        known = sum(1 for l in lines for w in tokenize(l) if w in word_to_id)

        print(f"{name}: {len(lines)} lines | tokens in vocab {known / tokens:.1%} | "
              f"cooc {len(cooc)} | rhyme {len(cross)} | max id {max(max(p) for p in cooc)}")
        print("   sample:", [(id_to_word[a], id_to_word[b]) for a, b in cooc[2000:2006]])
        assert max(max(p) for p in cooc + cross) < len(word_to_id)

        torch.save(cooc, f"{name}_cooccurrence_pairs.pt")
        torch.save(cross, f"{name}_cross_pairs.pt")

        if BUILD_SYNTAX:
            dep = syntax(name, lines, word_to_id)
            assert max(max(p) for p in dep) < len(word_to_id)
            torch.save(dep, f"{name}_syntax_pairs.pt")
            print(f"{name}: syntax pairs {len(dep)}")


if __name__ == "__main__":
    main()
# ot element.ez:   0%|                                                                                               | 0/7700 [00:00<?, ?mesra/s]
#   warnings.warn(
# Reconstruction complete: |                                                                                        |  0.00B /  0.00B            
# Download complete:                                                                                                         |  0.00B            
# Parsing hafez: 100%|██████████████████████████████████████████████████████████████████████████████████| 7700/7700 [4:40:26<00:00,  2.19s/mesra]
# hafez: syntax pairs 34343
# molavi: 8000 lines | tokens in vocab 85.9% | cooc 230642 | rhyme 5346 | max id 8754███████████████████| 7700/7700 [4:40:26<00:00,  2.21s/mesra]
#    sample: [('نخوت', 'ما'), ('نخوت', 'ای'), ('نخوت', 'دوای'), ('نخوت', 'و'), ('نخوت', 'ناموس'), ('نخوت', 'ما')]
# Parsing molavi: 100%|█████████████████████████████████████████████████████████████████████████████████| 8000/8000 [4:52:04<00:00,  2.19s/mesra]
# molavi: syntax pairs 27282
