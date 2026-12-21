"""
Stage 2, part 1: build the multi-relational word graph (offline, a few seconds).

Nodes   : every Word2Vec vocabulary word (same ids as the Word2Vec/LSTM vocabulary)
          + one node per concept domain (the '# --- name ---' sections of clusters.txt).
Relations (each word keeps its top-K neighbours per relation):
  cooc    : Skip-gram window co-occurrence, ranked by NPMI           (word  -> word)
  dep     : dependency-parser head/dependent pairs, ranked by NPMI   (word  -> word)
  rhyme   : last word of hemistich 1 <-> last word of hemistich 2    (word  -> word)
  family  : other members of the same hand-made family               (word  -> word)
  domain  : concept domain of the word's family                      (word  -> domain node)

--mode random keeps every word's neighbour counts but gives each word the neighbours of
ANOTHER random word. Training with it is the control experiment: if the real graph does not
beat the random graph, the gain is not coming from the relations.
"""
import argparse
import random
import re
from pathlib import Path

import numpy as np
import torch

RELATIONS = [          # name, neighbours kept per word
    ("cooc", 10),
    ("dep", 8),
    ("rhyme", 8),
    ("family", 12),
    ("domain", 2),
]
TOP_FREQUENT_BANNED = 100     # the most frequent words are never used as co-occurrence/dependency neighbours (hubs)
MIN_COUNT = {"cooc": 5, "dep": 3, "rhyme": 1}


def count_pairs(pairs, vocab_size, symmetric):
    arr = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    arr = arr[(arr[:, 0] != 0) & (arr[:, 1] != 0)]          # drop <unk>
    if symmetric:
        arr = np.concatenate([arr, arr[:, ::-1]])
    keys, counts = np.unique(arr[:, 0] * vocab_size + arr[:, 1], return_counts=True)
    return keys // vocab_size, keys % vocab_size, counts.astype(np.float64)


def npmi_scores(src, dst, counts, vocab_size):
    total = counts.sum()
    c_src = np.bincount(src, weights=counts, minlength=vocab_size)
    c_dst = np.bincount(dst, weights=counts, minlength=vocab_size)
    pmi = np.log(counts * total / (c_src[src] * c_dst[dst]))
    return pmi / -np.log(counts / total), c_src


def top_k(src, dst, score, k, banned):
    """returns {src: [(dst, score), ...]} with the k best destinations per source"""
    keep = ~np.isin(dst, list(banned)) if banned else np.ones(len(dst), bool)
    src, dst, score = src[keep], dst[keep], score[keep]
    order = np.lexsort((-score, src))
    result = {}
    for s, d, sc in zip(src[order], dst[order], score[order]):
        lst = result.setdefault(int(s), [])
        if len(lst) < k:
            lst.append((int(d), float(sc)))
    return result


def parse_clusters(path, word_to_id):
    """-> families [(domain_name, [word ids])], domain_names"""
    families, domain, domain_names = [], None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        m = re.match(r"#\s*-+\s*(.+?)\s*-+\s*$", line)
        if m:
            domain = m.group(1)
            if domain not in domain_names:
                domain_names.append(domain)
            continue
        if not line or line.startswith("#"):
            continue
        ids = [word_to_id[w] for w in dict.fromkeys(line.split()) if w in word_to_id and w != "<unk>"]
        if len(ids) >= 2:
            families.append((domain, ids))
    return families, domain_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default="saadi_embeddings_cross_cluster.pt")   # only word_to_id is used
    ap.add_argument("--cooc", default="graph/cooccurrence_pairs.pt")
    ap.add_argument("--syntax", default="graph/syntax_pairs.pt")
    ap.add_argument("--cross", default="graph/cross_pairs.pt")
    ap.add_argument("--clusters", default="graph/cluster.txt")
    ap.add_argument("--out", default="saadi_graph.pt")
    ap.add_argument("--mode", choices=["real", "random"], default="real")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    word_to_id = torch.load(args.embeddings)["word_to_id"]
    id_to_word = {i: w for w, i in word_to_id.items()}
    V = len(word_to_id)

    families, domain_names = parse_clusters(args.clusters, word_to_id)
    D = len(domain_names)
    N = V + D                       # nodes: words, then domains
    PAD = N                         # padding index of the neighbour tables
    print(f"Vocabulary: {V} | families: {len(families)} | domains: {D}")

    # ---- neighbour lists per relation ----
    neighbours = {}
    # word-word relations from pairs
    for name, path, symmetric in (("cooc", args.cooc, False), ("dep", args.syntax, True), ("rhyme", args.cross, False)):
        src, dst, cnt = count_pairs(torch.load(path), V, symmetric)
        keep = cnt >= MIN_COUNT[name]
        src, dst, cnt = src[keep], dst[keep], cnt[keep]
        if name == "rhyme":
            score, banned = cnt / cnt.max(), set()                       # rhyme: raw frequency, keep radif/self pairs
        else:
            score, c_src = npmi_scores(src, dst, cnt, V)
            banned = set(np.argsort(-c_src)[:TOP_FREQUENT_BANNED].tolist())
            score = np.clip(score, 0, 1)
        k = dict(RELATIONS)[name]
        neighbours[name] = top_k(src, dst, score, k, banned)

    # family / domain from clusters.txt
    family_lists, domain_lists = {}, {}
    for domain, ids in families:
        d_node = V + domain_names.index(domain)
        for w in ids:
            mates = family_lists.setdefault(w, [])
            mates += [x for x in ids if x != w and x not in mates]
            if d_node not in domain_lists.setdefault(w, []):
                domain_lists[w].append(d_node)
    k_fam, k_dom = dict(RELATIONS)["family"], dict(RELATIONS)["domain"]
    neighbours["family"] = {w: [(m, 1.0) for m in (rng.sample(ms, k_fam) if len(ms) > k_fam else ms)]
                            for w, ms in family_lists.items()}
    neighbours["domain"] = {w: [(d, 1.0) for d in ds[:k_dom]] for w, ds in domain_lists.items()}

    # ---- pack into fixed tables: row = word id, columns = slots of all relations ----
    slot_relation = []
    for r, (name, k) in enumerate(RELATIONS):
        slot_relation += [r] * k
    M = len(slot_relation)
    table = torch.full((V + 1, M), PAD, dtype=torch.long)      # row V stays empty (ids outside the vocabulary)
    weight = torch.zeros(V + 1, M)
    for r, (name, k) in enumerate(RELATIONS):
        start = slot_relation.index(r)
        for w, lst in neighbours[name].items():
            for j, (d, sc) in enumerate(lst):
                table[w, start + j] = d
                weight[w, start + j] = sc

    if args.mode == "random":
        perm = torch.randperm(V - 1, generator=torch.Generator().manual_seed(args.seed)) + 1   # keep row 0 (<unk>)
        table[1:V] = table[1:V][perm - 1]
        weight[1:V] = weight[1:V][perm - 1]
        print("RANDOM control graph: every word received the neighbours of another random word.")

    # ---- report ----
    print("\nCoverage (words with at least one neighbour) and average neighbours per covered word:")
    for r, (name, k) in enumerate(RELATIONS):
        cols = [i for i, rel in enumerate(slot_relation) if rel == r]
        has = (table[:V, cols] != PAD).sum(dim=1)
        covered = (has > 0).sum().item()
        print(f"  {name:7s} {covered:5d}/{V} ({100 * covered / V:4.1f}%)  avg {has[has > 0].float().mean().item():.1f}")

    print("\nExamples:")
    def name_of(n):
        return id_to_word[n] if n < V else f"[{domain_names[n - V]}]"
    for w in ("بلبل", "شمع", "سرو", "گل"):
        if w not in word_to_id:
            continue
        print(f"  {w}")
        for r, (rname, k) in enumerate(RELATIONS):
            cols = [i for i, rel in enumerate(slot_relation) if rel == r]
            ns = [name_of(n.item()) for n in table[word_to_id[w], cols] if n.item() != PAD]
            print(f"    {rname:7s}: {' '.join(ns)}")

    torch.save({
        "neighbors": table, "weights": weight,
        "slot_relation": torch.tensor(slot_relation),
        "relation_names": [n for n, _ in RELATIONS],
        "num_words": V, "num_domains": D, "num_nodes": N, "pad_index": PAD,
        "domain_names": domain_names, "mode": args.mode,
    }, args.out)
    print(f"\nSaved {args.out} ({args.mode})")


if __name__ == "__main__":
    main()
# Vocabulary: 9068 | families: 70 | domains: 12

# Coverage (words with at least one neighbour) and average neighbours per covered word:
#   cooc      565/9068 ( 6.2%)  avg 2.9
#   dep       794/9068 ( 8.8%)  avg 2.4
#   rhyme    4835/9068 (53.3%)  avg 2.6
#   family    547/9068 ( 6.0%)  avg 7.7
#   domain    547/9068 ( 6.0%)  avg 1.0

# Examples:
#   بلبل
#     cooc   : 
#     dep    : خوشگوی سحری هیچ
#     rhyme  : ارادت درآورد دوامی می‌نهفتم گل گوی
#     family : بلبلان مرغ مرغان ناله کبوتر زاغ همای
#     domain : [nature]
#   شمع
#     cooc   : پروانه مجلس
#     dep    : مجلس وار
#     rhyme  : جمع آوری دوست نیست
#     family : پروانه آتش سوز دود چراغ سوختن بسوخت
#     domain : [love]
#   سرو
#     cooc   : خرامان سهی بستانی قامت بلند بالای روان چمن قد بستان
#     dep    : بلند خرامان سهی بستانی روان روانی فراز کدام
#     rhyme  : اوست داری می‌کند نیست
#     family : سروی قامت قد بالای شمشاد سروبالا خرامان
#     domain : [the beloved: beauty]
#   گل
#     cooc   : سوری سنبل اندام خندان آدم خار بوستان لاله خر بستان
#     dep    : سوری برگ سرخ خندان شکفت درخت رویش اندام
#     rhyme  : دل خجل ! آن‌ها برگردد بلبل تحول تنگدل
#     family : نرگس لاله بستان گلستان سبز ارغوان چمن سنبل باغ لاله‌زار گلبن گلزار
#     domain : [nature]

# Saved saadi_graph.pt (real)

# Vocabulary: 8755 | families: 173 | domains: 32

# Coverage (words with at least one neighbour) and average neighbours per covered word:
#   cooc      878/8755 (10.0%)  avg 3.0
#   dep      1100/8755 (12.6%)  avg 2.5
#   rhyme    5089/8755 (58.1%)  avg 3.0
#   family    791/8755 ( 9.0%)  avg 8.7
#   domain    791/8755 ( 9.0%)  avg 1.4

# Examples:
#   بلبل
#     cooc   : باغ هزار
#     dep    : خوشگوی سحری بنال دستان عاشق هیچ باغ
#     rhyme  : آمد ارادت است خواهد_شد دارد درآورد دوامی می‌نهفتم
#     family : بلبلان مرغ مرغان ناله کبوتر زاغ همای هزار قمری باز طوطی کبک
#     domain : [nature] [nature and garden]
#   شمع
#     cooc   : پروانه مجلس
#     dep    : جمع وار مجلس
#     rhyme  : جمع است شمع نکرد گرفت آوری بسوخت تو
#     family : پروانه آتش سوز دود چراغ سوختن بسوخت سوخت نار
#     domain : [love] [the lover, longing, the reed]
#   سرو
#     cooc   : سهی خرامان بستانی قامت قامتت بلند اندام بالای آزاد روان
#     dep    : خرامان بستانی بلند سهی روانی روان آزاد کدام
#     rhyme  : اوست برخاست داری می‌کند نیست
#     family : درخت سروی خرامان شاخ بید قامت سروبالا بالای صنوبر برگ خرام قد
#     domain : [the beloved: beauty] [nature and garden]
#   گل
#     cooc   : شکفت سوری سنبل نسرین اندام جزو سبزه نقاب سرخ خندان
#     dep    : سوری بی‌خار نقاب خندان شکفت اندام برگ موسم
#     rhyme  : دل خجل دهل مل ! آن‌ها برگردد بلبل
#     family : شاخ نرگس لاله بوی بستان گلستان درخت بنفشه نسرین خار ارغوان سبزه
#     domain : [nature] [nature and cosmos]

# Saved saadi_graph.pt (real)