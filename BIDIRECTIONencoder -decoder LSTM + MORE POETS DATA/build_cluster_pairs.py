
import random
import itertools
import torch

CLUSTERS_PATHS = ["saadicluster.txt", "hafez_clusters.txt", "molavi_clusters.txt"]   # ? one family file per poet
EMBEDDINGS_PATH = "saadi_embeddings_cross_cluster.pt"   # only used for word_to_id; must hold the SAME vocabulary the Word2Vec script uses
HELDOUT_FRACTION = 0.2
SEED = 42


def main():
    word_to_id = torch.load(EMBEDDINGS_PATH)["word_to_id"]
    families, skipped = [], []

    for path in CLUSTERS_PATHS:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                words = list(dict.fromkeys(line.split()))       
                known = [w for w in words if w in word_to_id and w != "<unk>"]
                skipped += [w for w in words if w not in word_to_id]
                if len(known) >= 3:                              
                    families.append(known)

    print(f"Families: {len(families)}")
    print(f"Words not in vocab (ignored): {len(set(skipped))} {sorted(set(skipped))[:20]}")

    rng = random.Random(SEED)
    train, heldout = [], []
    word_family = {}
    for fid, fam in enumerate(families):

        for w in fam:
            word_family.setdefault(word_to_id[w], []).append(fid)

        pairs = list(itertools.combinations(fam, 2))

        rng.shuffle(pairs)

        n_held = max(1, int(len(pairs) * HELDOUT_FRACTION))

        for a, b in pairs[:n_held]:
            heldout.append((word_to_id[a], word_to_id[b]))
            
        for a, b in pairs[n_held:]:
            train += [(word_to_id[a], word_to_id[b]), (word_to_id[b], word_to_id[a])]

    
    train_set = set(train)
    heldout = [p for p in heldout if p not in train_set and (p[1], p[0]) not in train_set]

    torch.save(train, "cluster_pairs_train.pt")
    torch.save(heldout, "cluster_pairs_heldout.pt")
    torch.save(word_family, "cluster_ids.pt")
    print(f"Train pairs (directed): {len(train)}")
    print(f"Held-out pairs (undirected): {len(heldout)}")


if __name__ == "__main__":
    main()
