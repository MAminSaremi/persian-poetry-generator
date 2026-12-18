"""
Stage 2, part 2: a simple Relation-aware Attention over the word graph.

For every decoder step the query is the decoder hidden state. The candidates are the graph
neighbours of the words of the source hemistich (cooc, dep, family, domain from every source word;
rhyme only from the LAST source word, because only the end of the first hemistich decides the rhyme).
Each candidate = node vector + relation vector. Output G_t is gated, so the model can ignore the graph.

Plain scaled dot-product scores (no GAT): the simple version first, more complex layers only if this helps.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationAwareAttention(nn.Module):
    def __init__(self, graph, word_vectors, hidden_dim, dropout=0.1, freeze_words=True):
        """
        graph        : dict loaded from saadi_graph.pt
        word_vectors : (num_words, emb_dim) Word2Vec vectors, used to initialise the word nodes
        hidden_dim   : decoder hidden size (query size and output size)
        """
        super().__init__()
        self.V = graph["num_words"]
        self.D = graph["num_domains"]
        self.pad = graph["pad_index"]
        emb_dim = word_vectors.size(1)

        self.register_buffer("neighbors", graph["neighbors"])              # (V+1, M)
        self.register_buffer("weights", graph["weights"])                  # (V+1, M)
        self.register_buffer("slot_relation", graph["slot_relation"])      # (M,)
        rhyme = graph["relation_names"].index("rhyme")
        self.register_buffer("rhyme_slots", (graph["slot_relation"] == rhyme))

        words = word_vectors[: self.V].clone().detach()
        if freeze_words:
            self.register_buffer("word_nodes", words)
        else:
            self.word_nodes = nn.Parameter(words)
        self.domain_nodes = nn.Parameter(torch.randn(self.D, emb_dim) * 0.05)
        self.register_buffer("pad_node", torch.zeros(1, emb_dim))
        self.relation_emb = nn.Embedding(len(graph["relation_names"]), emb_dim)

        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.value = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.null_key = nn.Parameter(torch.zeros(hidden_dim))              # "no useful neighbour" option
        self.null_value = nn.Parameter(torch.zeros(hidden_dim))
        self.edge_scale = nn.Parameter(torch.zeros(1))                     # how much the edge weight counts
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(hidden_dim)

    def forward(self, decoder_output, source, source_mask):
        """
        decoder_output : (B, T, H)   source : (B, S) word ids   source_mask : (B, S) True = real token
        returns G (B, T, H) and the attention weights (B, T, C+1) (last column = null candidate)
        """
        B, S = source.shape
        rows = torch.where(source < self.V, source, torch.full_like(source, self.V))   # ids outside the vocabulary -> empty row
        nb = self.neighbors[rows]                                           # (B, S, M)
        w = self.weights[rows]
        valid = (nb != self.pad) & source_mask.unsqueeze(-1)

        lengths = source_mask.sum(dim=1)
        is_last = torch.arange(S, device=source.device).unsqueeze(0) == (lengths - 1).unsqueeze(1)   # (B, S)
        valid = valid & (~self.rhyme_slots.view(1, 1, -1) | is_last.unsqueeze(-1))                   # rhyme: last word only

        M = nb.size(-1)
        nb, w, valid = nb.reshape(B, S * M), w.reshape(B, S * M), valid.reshape(B, S * M)
        rel = self.slot_relation.view(1, 1, M).expand(B, S, M).reshape(B, S * M)

        table = torch.cat([self.word_nodes, self.domain_nodes, self.pad_node], dim=0)
        cand = F.embedding(nb, table) + self.relation_emb(rel)             # (B, C, E)
        cand = self.dropout(cand)

        keys = torch.cat([self.key(cand), self.null_key.expand(B, 1, -1)], dim=1)        # (B, C+1, H)
        values = torch.cat([self.value(cand), self.null_value.expand(B, 1, -1)], dim=1)
        q = self.query(decoder_output)                                      # (B, T, H)

        scores = torch.bmm(q, keys.transpose(1, 2)) * self.scale            # (B, T, C+1)
        scores[:, :, :-1] = scores[:, :, :-1] + self.edge_scale * w.unsqueeze(1)
        mask = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=valid.device)], dim=1)
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))      # the null slot is always valid -> no NaN
        attn = F.softmax(scores, dim=-1)
        context = torch.bmm(attn, values)                                   # (B, T, H)

        gate = torch.sigmoid(self.gate(torch.cat([decoder_output, context], dim=-1)))
        return gate * context, attn
