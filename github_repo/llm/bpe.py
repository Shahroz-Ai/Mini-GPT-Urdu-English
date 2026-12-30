"""Byte-level BPE from scratch. Lossless for any valid Unicode string."""
import json, re
from collections import Counter

# Each chunk is a word with its leading whitespace; merges never cross chunks.
CHUNK = re.compile(r"\s*\S+|\s+")
EOT = "<|endoftext|>"

def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return out

class BPETokenizer:
    def __init__(self, merges=()):
        self.merges = [tuple(m) for m in merges]
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.ranks = {p: 256 + i for i, p in enumerate(self.merges)}
        self.eot_id = len(self.vocab)          # special token is the last id
        self.cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab) + 1

    @classmethod
    def train(cls, text, vocab_size=2000):
        counts = Counter(CHUNK.findall(text))
        words = [list(w.encode("utf-8")) for w in counts]
        freqs = list(counts.values())
        pairs, where = Counter(), {}
        for i, w in enumerate(words):
            for p in zip(w, w[1:]):
                pairs[p] += freqs[i]
                where.setdefault(p, set()).add(i)
        merges = []
        while len(merges) < vocab_size - 257:  # 256 bytes + 1 special
            if not pairs:
                break
            best = max(pairs, key=lambda p: (pairs[p], p))  # deterministic ties
            if pairs[best] < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            for i in list(where.pop(best)):    # update only affected words
                old = words[i]
                new = merge(old, best, new_id)
                if len(new) == len(old):
                    continue
                for p in zip(old, old[1:]):
                    pairs[p] -= freqs[i]
                for p in zip(new, new[1:]):
                    pairs[p] += freqs[i]
                    where.setdefault(p, set()).add(i)
                words[i] = new
            pairs = +pairs                     # drop zero counts
        return cls(merges)

    def _encode_chunk(self, chunk):
        if chunk not in self.cache:
            ids = list(chunk.encode("utf-8"))
            while len(ids) > 1:
                pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
                if pair not in self.ranks:
                    break
                ids = merge(ids, pair, self.ranks[pair])
            self.cache[chunk] = ids
        return self.cache[chunk]

    def encode(self, text):
        return [i for c in CHUNK.findall(text) for i in self._encode_chunk(c)]

    def decode(self, ids):
        data = b"".join(self.vocab[i] for i in ids if i != self.eot_id)
        return data.decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["merges"])
