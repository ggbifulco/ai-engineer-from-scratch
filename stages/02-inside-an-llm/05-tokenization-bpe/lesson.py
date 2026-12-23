"""Tokenization: build a BPE

How text becomes numbers, and why Italian costs more than English.
https://futureintelligence.space/academy/paths/ai-engineer/tokenization-bpe
"""
from collections import Counter

class BPE:
    def __init__(self): self.merges, self.vocab = {}, {i: bytes([i]) for i in range(256)}

    @staticmethod
    def _merge(ids, pair, new):
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                out.append(new); i += 2
            else:
                out.append(ids[i]); i += 1
        return out

    def train(self, text, n_merges):
        ids = list(text.encode("utf-8"))
        for new in range(256, 256 + n_merges):
            pairs = Counter(zip(ids, ids[1:]))
            if not pairs: break
            pair = pairs.most_common(1)[0][0]
            self.merges[pair] = new
            self.vocab[new] = self.vocab[pair[0]] + self.vocab[pair[1]]
            ids = self._merge(ids, pair, new)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            # apply the earliest-learned merge that is available
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges: break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

corpus = ("the model reads the text and the text becomes tokens. "
          "the cost of the request depends on the number of tokens in the request. ") * 20
tok = BPE(); tok.train(corpus, 120)

for s in ["the cost depends on the tokens", "il costo dipende dai token", "perché? 🚀"]:
    ids = tok.encode(s)
    assert tok.decode(ids) == s                     # lossless, even on unseen text
    print(f"{len(s):3d} chars -> {len(ids):3d} tokens   {s}")
