[AI Engineer from scratch](../../../README.md) / [Inside an LLM](../README.md)

# Tokenization: build a BPE

How text becomes numbers, and why Italian costs more than English.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/05-tokenization-bpe/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/tokenization-bpe)

## Why you need it

The tokenizer is the only part of an LLM that is not a neural network, and it causes a surprising share of the oddities: spelling mistakes, shaky arithmetic, different costs across languages. You pay per token, context is measured in tokens, limits are in tokens. It pays to know what they are.

## How it works

Splitting by word gives an endless vocabulary, splitting by character gives very long sequences. **Byte Pair Encoding** sits in between: it starts from bytes and repeatedly merges the most frequent adjacent pair. Common sequences become a single token, rare ones stay in pieces.

Training yields an ordered list of merges. Encoding new text means reapplying them in the same order. Decoding means concatenating the bytes of each token.

## Build it

A complete tokenizer. We train it on English text and measure what the same sentence costs in Italian.

```python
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
```

Run it: `python learn.py run 5`. On a laptop CPU it prints (times will differ):

```text
 30 chars ->  16 tokens   the cost depends on the tokens
 26 chars ->  18 tokens   il costo dipende dai token
  9 chars ->  13 tokens   perché? 🚀
```

## In production

Always use the tokenizer of the model you call: they are not compatible. To estimate costs, count tokens on a real sample of your documents rather than relying on rules of thumb, especially with non-English text, code and tables. Industrial tokenizers first split text with a regular expression, so a merge never crosses the boundary between a word and punctuation.

## Where it breaks

- **Trailing spaces in a prompt.** The space is often part of the next token: leaving one at the end puts the model in a situation it rarely saw.
- **Cutting by characters.** Truncating text in the middle of a token or a UTF-8 character introduces corrupted symbols.
- **Special tokens in user input.** If user text can contain role markers, it can pretend to be the system.

## Exercise: Special tokens and streaming

Two details every real tokenizer has to get right. Special tokens such as `<|end|>` must be recognised only when **you** allow them, never when they appear in user text. And while streaming, a token can end halfway through an emoji: you must wait for the missing bytes.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 5
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Train your BPE on a public-domain Italian book and an English one, separately. **Done when** you have a table with bytes per token for each tokenizer on both languages and can explain the gap.

## Check your understanding

**1. Why does an LLM miscount the letters in a word?**

- **A.** It does not know the word
- **B.** It sees tokens, not characters
- **C.** The temperature is too high

<details>
<summary>Answer</summary>

**B.** The word arrives as one or a few ids: the letters are not directly visible.

</details>

**2. Starting from bytes instead of characters lets you…**

- **A.** never meet an unknown token
- **B.** get shorter sequences
- **C.** skip training

<details>
<summary>Answer</summary>

**A.** Any text, emoji included, is a sequence of 256 possible bytes.

</details>

## Go deeper

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
- [Andrej Karpathy: minbpe](https://github.com/karpathy/minbpe)

---

[← 4. A complete neural network in NumPy](../../01-the-foundations-that-matter/04-neural-network/README.md) &nbsp;·&nbsp; [6. Embeddings: meaning as position →](../06-embeddings/README.md)
