"""Работа 1 заочного отделения. Задание: part-time/assignments/01/README.md в репозитории курса.

Запуск: python pt01/run.py, для CI python pt01/run.py --fast.
Артефакты bigram.json и bpe.json пишутся в pt01/artifacts/.
"""
import argparse
import json
import math
import random
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS = HERE / "corpus.txt"
URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
SEED = 42


# ---------------------------------------------------------------- 1. корпус

def load_words() -> list[str]:
    if not CORPUS.exists():
        urllib.request.urlretrieve(URL, CORPUS)
    raw = CORPUS.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1251")
    text = text.lower().replace("ё", "е")
    return WORD_RE.findall(text)


# ---------------------------------------------------------------- 2. биграммная модель

class BigramLM:
    """P(w|v) = (c(v,w) + alpha) / (c(v) + alpha*V). Обучение это подсчет."""

    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha

    def fit(self, words: list[str]) -> "BigramLM":
        self.unigram = Counter(words)                 # c(v)
        self.bigram = defaultdict(Counter)            # c(v, w)
        for v, w in zip(words, words[1:]):
            self.bigram[v][w] += 1
        self.vocab = sorted(self.unigram)
        self.V = len(self.vocab)
        return self

    def prob(self, v: str, w: str) -> float:
        return (self.bigram[v][w] + self.alpha) / (self.unigram[v] + self.alpha * self.V)

    def logprob(self, words: list[str]) -> float:
        # первое слово не оцениваем: у него нет предыдущего
        return sum(math.log(self.prob(v, w)) for v, w in zip(words, words[1:]))

    def perplexity(self, words: list[str]) -> float:
        return math.exp(-self.logprob(words) / (len(words) - 1))

    def generate(self, start: str, n_words: int = 30, temperature: float = 1.0, rng=random) -> str:
        out = [start]
        for _ in range(n_words - 1):
            row = self.bigram[out[-1]]
            if not row:                                # у слова не было продолжений
                break
            cand = list(row)
            # p^(1/T) с перенормировкой; доли пропорциональны счетчикам, сглаживание
            # для генерации не нужно (иначе выпадали бы случайные слова словаря)
            weights = [row[w] ** (1.0 / temperature) for w in cand]
            out.append(rng.choices(cand, weights=weights)[0])
        return " ".join(out)


# ---------------------------------------------------------------- 6. BPE

def train_bpe(word_counts: Counter, num_merges: int, min_freq: int) -> list[tuple[str, str]]:
    # словарь: слово как кортеж символов + </w> -> частота
    vocab = {tuple(w) + ("</w>",): c for w, c in word_counts.items() if c >= min_freq}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for sym, c in vocab.items():
            for p in zip(sym, sym[1:]):
                pairs[p] += c
        if not pairs:
            break
        best = max(pairs, key=pairs.get)               # самая частая пара
        merges.append(best)
        a, b = best
        new_vocab = {}
        for sym, c in vocab.items():                   # сливаем ее везде
            out, i = [], 0
            while i < len(sym):
                if i < len(sym) - 1 and sym[i] == a and sym[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            new_vocab[tuple(out)] = c
        vocab = new_vocab
    return merges


def bpe_encode(word: str, ranks: dict) -> list[str]:
    """Применение по рангам: на каждом шаге сливается пара с наименьшим номером."""
    sym = list(word) + ["</w>"]
    while len(sym) > 1:
        ranked = [(ranks[p], i) for i, p in enumerate(zip(sym, sym[1:])) if p in ranks]
        if not ranked:
            break
        _, i = min(ranked)
        sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2:]
    return sym


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    rng = random.Random(SEED)

    # 1
    words = load_words()
    split = int(len(words) * 0.9)
    train, val = words[:split], words[split:]
    counts = Counter(train)
    print(f"слов {len(words)}, обучающих {len(train)}, словарь {len(counts)}")

    # 2-3
    lm = BigramLM(alpha=0.01).fit(train)
    generation = []
    for t in (0.5, 1.0, 2.0):
        for start in ("князь", "она"):
            generation.append({"temperature": t, "start": start,
                               "text": lm.generate(start, 30, t, rng)})

    # 4
    sentence = val[:12]
    shuffled = sentence[:]
    rng.shuffle(shuffled)
    unseen = sum(1 for v, w in zip(sentence, sentence[1:]) if lm.bigram[v][w] == 0)
    likelihood = {
        "sentence": " ".join(sentence), "shuffled": " ".join(shuffled), "alpha": 0.01,
        "logprob_sentence": round(lm.logprob(sentence), 2),
        "logprob_shuffled": round(lm.logprob(shuffled), 2),
        "unseen_pairs_in_sentence": unseen,
    }

    # 5
    perplexity = {}
    for a in (1, 0.1, 0.01):
        lm.alpha = a
        perplexity[str(a)] = round(lm.perplexity(val), 1)
    lm.alpha = 0.01
    print("перплексия", perplexity)

    bigram = {
        "corpus": URL, "words": len(words), "train_words": len(train), "val_words": len(val),
        "vocab_size": len(counts),
        "top20": [[w, c] for w, c in counts.most_common(20)],
        "perplexity": perplexity, "likelihood": likelihood, "generation": generation,
    }
    (ARTIFACTS / "bigram.json").write_text(json.dumps(bigram, ensure_ascii=False, indent=1), encoding="utf-8")

    # 6
    all_counts = Counter(words)
    num_merges = 200 if args.fast else 1500
    merges = train_bpe(all_counts, num_merges, min_freq=5 if args.fast else 2)
    ranks = {p: i for i, p in enumerate(merges)}
    n_tokens = sum(len(bpe_encode(w, ranks)) * c for w, c in all_counts.items())
    n_chars = sum(len(w) * c for w, c in all_counts.items())
    symbols = set(ch for w in all_counts for ch in w) | {"</w>"}
    bpe = {
        "num_merges": len(merges),
        "vocab_size": len(symbols) + len(set(a + b for a, b in merges)),
        "merges": [list(p) for p in merges],
        "stats": {
            "chars": n_chars, "words": len(words), "tokens_bpe": n_tokens,
            "tokens_per_word": round(n_tokens / len(words), 3),
            "compression_vs_chars": round(n_chars / n_tokens, 3),
            "examples": {w: bpe_encode(w, ranks) for w in
                         ("наполеон", "сказала", "неудовольствие", "князь", "андрей")},
        },
    }
    bpe["examples"] = bpe["stats"]["examples"]  # тесты читают examples с верхнего уровня
    (ARTIFACTS / "bpe.json").write_text(json.dumps(bpe, ensure_ascii=False, indent=1), encoding="utf-8")
    print("BPE", {k: v for k, v in bpe["stats"].items() if k != "examples"})


if __name__ == "__main__":
    main()
