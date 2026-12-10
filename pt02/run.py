"""Работа 2 заочного отделения. Задание: part-time/assignments/02/README.md в репозитории курса.

Запуск: python pt02/run.py, для CI python pt02/run.py --fast.
Слияния BPE берутся из pt01/artifacts/bpe.json.
"""
import argparse
import csv
import json
import math
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
BPE = HERE.parent / "pt01" / "artifacts" / "bpe.json"
CORPUS = HERE / "corpus.txt"
URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
SEED = 0
PROMPT = "князь андрей"


# ---------------------------------------------------------------- 1. данные и токенизатор

def load_words() -> list[str]:
    src = HERE.parent / "pt01" / "corpus.txt"        # если первая работа уже скачала
    path = src if src.exists() else CORPUS
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1251")
    return WORD_RE.findall(text.lower().replace("ё", "е"))


class Tokenizer:
    """Мой BPE из первой работы: слияния применяются по рангам."""

    def __init__(self, merges: list[list[str]], words: list[str]):
        self.ranks = {tuple(p): i for i, p in enumerate(merges)}
        base = sorted(set("".join(set(words)))) + ["</w>"]
        merged = list(dict.fromkeys(a + b for a, b in merges))
        self.itos = list(dict.fromkeys(base + merged))
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.cache = {}

    def encode_word(self, word: str) -> list[int]:
        if word not in self.cache:
            sym = list(word) + ["</w>"]
            while len(sym) > 1:
                ranked = [(self.ranks[p], i) for i, p in enumerate(zip(sym, sym[1:])) if p in self.ranks]
                if not ranked:
                    break
                _, i = min(ranked)
                sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2:]
            self.cache[word] = [self.stoi[s] for s in sym]
        return self.cache[word]

    def encode(self, words: list[str]) -> list[int]:
        return [t for w in words for t in self.encode_word(w)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids).replace("</w>", " ").strip()


# ---------------------------------------------------------------- 2. модель

class CausalSelfAttention(nn.Module):
    """softmax(Q K^T / sqrt(d_head) + маска) V, несколько голов."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.h, self.dh = n_heads, d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, D = x.shape
        # (B, T, D) -> (B, heads, T, d_head)
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(B, T, self.h, self.dh).transpose(1, 2)
        v = self.v(x).view(B, T, self.h, self.dh).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)          # (B, h, T, T)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))               # нельзя смотреть вправо
        att = F.softmax(scores, dim=-1)
        y = att @ v                                                    # (B, h, T, d_head)
        y = y.transpose(1, 2).contiguous().view(B, T, D)               # склеиваем головы
        return self.out(y)


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.att = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x):
        x = x + self.att(self.ln1(x))   # остаточная связь
        x = x + self.ff(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_layers=4, n_heads=4, d_ff=512, context=128):
        super().__init__()
        self.context = context
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(context, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        # инициализация стандартная из torch: с normal(0.02) модель дольше сидела на плато ~6.6

    def forward(self, idx):                        # idx: (B, T)
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))               # (B, T, vocab)


def loss_fn(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))


# ---------------------------------------------------------------- 5. генерация

@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens, temperature=1.0, top_p=None, gen=None):
    model.eval()
    ids = tok.encode(prompt.split())
    new = []
    for _ in range(max_new_tokens):
        ctx = torch.tensor([(ids + new)[-model.context:]])
        logits = model(ctx)[0, -1]                 # логиты последней позиции
        if temperature == 0:
            nxt = int(logits.argmax())             # жадный выбор
        else:
            logits = logits / temperature
            if top_p is not None:
                probs = F.softmax(logits, dim=-1)
                sp, si = probs.sort(descending=True)
                cum = sp.cumsum(0)
                # наименьший набор с суммой >= p: выкидываем токены, до которых сумма уже >= p
                drop = (cum - sp) >= top_p
                logits = logits.clone()
                logits[si[drop]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=gen))
        new.append(nxt)
    model.train()
    return new


def first_repeat(ids, n=4):
    seen = set()
    for i in range(n, len(ids) + 1):
        g = tuple(ids[i - n:i])
        if g in seen:
            return i - n
        seen.add(g)
    return None


# ---------------------------------------------------------------- 6. сравнение

@torch.no_grad()
def nats_tiny(model, ids, context):
    """Сумма -log P по всем токенам кроме первого, скользящее окно со сдвигом context/2."""
    model.eval()
    total, n, stride = 0.0, 0, context // 2
    scored_to = 1
    start = 0
    while scored_to < len(ids):
        end = min(start + context, len(ids))
        x = torch.tensor([ids[start:end - 1]])
        y = torch.tensor(ids[start + 1:end])
        lp = F.log_softmax(model(x)[0], dim=-1).gather(1, y[:, None])[:, 0]
        k = scored_to - (start + 1)                # уже оцененные позиции пропускаем
        total -= float(lp[k:].sum())
        n += len(lp) - k
        scored_to = end
        start += stride
    model.train()
    return total, n


def nats_bigram(train_words, test_words, alpha=0.01):
    uni = Counter(train_words)
    bi = defaultdict(Counter)
    for v, w in zip(train_words, train_words[1:]):
        bi[v][w] += 1
    V = len(uni)
    total = -sum(math.log((bi[v][w] + alpha) / (uni[v] + alpha * V)) for v, w in zip(test_words, test_words[1:]))
    return total, len(test_words) - 1


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    ap.add_argument("--bpe", type=Path, default=BPE)
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)

    steps, batch, every = (200, 16, 25) if args.fast else (2000, 32, 100)
    sample_steps = [0, 50, 100, steps] if args.fast else [0, 100, 500, steps]
    n_new = 40 if args.fast else 80
    eval_words = 300 if args.fast else 2000
    context = 128
    lr = 3e-3 if args.fast else 1e-3  # в --fast всего 200 шагов, нужен шаг побольше

    # 1
    words = load_words()
    split = int(len(words) * 0.9)
    train_w, val_w = words[:split], words[split:]
    merges = json.loads(args.bpe.read_text(encoding="utf-8"))["merges"]
    tok = Tokenizer(merges, words)
    train_ids = torch.tensor(tok.encode(train_w))
    val_ids = torch.tensor(tok.encode(val_w))
    V = len(tok.itos)
    print(f"токенов: train {len(train_ids)}, val {len(val_ids)}, словарь {V}")

    # 2
    model = TinyGPT(V, 128, 4, 4, 512, context)
    n_params = sum(p.numel() for p in model.parameters())
    print("параметров", n_params)

    # 3
    def get_batch(data, bs, g):
        ix = torch.randint(len(data) - context - 1, (bs,), generator=g)
        x = torch.stack([data[i:i + context] for i in ix])
        y = torch.stack([data[i + 1:i + context + 1] for i in ix])
        return x, y

    vg = torch.Generator().manual_seed(123)
    val_x, val_y = get_batch(val_ids, 20, vg)      # 20 фиксированных окон

    @torch.no_grad()
    def val_loss():
        model.eval()
        l = float(loss_fn(model, val_x, val_y))
        model.train()
        return l

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    curve, samples, run_losses = [], [], []
    bg = torch.Generator().manual_seed(SEED)
    t0 = time.time()
    for step in range(steps + 1):
        if step in sample_steps:
            s = generate(model, tok, PROMPT, 60, 0.8, gen=gen)
            samples.append({"step": step, "text": PROMPT + " " + tok.decode(s)})
        x, y = get_batch(train_ids, batch, bg)
        if step == 0:
            with torch.no_grad():
                curve.append((0, float(loss_fn(model, x, y)), val_loss()))
        if step == steps:
            break
        loss = loss_fn(model, x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        run_losses.append(loss.item())
        if (step + 1) % every == 0:
            curve.append((step + 1, sum(run_losses) / len(run_losses), val_loss()))
            run_losses = []
            print(f"шаг {step + 1}: train {curve[-1][1]:.3f} val {curve[-1][2]:.3f} ({time.time() - t0:.0f} c)")
    minutes = (time.time() - t0) / 60

    with open(ARTIFACTS / "train_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "train_loss", "val_loss"])
        for s, tl, vl in curve:
            w.writerow([s, round(tl, 4), round(vl, 4)])

    config = {"vocab_size": V, "d_model": 128, "n_layers": 4, "n_heads": 4, "d_ff": 512,
              "context": context, "n_params": n_params, "steps": steps, "batch": batch, "lr": lr,
              "seed": SEED, "train_tokens": len(train_ids), "val_tokens": len(val_ids),
              "bpe_merges": len(merges), "train_minutes": round(minutes, 1), "device": "cpu"}
    dump = lambda name, obj: (ARTIFACTS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    dump("tiny_config.json", config)
    dump("samples.json", {"prompt": PROMPT, "temperature": 0.8, "samples": samples})

    # 5
    runs = []
    for name, t, p in (("greedy", 0.0, None), ("t0.7", 0.7, None), ("t1.5", 1.5, None), ("top_p0.9", 1.0, 0.9)):
        ids = generate(model, tok, PROMPT, n_new, t, p, gen=gen)
        r = {"name": name, "temperature": t, "top_p": p, "text": tok.decode(ids), "ids": ids, "n_tokens": len(ids)}
        if name == "greedy":
            r["loop_start"] = first_repeat(ids)
        runs.append(r)
    dump("generation.json", {"model": "tiny", "prompt": PROMPT, "max_new_tokens": n_new, "runs": runs})

    # 6
    test_w = val_w[:eval_words]
    bt, bn = nats_bigram(train_w, test_w, 0.01)
    tt, tn = nats_tiny(model, tok.encode(test_w), context)
    ev = {"words": len(test_w)}
    for name, total, n in (("bigram", bt, bn), ("tiny", tt, tn)):
        npw = total / len(test_w)
        ev[name] = {"tokens": n, "nats_total": round(total, 2), "nats_per_word": round(npw, 4),
                    "ppl_per_word": round(math.exp(npw), 1)}
    ev["bigram"]["alpha"] = 0.01
    dump("eval.json", ev)
    print(json.dumps(ev, ensure_ascii=False))


if __name__ == "__main__":
    main()
