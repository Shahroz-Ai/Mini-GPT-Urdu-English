"""Train tokenizer (once) and GPT.  python train.py --corpus data/corpus.txt --pos learned --seed 0"""
import argparse, csv, math, os, random, time
import torch
import torch.nn.functional as F
from llm.bpe import BPETokenizer
from llm.model import GPT, count_by_hand

def load_split(path, val_frac=0.1, seed=1234):
    """Split by line with a FIXED seed, so every run uses the same validation set."""
    with open(path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    random.Random(seed).shuffle(lines)
    n = max(1, int(len(lines) * val_frac))
    return lines[n:], lines[:n]

def to_ids(tok, lines):
    ids = []
    for l in lines:
        ids += tok.encode(l) + [tok.eot_id]
    return torch.tensor(ids, dtype=torch.long)

def lr_at(step, total, warmup, peak):
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return 0.1 * peak + 0.45 * peak * (1 + math.cos(math.pi * t))

@torch.no_grad()
def evaluate(model, data, T, device, bs=64, max_windows=2000):
    model.eval()
    starts = list(range(0, len(data) - T - 1, T))
    random.Random(0).shuffle(starts)
    starts, total, n = starts[:max_windows], 0.0, 0
    for i in range(0, len(starts), bs):
        s = starts[i:i + bs]
        x = torch.stack([data[j:j + T] for j in s]).to(device)
        y = torch.stack([data[j + 1:j + T + 1] for j in s]).to(device)
        total += F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum").item()
        n += y.numel()
    model.train()
    return total / n

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument("--pos", default="learned", choices=["learned", "sinusoidal"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--warmup", type=int, default=250)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--eval-every", type=int, default=250)
    a = p.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = f"runs/{a.pos}_s{a.seed}"; os.makedirs(out, exist_ok=True)

    train_lines, val_lines = load_split(a.corpus)
    if os.path.exists("tokenizer.json"):
        tok = BPETokenizer.load("tokenizer.json")
    else:
        tok = BPETokenizer.train("\n".join(train_lines), 2000); tok.save("tokenizer.json")
    train, val = to_ids(tok, train_lines), to_ids(tok, val_lines)
    T = 128
    assert min(len(train), len(val)) > T + 1, "corpus too small"

    cfg = dict(vocab_size=tok.vocab_size, context=T, d=256, n_layers=6, n_heads=8, dropout=0.1, pos=a.pos)
    model = GPT(**cfg).to(device)
    parts, hand = count_by_hand(tok.vocab_size, T, 256, 6, a.pos)
    total = sum(q.numel() for q in model.parameters())
    for k, v in parts.items():
        print(f"{k:42s}{v:>12,}")
    print(f"by hand {hand:,} | in code {total:,} | vocab {tok.vocab_size} | train tokens {len(train):,}")

    decay = [q for q in model.parameters() if q.dim() >= 2]
    rest = [q for q in model.parameters() if q.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": rest, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))
    ckpts = {max(1, a.steps // 20): "early", a.steps // 2: "middle", a.steps: "final"}
    gen = torch.Generator().manual_seed(a.seed)    # same batches for both variants
    log = csv.writer(open(f"{out}/log.csv", "w", newline="")); log.writerow(["step", "train", "val"])
    t0 = time.time()
    for step in range(1, a.steps + 1):
        ix = torch.randint(len(train) - T - 1, (a.batch,), generator=gen).tolist()
        x = torch.stack([train[i:i + T] for i in ix]).to(device)
        y = torch.stack([train[i + 1:i + T + 1] for i in ix]).to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1, a.steps, a.warmup, a.lr)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % a.eval_every == 0 or step == a.steps or step == 1:
            tr = evaluate(model, train, T, device, max_windows=500)  # dropout off, comparable to val
            va = evaluate(model, val, T, device)
            log.writerow([step, tr, va])
            print(f"step {step} train {tr:.3f} val {va:.3f} ppl {math.exp(va):.1f} {time.time()-t0:.0f}s", flush=True)
        if step in ckpts:
            torch.save({"cfg": cfg, "model": model.state_dict(), "step": step}, f"{out}/{ckpts[step]}.pt")
    with open(f"{out}/result.txt", "w") as f:
        f.write(f"{math.exp(evaluate(model, val, T, device, max_windows=10**9))}\n")

if __name__ == "__main__":
    main()
