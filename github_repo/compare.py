"""python compare.py --en data/test.en --ur data/test.ur   (one sentence per line, aligned)"""
import argparse, tiktoken
from llm.bpe import BPETokenizer

p = argparse.ArgumentParser()
p.add_argument("--en", required=True); p.add_argument("--ur", required=True)
a = p.parse_args()
read = lambda f: [l.strip() for l in open(f, encoding="utf-8") if l.strip()]
en, ur = read(a.en), read(a.ur)
assert len(en) == len(ur), "files must be line-aligned"
ours, gpt2 = BPETokenizer.load("tokenizer.json"), tiktoken.get_encoding("gpt2")
print("| Tokenizer | EN tokens/sent | UR tokens/sent | UR:EN |\n|---|---|---|---|")
for name, enc in [("Ours (2k)", ours.encode), ("GPT-2", gpt2.encode)]:
    e = sum(len(enc(s)) for s in en) / len(en)
    u = sum(len(enc(s)) for s in ur) / len(ur)
    print(f"| {name} | {e:.2f} | {u:.2f} | {u / e:.2f} |")
assert all(ours.decode(ours.encode(s)) == s for s in en + ur)
