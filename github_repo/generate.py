"""python generate.py --run runs/learned_s0   -> samples.md"""
import argparse, torch
from llm.bpe import BPETokenizer
from llm.model import GPT

@torch.no_grad()
def generate(model, ids, n, temperature=0.0, top_k=None, eot=None):
    for _ in range(n):
        logits = model(torch.tensor([ids[-model.context:]]))[0, -1]
        if temperature == 0:
            nxt = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k:
                logits[logits < torch.topk(logits, top_k).values[-1]] = float("-inf")
            nxt = int(torch.multinomial(logits.softmax(-1), 1))
        if nxt == eot:
            break
        ids = ids + [nxt]
    return ids

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--en", default="The people of")
    p.add_argument("--ur", default="پاکستان کے")
    a = p.parse_args()
    tok = BPETokenizer.load("tokenizer.json")
    out = []
    for name in ["early", "middle", "final"]:
        c = torch.load(f"{a.run}/{name}.pt", map_location="cpu", weights_only=True)
        m = GPT(**c["cfg"]); m.load_state_dict(c["model"]); m.eval()
        for prompt in [a.en, a.ur]:
            for label, kw in [("greedy", {}), ("T=0.8, top-k=40", {"temperature": 0.8, "top_k": 40})]:
                torch.manual_seed(0)
                text = tok.decode(generate(m, tok.encode(prompt), 60, eot=tok.eot_id, **kw))
                out.append(f"**{name} (step {c['step']}), {label}**\n\n{text}\n")
    open("samples.md", "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))
