"""Loss plot and ablation table from runs/.  python report_results.py"""
import csv, glob, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("runs/learned_s0/log.csv")))
for k in ["train", "val"]:
    plt.plot([int(r["step"]) for r in rows], [float(r[k]) for r in rows], label=k)
plt.xlabel("step"); plt.ylabel("cross-entropy (nats)"); plt.legend()
plt.savefig("loss.png", dpi=150, bbox_inches="tight")
for v in ["learned", "sinusoidal"]:
    x = [float(open(f).read()) for f in glob.glob(f"runs/{v}_s*/result.txt")]
    if x:
        print(f"{v}: n={len(x)} mean ppl {st.mean(x):.2f} range [{min(x):.2f}, {max(x):.2f}]")
