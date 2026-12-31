import os
os.makedirs("data", exist_ok=True)
from datasets import load_dataset

ds = load_dataset("Helsinki-NLP/opus-100", "en-ur")

def clean(s):
    return " ".join(s.split()) or "-"

train = ds["train"].shuffle(seed=0)
train = train.select(range(min(50000, len(train))))
with open("data/corpus.txt", "w", encoding="utf-8") as f:
    for row in train:
        for lang in ("en", "ur"):
            f.write(clean(row["translation"][lang]) + "\n")

for lang in ("en", "ur"):
    with open(f"data/test.{lang}", "w", encoding="utf-8") as f:
        for row in ds["test"]:
            f.write(clean(row["translation"][lang]) + "\n")
