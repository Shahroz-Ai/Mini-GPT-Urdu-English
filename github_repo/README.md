# 🤖 Mini-GPT Urdu-English

A small GPT-2-style language model built **from scratch** in PyTorch, with its own **byte-level BPE tokenizer**, trained on English and Urdu text 🇬🇧 🇵🇰

## ✨ Features
- 🔤 BPE tokenizer written from scratch (2,000 tokens)
- 🧠 Causal self-attention and pre-norm Transformer blocks
- 📦 5,283,840 parameters (6 layers, 8 heads, embedding size 256, context 128)
- 🧪 Tests for tokenizer round-trips, attention and causality
- 🔬 Ablation: learned vs sinusoidal position embeddings

## 📊 Results

### Tokenizer (tokens per test sentence)
| Tokenizer | 🇬🇧 English | 🇵🇰 Urdu | Urdu : English |
|---|---|---|---|
| Ours (2k) | 34.17 | 34.15 | **1.00** |
| GPT-2 | 23.01 | 119.00 | 5.17 |

### Position embeddings (validation perplexity, lower is better)
| Type | Mean of 3 seeds | Range |
|---|---|---|
| 🏆 Learned | **15.75** | 15.73 – 15.78 |
| Sinusoidal (unscaled) | 112.89 | 111.14 – 115.30 |

### 📉 Loss curve
![Loss curve](github_repo/loss.png)

## 🚀 How to run
A GPU is needed (about 70 minutes on a Colab T4).

```bash
git clone https://github.com/Shahroz-Ai/Mini-GPT-Urdu-English.git
cd Mini-GPT-Urdu-English/github_repo
pip install -r requirements.txt
python get_data.py
rm -rf tokenizer.json runs
bash run_all.sh
```

## 📁 Project structure (inside `github_repo/`)
| Path | What it does |
|---|---|
| `llm/` | 🧠 Tokenizer and model |
| `tests/` | 🧪 Unit tests |
| `train.py` | 🏋️ Training |
| `generate.py` | ✍️ Text generation |
| `compare.py` | ⚖️ Tokenizer comparison |
| `runs/` | 📈 Logs and final checkpoint |
| `Report_68485.pdf` | 📄 Full report |

## 📚 Data
[Helsinki-NLP/opus-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) (English–Urdu): 50,000 training pairs and 2,000 test pairs. Seeds: 0, 1, 2.

## 🤝 AI use
Claude (Anthropic) wrote the initial code, report and README. Training was run by me in Google Colab.

## 👤 Author
**Muhammad Shahroz Alam** (68485)
