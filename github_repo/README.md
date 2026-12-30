# Assignment 1: BPE tokenizer and Mini-GPT

## Run
    pip install -r requirements.txt
    python get_data.py     # downloads Helsinki-NLP/opus-100 (en-ur) into data/
    rm -rf tokenizer.json runs   # train from scratch
    bash run_all.sh        # GPU needed, about 70 minutes on a Colab T4

Or open assignment1.ipynb in Colab. Report: Report_68485.pdf. Seeds: 0, 1, 2.

Delete tokenizer.json and runs/ if the corpus changes.
Outputs: runs/*/final.pt, log.csv, samples.md, loss.png.

## Parameter count (V=2000, T=128, d=256, L=6, 8 heads, bias on, tied output head)
| Component | Formula | Count |
|---|---|---|
| Token embedding | V·d | 512,000 |
| Position embedding (learned) | T·d | 32,768 |
| Attention | L·((3d²+3d)+(d²+d)) | 1,579,008 |
| Feed-forward | L·((4d²+4d)+(4d²+d)) | 3,153,408 |
| Block LayerNorms | L·2·2d | 6,144 |
| Final LayerNorm | 2d | 512 |
| **Total** | | **5,283,840** |

Sinusoidal positions have no trained parameters: 5,251,072.
