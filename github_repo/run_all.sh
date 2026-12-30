set -e
pytest -q
for pos in learned sinusoidal; do for seed in 0 1 2; do
  python train.py --corpus data/corpus.txt --pos $pos --seed $seed
done; done
python compare.py --en data/test.en --ur data/test.ur
python generate.py --run runs/learned_s0
python report_results.py
