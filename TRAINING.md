# Training Stardust

Stardust has two learned models, and both train on Kaggle's free compute (5 CPU notebooks at a time, 30 GPU hours a week). `kaggle/launch.py` drives everything from your own machine with the [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
pip install kaggle && kaggle auth login
python3 kaggle/launch.py status
```

## Data rule

Every score Stardust learns from comes from Stardust's own search. No other engine's evaluations are used. Lichess games supply only positions and results; Stardust scores each position itself (`score-games`).

## The search-worthiness model (first priority)

The model decides, at each node, whether a position hides something a short search would miss. Worthy positions are never pruned; dead ones are searched shallower. Its value is the depth it buys, so it gets most of the CPU.

```bash
python3 kaggle/launch.py worth 1 2 3      # label positions: depth 16 against depth 6 (CPU, 11.5 h each)
python3 kaggle/launch.py worth-train      # one model from every finished labelling run (GPU)
```

A label records how much a depth-16 search finds beyond a depth-6 search of the same position (`gen-worth --depth 16 --shallow 6`). The trainer (`kaggle/train_worth.py`) fits the worthy and dead thresholds itself and keeps the best held-out epoch. The training notebook ends with a screening match; confirm a winner at 60+0.6 before installing it.

## The NNUE evaluator

```bash
python3 kaggle/launch.py gen 1 2          # self-play positions (CPU)
python3 kaggle/launch.py games 1          # a month of strong Lichess games, scored by Stardust (CPU)
python3 kaggle/launch.py train 8          # continue the installed network on all data so far (GPU hours)
```

Training starts from `nets/stardust.nnue`, so every hour improves an engine that is already strong.

## Testing and installing

Long games decide. Fast games are only screens: a result at 20 ms has reversed at longer time controls before.

```bash
scripts/quick.sh new.nnue                       # vs the base network, 60+0.6, SPRT
scripts/quick.sh nets/stardust.nnue new.worth   # a new search-worthiness model
SF=3190 scripts/quick.sh                        # vs Stockfish at UCI_Elo 3190
```

Install a winner as `nets/stardust.nnue` (or the worth file), commit and push. After a new network, `scripts/tune.sh` (or `launch.py tune`) retunes the 41 search settings in `nets/stardust.prune`.
