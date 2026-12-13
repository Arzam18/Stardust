# Training Stardust

Stardust has two learned models, and both train on Kaggle's free compute (5 CPU notebooks at a time, 30 GPU hours a week). `kaggle/launch.py` drives everything from your own machine with the [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
pip install kaggle && kaggle auth login
python3 kaggle/launch.py status
```

Use a Kaggle account with notebook Internet access and GPU access for the
training runs. Run the examples from the repository root.

## Data rule

Every score Stardust learns from comes from Stardust's own search. No other engine's evaluations are used. Lichess games supply only positions and results; Stardust scores each position itself (`score-games`).

## Score Lichess games

The [games notebook](kaggle/games.ipynb) streams one month of rated standard
games from the [Lichess open database](https://database.lichess.org) on a CPU.
A seed selects the month: `1` is January 2023, `2` is February 2023, and `13`
is January 2024. Only choose months already available in the database.

```bash
python3 kaggle/launch.py games 1 2
python3 kaggle/launch.py status
```

Each run feeds `FEN|result` lines to `stardust score-games`, which scores
positions using Stardust's own search. Lichess provides the games and results,
not the evaluations. Output parts are named `games-SEED-PART.bin`. Leave the
notebooks' outputs on Kaggle: `launch.py train` adds the completed `games`
and `gen` runs as notebook inputs for evaluation-network training.

To run the notebook manually, upload `kaggle/games.ipynb`, choose **Accelerator:
None**, turn **Internet** on, choose the `SEED` in the first code cell, and
select **Save Version → Save & Run All**. Use a new seed for a different month.

## Train the search-worthiness model (first priority)

This model is the project's main lever: worthy positions are never pruned and dead ones are searched shallower, so its value is the depth it buys. It gets most of the CPU (4 of Kaggle's 5 slots label for it).

The worth model predicts which shallow searches are likely to miss large
improvements over their initial score. This is a separate model and label
format, not another source of evaluation-network positions.

1. Run the [labelling notebook](kaggle/worth.ipynb) on CPU with distinct seeds.
   It runs `stardust gen-worth --decide 1` and saves `worth-SEED.bin`. Each
   label is a node from inside a real search, where the search asks the model,
   with its context (depth left, static score minus alpha, the evaluator's
   uncertainty). The node is searched at its depth, at the shallower depth a
   dead verdict would use, and 3 plies deeper: *safe* when searching it less
   lands on the same side of alpha, *worthy* when the deeper search finds
   something the normal one misses. About 67,000 labels an hour per core.
2. Wait for at least one labelling notebook to finish. Then run the
   [training notebook](kaggle/worth-train.ipynb) on CPU (the model is small,
   and Kaggle's GPU queue can take hours). The launcher attaches completed
   `stardust-worth-*` notebooks as inputs, plus the `stardust-worth-labels`
   dataset of labels made elsewhere (`launch.py worth-data FILE...`). The
   notebook trains one model with `kaggle/train_worth.py`, writes versions with
   different worthy and dead thresholds (`GRID`), screens each against the same
   engine without the model at 10+0.1, and plays the best at 60+0.6 for the
   rest of the session. Verdicts are in the log and `results.txt`; the winner
   is `stardust.worth`.

```bash
python3 kaggle/launch.py worth 1 2 3
python3 kaggle/launch.py status
# After at least one label run completes:
python3 kaggle/launch.py worth-train
```

For manual runs, turn **Internet** on in both notebooks. For `worth.ipynb`,
use **Accelerator: None** and change `SEED` for each label run. For
`worth-train.ipynb`, use **Accelerator: None** and add the completed labelling notebook
outputs as inputs before it starts; otherwise the notebook cannot find any
`worth-*.bin` files.

Download `stardust.worth` from the training notebook's output. The notebook
ends with a fast screening match; use the same evaluation network for both
engines to isolate the effect of the worth model in a local long-game test:

```bash
BASE=nets/stardust.nnue scripts/quick.sh nets/stardust.nnue stardust.worth
```

The candidate uses `WorthFile`; the baseline does not. The script defaults to
60 seconds plus 0.6 seconds per move. The default baseline in other invocations
is the archived 512-wide evaluation network.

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
BASE=nets/stardust.nnue scripts/quick.sh nets/stardust.nnue new.worth # isolate the worth model
SF=3190 scripts/quick.sh                        # vs Stockfish at UCI_Elo 3190
```

Install a winner as `nets/stardust.nnue` (or the worth file), commit and push. After a new network, `scripts/tune.sh` (or `launch.py tune`) retunes the 41 search settings in `nets/stardust.prune`.
