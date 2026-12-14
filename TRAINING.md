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

This model is the project's main lever: worthy positions are never pruned and dead ones are searched shallower, so its value is the depth it buys. It gets most of the CPU: one Kaggle slot runs rounds, the other four harvest labels.

The worth model predicts which shallow searches are likely to miss large
improvements over their initial score. This is a separate model and label
format, not another source of evaluation-network positions.

The model improves in **rounds** of about six hours, each judged against the last:

1. **Harvest labels** ([labelling notebook](kaggle/worth.ipynb), `launch.py harvest SEED...`,
   2 hours on CPU). `stardust gen-worth --decide 2` searches positions from
   self-play games to depth 16 or more and labels every node in the tree where
   the search asks the model (non-PV, not in check, depth 2 to 10), with its
   context (depth left, static score minus alpha, the evaluator's uncertainty).
   Iterative deepening visits the same nodes again and again, each time
   deeper, so the search itself has already found what the node gives
   shallower, at its depth, and 3 or more plies deeper: *safe* when searching it
   less lands on the same side of alpha, *worthy* when the deeper result rises
   above alpha and the normal one does not. Results that are only bounds and
   cannot tell are left out. At most 150 labels per depth per search, one per
   position and depth. About 4 million labels an hour per core, 65 times the
   older `--decide 1` labels (one node per search, searched again three times
   from an empty table). Harvested labels are tagged `0xC0 | depth` in byte 31
   and are never trained together with the older kinds.
2. **Run a round** ([round notebook](kaggle/worth-round.ipynb),
   `launch.py worth-round N`). It harvests for another hour itself, trains on
   its own labels and every finished `stardust-harvest-*` and earlier round (at
   most 30 million, 40 minutes), measures how many nodes and how much time
   each version needs to reach depth 13 on 40 positions (`stardust depth-check`,
   minutes and low noise), screens three threshold versions against no
   model at 10+0.1, then plays the best at 60+0.6 against round N-1's champion
   and against no model. `results.txt` has the results; `best.worth` is the
   champion after the round.

```bash
python3 kaggle/launch.py harvest 1 2 3
python3 kaggle/launch.py worth-round 1
# Later rounds, once the last one completes:
python3 kaggle/launch.py worth-round 2
```

**A small local gauge.** `scripts/worth-small.sh` trains a model about 16 times
smaller on this machine only: its own input layer has 32 neurons per side
instead of 512, followed by the same two hidden layers (32, 32) and two outputs
(about 225,000 weights against 3.6 million, a 409 KB file against 6.5 MB).
Labels come from `gen-worth --decide 3 --threads 1` (about 1.4 million an hour on
one core), and both labelling and training use a single core.

**Why `--decide 3`.** Harvested labels (`--decide 2`) keep only the nodes the
search happened to revisit at a shallower and a deeper depth: about 5% of the
nodes it asks about, the stable ones (97% safe to cut). The volatile nodes,
where cutting matters, are mostly dropped, and a model trained on them did worse
than simply searching one ply less (`depth-check` now prints that reference).
`--decide 3` probes about one node in 64 inside the search itself: the node is
searched there shallower, at its depth and 3 deeper, with the same window and
table, so every label is about a node the model will really be asked about. It answers
quickly whether a label or threshold change helps at all, and how much the
larger model's extra width is worth, before a Kaggle round spends six hours on it.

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
