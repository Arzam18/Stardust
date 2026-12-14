#!/bin/sh
# A small move pruner (search-worthiness model), labelled and trained on this
# machine only, as a gauge for the full-size one trained on Kaggle. About 16
# times smaller: its own input layer is 32 neurons per side (the full one has
# 512), then two hidden layers (32, 32) and one output, P(worth exploring).
# Everything runs on one core, so it stays under 20% of an 8-core machine.
#
#   scripts/worth-small.sh [LABEL_FILES...]
#
# Without arguments it trains on $OUT/moves-*.bin (OUT defaults to
# data/worth-small). To make more (about 240,000 an hour on one core):
#   target/release/stardust gen-worth --out data/worth-small/moves-2.bin \
#       --count 1000000 --depth 16 --decide 4 --threads 1 --seed 502
# Writes $OUT/small.worth (and threshold versions next to it), then checks each
# with WorthMode 5 (alongside the usual pruning) and 6 (instead of it): nodes to
# depth 13 and agreement with depth 16, next to plain search one ply less.
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-data/worth-small}
mkdir -p "$OUT"
FILES=${*:-$(ls $OUT/moves-*.bin | tr '\n' ' ')}
DATA=$(echo $FILES | tr ' ' ',')
PY=${PYTHON:-python3}
cargo build --release -q
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 $PY kaggle/train_worth.py --data "$DATA" \
    --net nets/stardust.nnue --out $OUT/small.worth --width 32 --layers 32,32 \
    --epochs 1000 --patience 6 --epoch-size 200000 --minutes ${MINUTES:-20} \
    --recall 0 --dead-miss 0.05 --grid 0:0.02,0:0.1,0.3:0.05
for v in $OUT/small.worth $OUT/small.worth.r*; do
    for mode in 5 6; do
        echo "$(basename $v) mode $mode: $(nice -n 10 target/release/stardust depth-check --worth $v --mode $mode --depth 13 --count ${COUNT:-100} --seed 7 | tail -2 | tr "\n" " ")"
    done
done | tee $OUT/depth-check.txt
