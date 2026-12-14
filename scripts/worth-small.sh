#!/bin/sh
# A small search-worthiness model, trained on this machine only, as a gauge for
# the full-size one trained on Kaggle. About 16 times smaller: its own input
# layer is 32 neurons per side (the full one has 512), then the same two hidden
# layers (32, 32) and two outputs. Everything runs on one core, so it stays
# under 20% of an 8-core machine.
#
#   scripts/worth-small.sh [LABEL_FILES...]
#
# Without arguments it trains on $OUT/harvest-*.bin (OUT defaults to
# data/worth-small). To make more:
#   target/release/stardust gen-worth --out data/worth-small/harvest-2.bin \
#       --count 1000000 --depth 16 --decide 3 --threads 1 --seed 502
# Writes data/worth-small/small.worth (and threshold versions next to it), then
# checks how many nodes each needs to reach depth 13 with and without it.
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-data/worth-small}
mkdir -p "$OUT"
FILES=${*:-$(ls $OUT/harvest-*.bin | tr '\n' ' ')}
DATA=$(echo $FILES | tr ' ' ',')
PY=${PYTHON:-python3}
cargo build --release -q
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 $PY kaggle/train_worth.py --data "$DATA" \
    --net nets/stardust.nnue --out $OUT/small.worth --width 32 --layers 32,32 \
    --epochs 1000 --patience 5 --epoch-size 500000 --minutes ${MINUTES:-30} \
    --recall 0.5 --dead-miss 0.1 --grid 0.3:0.05,0:0.1,0.3:0.2
for v in $OUT/small.worth $OUT/small.worth.r*; do
    echo "$(basename $v): $(nice -n 10 target/release/stardust depth-check --worth $v --depth 13 --count ${COUNT:-100} --seed 7 | tail -2 | tr "\n" " ")"
done | tee $OUT/depth-check.txt
