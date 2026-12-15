#!/bin/sh
# Finds the --scale (raw binpack units per pawn) that puts a binpack's scores in
# Stardust's units: the scale where the installed network's loss is lowest.
#   tools/binpack-text/calibrate.sh FILE.binpack [NET] [STARDUST]
set -e
file=$1; net=${2:-nets/stardust.nnue}; sd=${3:-target/release/stardust}
bt=$(dirname "$0")/target/release/binpack-text
tmp=${TMPDIR:-/tmp}/calibrate.$$.bin
for s in 200 250 300 350 400 450 500 550 600 700; do
  "$bt" "$file" --scale $s --keep 8 --limit 400000 2>/dev/null | "$sd" convert --data - --out "$tmp" >/dev/null
  echo "scale $s $("$sd" nnue-loss --net "$net" --data "$tmp" --count 200000 --threads 1)"
done
rm -f "$tmp"
