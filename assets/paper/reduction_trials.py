"""Rebuild the depth-stratified figure and counts from the historical decision file.
Run: uv run --with matplotlib assets/paper/reduction_trials.py data/d5.bin
"""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

output = Path(__file__).parent
records = np.memmap(sys.argv[1], dtype="<f4", mode="r").reshape(-1, 19)
depth = records[:, 0] * 16
assert (depth >= 4).all() and (depth == np.floor(depth)).all()
arms = records[:, 15]
assert np.isin(arms, [0, 1, 2, 3]).all()
fig, ax = plt.subplots(figsize=(7.6, 4.3), layout="constrained")
with (output / "reduction-trials.csv").open("w") as target:
    writer = csv.writer(target, lineterminator="\n")
    writer.writerow(["depth_plies", "offset_plies", "trials", "misses", "mean_relative_work"])
    for label, band, marker, line in [
        ("4–5", depth < 6, "o", "-"), ("6+", depth >= 6, "s", "--")
    ]:
        points = []
        for arm, offset in [(3, 2), (2, 1), (0, 0), (1, -1)]:
            mask = band & (arms == arm)
            count = int(mask.sum())
            misses = int((records[mask, 17] > 0).sum())
            work = records[mask, 16].mean(dtype=np.float64)
            writer.writerow([label, offset, count, misses, f"{work:.8f}"])
            rate = 1000 * misses / count
            points.append((work, rate))
            ax.annotate(f"{offset:+d}" if offset else "0", (work, rate),
                        xytext=(4, 6), textcoords="offset points", fontsize=9)
        ax.plot(*zip(*points), line, marker=marker, color="black",
                markerfacecolor="white" if label == "6+" else "black", label=f"{label} plies")
ax.set(xlim=(0, 1), ylim=(0, 9), xlabel="Mean work relative to unreduced reference",
       ylabel="Local misses per 1,000 sampled decisions")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, title="Remaining depth")
fig.savefig(output / "depth-work.png", dpi=220)
