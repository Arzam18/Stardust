"""Trains Stardust's search-worthiness network from `stardust gen-worth` data.

Each position was searched deliberately deep (depth 12 or 16) and briefly (depth 6).
It is *worthy* when the deep score beats the short search's by at least
--margin centipawns: something is hidden there (a sacrifice, a defence) that
the short searches pruning relies on cannot see. It is *dead* when the model is so sure nothing is hidden that the search
may go shallower; that threshold is strict (--dead-margin, --dead-miss).

The network (file version 3) is about half the evaluator's size: its own input
layer of --width neurons per side, then --layers hidden layers and one output.
The input layer starts as a copy of the evaluator's --width most important
neurons (by output weight) and is fine-tuned at a lower rate, so the model
starts from what the evaluator knows and needs far fewer labels.

    python3 kaggle/train_worth.py --data worth-1.bin,worth-2.bin --net nets/stardust.nnue --out stardust.worth
"""
import argparse, os, struct, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_gpu import RECORD, Net, decode, load_network, save  # noqa: E402

MAGIC = b"SDWORTH3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--net", default="nets/stardust.nnue")
    ap.add_argument("--out", default="stardust.worth")
    ap.add_argument("--margin", type=int, default=100)
    ap.add_argument("--width", type=int, default=512, help="input-layer neurons per side")
    ap.add_argument("--layers", default="32,32", help="hidden layer sizes after the input layer")
    ap.add_argument("--recall", type=float, default=0.9)
    ap.add_argument("--dead-margin", type=int, default=50,
                    help="a position is not dead if the deep search moves the static score this much")
    ap.add_argument("--dead-miss", type=float, default=0.01,
                    help="largest share of not-dead positions allowed under the dead threshold")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--grid", default="",
                    help="extra files with other thresholds, as recall:dead-miss pairs "
                         "(e.g. 0.5:0.02,0:0.05; recall 0 turns worthy off), written as OUT.r50-d2 and so on")
    ap.add_argument("--patience", type=int, default=8,
                    help="stop after this many epochs without a better held-out loss")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    raw = np.concatenate([np.fromfile(p, dtype=np.uint8) for p in args.data.split(",")])
    rec = torch.from_numpy(raw[: len(raw) - len(raw) % RECORD].reshape(-1, RECORD).copy())
    # Byte 31 is the depth of the short search whose score is in bytes 29-30; 0 in
    # older files, where they hold the static score. Short-search labels are the
    # right ones (only what a short search misses counts), so when there are any,
    # only they are used.
    short = rec[:, 31] > 0
    if short.any():
        print(f"{int((~short).sum()):,} older static-score labels left out", flush=True)
        rec = rec[short]
    deep = (rec[:, 26].int() | rec[:, 27].int() << 8).short().float()
    stat = (rec[:, 29].int() | rec[:, 30].int() << 8).short().float()
    label = (deep - stat >= args.margin).float()
    # Not dead: a deep search moves the score by this much either way, up (a hidden
    # resource) or down (a hidden refutation). Both matter once depth is cut.
    alive = (deep - stat).abs() >= args.dead_margin
    print(f"{len(rec):,} positions, {label.mean() * 100:.1f}% worthy, "
          f"{alive.float().mean() * 100:.1f}% move {args.dead_margin}+ cp", flush=True)

    data = open(args.net, "rb").read()
    h, kings = struct.unpack("<I", data[8:12])[0], list(data[12:44])
    big = Net(h, kings)
    load_network(big, args.net)
    # The evaluator's most important neurons, by the size of their output weights.
    width = min(args.width, h)
    weight = big.ow.detach().abs().sum((0, 1))
    keep = (weight[:h] + weight[h:]).argsort(descending=True)[:width].sort().values
    net = Net(width, kings)
    with torch.no_grad():
        net.ft.copy_(big.ft[:, keep])
        net.factor.copy_(big.factor[:, keep])
        net.fb.copy_(big.fb[keep])
    net = net.to(dev)
    del big
    kings_t = torch.tensor(kings, device=dev)

    def features(r):
        own_b, opp_b, own, opp, _, _, _ = decode(r.to(dev), kings_t, net.rows)
        def side(ib, i):
            b = torch.nn.functional.embedding_bag(ib, net.ft, mode="sum", padding_idx=net.rows)
            s = torch.nn.functional.embedding_bag(i, net.factor, mode="sum", padding_idx=len(net.factor) - 1)
            return b + s + net.fb
        a = torch.cat([side(own_b, own), side(opp_b, opp)], 1).clamp(0, 1)
        return a * a

    n = len(rec)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    held, train = perm[: max(n // 20, 1)], perm[max(n // 20, 1):]
    sizes = [2 * width] + [int(x) for x in args.layers.split(",") if x] + [1]
    assert len(sizes) == 4, "--layers takes two sizes, such as 32,32"
    head = []
    for a_, b_ in zip(sizes, sizes[1:]):
        w = torch.nn.Parameter(torch.randn(b_, a_, device=dev) * (2 / a_) ** 0.5)
        head += [w, torch.nn.Parameter(torch.zeros(b_, device=dev))]
    opt = torch.optim.Adam([
        {"params": head, "lr": 0.001},
        {"params": [net.ft, net.factor, net.fb], "lr": 0.0001},  # fine-tune, do not undo
    ])
    pos = label[train].mean().clamp(0.01, 0.99)
    balance = (1 - pos) / pos  # balance the classes

    def logits(idx):
        x = features(rec[idx])
        for i in range(0, len(head), 2):
            x = x @ head[i].t() + head[i + 1]
            if i + 2 < len(head):
                x = x.clamp(min=0)
        return x.squeeze(1)

    def held_out():
        with torch.no_grad():
            out = torch.cat([logits(held[i : i + args.batch]) for i in range(0, len(held), args.batch)])
        return torch.sigmoid(out).cpu(), label[held]

    def held_loss():
        p, y = held_out()
        return torch.nn.functional.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y,
                                                        weight=1 + (balance - 1) * y).item()

    best, best_state, stale = float("inf"), None, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        order = train[torch.randperm(len(train))]
        for i in range(0, len(order), args.batch):
            idx = order[i : i + args.batch]
            y = label[idx].to(dev)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits(idx), y, pos_weight=balance.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            net.zero_padding()
        loss = held_loss()
        # Few labels for this many weights: keep the best epoch, not the last.
        if loss < best:
            best = loss
            best_state = [t.detach().clone() for t in head + [net.ft, net.factor, net.fb]]
            stale = 0
        else:
            stale += 1
        p, y = held_out()
        t = p[y == 1].quantile(1 - args.recall).item() if (y == 1).any() else 0.5
        print(f"epoch {epoch}: held-out loss {loss:.4f}{' (best)' if loss == best else ''}, threshold {t:.3f} "
              f"flags {(p >= t).float().mean().item() * 100:.0f}% of positions ({time.time() - start:.0f} s)",
              flush=True)
        if stale >= args.patience:
            print(f"stopping: no better for {stale} epochs", flush=True)
            break
    with torch.no_grad():
        for t, b_ in zip(head + [net.ft, net.factor, net.fb], best_state):
            t.copy_(b_)

    p, y = held_out()
    live = alive[held]
    tmp = args.out + ".ft"
    save(net, tmp)  # the input layer as an SDNNUE03 file; its output layer is unused
    ft = open(tmp, "rb").read()
    os.remove(tmp)

    def write(path, recall, dead_miss):
        # Worthy: catches --recall of the worthy positions (recall 0: never worthy).
        threshold = p[y == 1].quantile(1 - recall).item() if recall > 0 and (y == 1).any() else 2.0
        # Dead: so low that at most dead_miss of the positions where a deep search moves
        # the score fall under it. A wrongly dead position is searched shallower and its
        # hidden resource can be missed.
        dead = p[live].quantile(dead_miss).item() if live.any() and dead_miss > 0 else -1.0
        out = bytearray(MAGIC) + struct.pack("<I", len(ft)) + ft
        out += struct.pack("<IIff", sizes[1], sizes[2], threshold, dead)
        for t in head:
            out += t.detach().float().cpu().numpy().astype("<f4").tobytes()
        open(path, "wb").write(out)
        print(f"wrote {path}: worthy from {threshold:.3f} (flags {(p >= threshold).float().mean().item() * 100:.0f}%), "
              f"dead below {dead:.4f} ({(p < dead).float().mean().item() * 100:.0f}% searched shallower, "
              f"{(p[live] < dead).float().mean().item() * 100:.1f}% of score-moving ones among them)", flush=True)

    write(args.out, args.recall, args.dead_miss)
    for pair in filter(None, args.grid.split(",")):
        recall, dead_miss = map(float, pair.split(":"))
        write(f"{args.out}.r{round(recall * 100)}-d{round(dead_miss * 100)}", recall, dead_miss)


if __name__ == "__main__":
    main()
