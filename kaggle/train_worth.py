"""Trains Stardust's search-worthiness network from `stardust gen-worth` data.

Two kinds of label, picked automatically (decision labels win when present):

* Decision labels (`gen-worth --decide 1`, file version 4). Each is a node the
  search really asks about, with its context: depth left, static score minus
  alpha, the evaluator's uncertainty. It was searched at its depth, at the
  shallower depth a dead verdict would use, and 3 plies deeper. *Safe*: the
  shallower search lands on the same side of alpha as the deeper one, so
  searching it less changes nothing. *Worthy*: the deeper search rises above
  alpha and the normal one does not, so pruning would lose something. The model
  reads the context too and has two outputs, worthy and safe.
* Score labels (older runs, file version 3): a position searched deep (12 or 16)
  and to depth 6; worthy when the deep score beats the short one by --margin.

The input layer (--width neurons per side) starts as a copy of the evaluator's
most important neurons (by output weight) and is fine-tuned at a lower rate, so
the model starts from what the evaluator knows. Then --layers hidden layers.

Thresholds: worthy catches --recall of the worthy labels. Dead lets at most
--dead-miss of the risky labels (unsafe, or for score labels, moved 50+ cp)
be searched shallower. --grid writes more versions with other thresholds, so
matches can pick (kaggle/worth-train.ipynb).

    python3 kaggle/train_worth.py --data worth-1.bin,worth-2.bin --net nets/stardust.nnue --out stardust.worth
"""
import argparse, os, struct, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_gpu import RECORD, Net, decode, load_network, save  # noqa: E402

MAGIC_V3 = b"SDWORTH3"
MAGIC_V4 = b"SDWORTH4"


def i16(rec, at):
    return (rec[:, at].int() | rec[:, at + 1].int() << 8).short().float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--net", default="nets/stardust.nnue")
    ap.add_argument("--out", default="stardust.worth")
    ap.add_argument("--margin", type=int, default=100, help="score labels: worthy margin in centipawns")
    ap.add_argument("--width", type=int, default=512, help="input-layer neurons per side")
    ap.add_argument("--layers", default="32,32", help="hidden layer sizes after the input layer")
    ap.add_argument("--recall", type=float, default=0.9)
    ap.add_argument("--dead-margin", type=int, default=50,
                    help="score labels: a position is risky if the deep search moves the score this much")
    ap.add_argument("--dead-miss", type=float, default=0.01,
                    help="largest share of risky positions allowed among the ones searched shallower")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--grid", default="",
                    help="extra files with other thresholds, as recall:dead-miss pairs "
                         "(e.g. 0.5:0.02,0:0.05; recall 0 turns worthy off), written as OUT.r50-d2 and so on")
    ap.add_argument("--patience", type=int, default=8,
                    help="stop after this many epochs without a better held-out loss")
    ap.add_argument("--max-labels", type=int, default=0, help="use at most this many labels, picked at random (0: all)")
    ap.add_argument("--epoch-size", type=int, default=2_000_000,
                    help="labels per epoch: the held-out loss is checked this often")
    ap.add_argument("--minutes", type=float, default=0, help="stop training after this long (0: no limit)")
    ap.add_argument("--init", default="",
                    help="start from this model (the last champion) instead of the evaluator's neurons; "
                         "it must have the same width, layers and outputs")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # Byte 31: 0x80 | depth for decision labels; the short search's depth for
    # score labels; 0 for the oldest static-score labels, never used. Files are
    # read through memory maps and, with --max-labels, the same random share of
    # each is kept (of the best kind present), so harvests larger than memory train.
    maps = [np.memmap(p, dtype=np.uint8, mode="r") for p in args.data.split(",")]
    maps = [m[: len(m) - len(m) % RECORD].reshape(-1, RECORD) for m in maps if len(m) >= RECORD]
    tags = [np.asarray(m[:, 31]) for m in maps]
    floor = next((f for f in (0xE0, 0xC0, 0x80) if any((t >= f).any() for t in tags)), 0)
    rows = [np.flatnonzero(t >= floor) for t in tags]
    total = sum(len(r) for r in rows)
    share = min(1.0, args.max_labels / total) if args.max_labels and total else 1.0
    rng = np.random.default_rng(2)
    rows = [r if share >= 1 else np.sort(rng.choice(r, int(len(r) * share), replace=False)) for r in rows]
    rec = torch.from_numpy(np.concatenate([np.asarray(m[r]) for m, r in zip(maps, rows)]))
    del maps, tags
    decisions = rec[:, 31] >= 0x80
    # 0xE0 | depth: move labels (gen-worth --decide 4), the position after each
    # legal move, worth exploring when a deep search keeps the move within 50 cp
    # of the best. One output; pruning must keep nearly all worth-exploring moves.
    moves = rec[:, 31] >= 0xE0
    # 0xC0 | depth: decision labels harvested from whole search trees (gen-worth
    # --decide 2), measured in the search as it runs; never mixed with the rest.
    harvested = rec[:, 31] >= 0xC0
    if moves.any():
        print(f"{int((~moves).sum()):,} other labels left out: move labels are used", flush=True)
        rec = rec[moves]
        bits = rec[:, 28].int()
        worth = (bits & 1 > 0).float()
        labels = worth.unsqueeze(1)
        risky = worth == 1  # pruning one of these loses a move that could be best
        ctx = torch.zeros(len(rec), 0)
        print(f"{len(rec):,} move labels, {worth.mean() * 100:.1f}% worth exploring", flush=True)
    elif decisions.any():
        if harvested.any():
            print(f"{int((~harvested).sum()):,} other labels left out: harvested ones are used", flush=True)
            decisions = harvested
        print(f"{int((~decisions).sum()):,} score labels left out: decision labels are used", flush=True)
        rec = rec[decisions]
        bits = rec[:, 28].int()
        worthy = (bits & 2 > 0).float()
        safe = (bits & 1 > 0).float()
        labels = torch.stack([worthy, safe], 1)
        risky = safe == 0
        depth = (rec[:, 31].int() & 0x3F).float()
        # The engine's worth::context: depth / 10, margin / 400, uncertainty / 200.
        ctx = torch.stack([depth / 10, i16(rec, 26).clamp(-1000, 1000) / 400,
                           i16(rec, 29).clamp(0, 1000) / 200], 1)
        print(f"{len(rec):,} decision labels, {worthy.mean() * 100:.1f}% worthy, "
              f"{safe.mean() * 100:.1f}% safe to search shallower", flush=True)
    else:
        short = rec[:, 31] > 0
        # Older score labels only.
        print(f"{int((~short).sum()):,} older static-score labels left out", flush=True)
        rec = rec[short]
        deep, stat = i16(rec, 26), i16(rec, 29)
        labels = (deep - stat >= args.margin).float().unsqueeze(1)
        # Risky: a deep search moves the score this much either way, up (a hidden
        # resource) or down (a hidden refutation). Both matter once depth is cut.
        risky = (deep - stat).abs() >= args.dead_margin
        ctx = torch.zeros(len(rec), 0)
        print(f"{len(rec):,} score labels, {labels.mean() * 100:.1f}% worthy, "
              f"{risky.float().mean() * 100:.1f}% move {args.dead_margin}+ cp", flush=True)
    outputs, contexts = labels.shape[1], ctx.shape[1]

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

    def features(idx):
        own_b, opp_b, own, opp, _, _, _ = decode(rec[idx].to(dev), kings_t, net.rows)
        def side(ib, i):
            b = torch.nn.functional.embedding_bag(ib, net.ft, mode="sum", padding_idx=net.rows)
            s = torch.nn.functional.embedding_bag(i, net.factor, mode="sum", padding_idx=len(net.factor) - 1)
            return b + s + net.fb
        a = torch.cat([side(own_b, own), side(opp_b, opp)], 1).clamp(0, 1)
        return torch.cat([a * a, ctx[idx].to(dev)], 1)

    n = len(rec)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    n_held = min(max(n // 20, 1), 200_000)
    held, train = perm[:n_held], perm[n_held:]
    sizes = [2 * width + contexts] + [int(x) for x in args.layers.split(",") if x] + [outputs]
    assert len(sizes) == 4, "--layers takes two sizes, such as 32,32"
    head = []
    for a_, b_ in zip(sizes, sizes[1:]):
        w = torch.nn.Parameter(torch.randn(b_, a_, device=dev) * (2 / a_) ** 0.5)
        head += [w, torch.nn.Parameter(torch.zeros(b_, device=dev))]
    def inherit():
        """Inheritance: the last champion's input layer and head, then trained further."""
        blob = open(args.init, "rb").read()
        if blob[:8] != (MAGIC_V4 if outputs == 2 else MAGIC_V3):
            raise ValueError(f"{args.init} is not a model with {outputs} output(s)")
        n_ft = struct.unpack("<I", blob[8:12])[0]
        at = 12 + n_ft
        l1, l2 = struct.unpack("<II", blob[at:at + 8])
        at += 8 + (4 if outputs == 2 else 0) + 8  # context count (version 4), thresholds
        floats = np.frombuffer(blob[at:], dtype="<f4")
        if [l1, l2] != sizes[1:3] or len(floats) != sum(t.numel() for t in head):
            raise ValueError(f"{args.init} has a different width or layers")
        tmp = args.out + ".init"
        open(tmp, "wb").write(blob[12:12 + n_ft])
        try:
            load_network(net, tmp)
        except SystemExit as e:
            raise ValueError(str(e))
        finally:
            os.remove(tmp)
        with torch.no_grad():
            k = 0
            for t in head:
                t.copy_(torch.tensor(floats[k:k + t.numel()].copy(), device=dev).reshape(t.shape))
                k += t.numel()
        print(f"inheriting from {args.init}", flush=True)
    if args.init:
        try:
            inherit()
        except ValueError as e:
            # A champion of another shape (say, from before the width changed): start fresh.
            print(f"not inheriting: {e}; starting from the evaluator's neurons", flush=True)
    opt = torch.optim.Adam([
        {"params": head, "lr": 0.001},
        {"params": [net.ft, net.factor, net.fb], "lr": 0.0001},  # fine-tune, do not undo
    ])
    pos = labels[train].mean(0).clamp(0.01, 0.99)
    balance = ((1 - pos) / pos).to(dev)  # balance the classes, per output

    def logits(idx):
        x = features(idx)
        for i in range(0, len(head), 2):
            x = x @ head[i].t() + head[i + 1]
            if i + 2 < len(head):
                x = x.clamp(min=0)
        return x

    def held_out():
        with torch.no_grad():
            out = torch.cat([logits(held[i : i + args.batch]) for i in range(0, len(held), args.batch)])
        return torch.sigmoid(out).cpu(), labels[held]

    def held_loss():
        p, y = held_out()
        w = 1 + (balance.cpu() - 1) * y
        return torch.nn.functional.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y, weight=w).item()

    best, best_state, stale = float("inf"), None, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        order = train[torch.randperm(len(train))][: args.epoch_size]
        for i in range(0, len(order), args.batch):
            idx = order[i : i + args.batch]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits(idx), labels[idx].to(dev), pos_weight=balance)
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
        t = p[y[:, 0] == 1, 0].quantile(1 - args.recall).item() if (y[:, 0] == 1).any() else 0.5
        print(f"epoch {epoch}: held-out loss {loss:.4f}{' (best)' if loss == best else ''}, worthy threshold {t:.3f} "
              f"flags {(p[:, 0] >= t).float().mean().item() * 100:.0f}% of positions ({time.time() - start:.0f} s)",
              flush=True)
        if args.minutes and time.time() - start > args.minutes * 60:
            print("stopping: out of time", flush=True)
            break
        if stale >= args.patience:
            print(f"stopping: no better for {stale} epochs", flush=True)
            break
    with torch.no_grad():
        for t, b_ in zip(head + [net.ft, net.factor, net.fb], best_state):
            t.copy_(b_)

    p, y = held_out()
    risk = risky[held]
    tmp = args.out + ".ft"
    save(net, tmp)  # the input layer as an SDNNUE03 file; its output layer is unused
    ft = open(tmp, "rb").read()
    os.remove(tmp)

    def write(path, recall, dead_miss):
        pw = p[:, 0]
        # Worthy: catches `recall` of the worthy positions (recall 0: never worthy).
        threshold = pw[y[:, 0] == 1].quantile(1 - recall).item() if recall > 0 and (y[:, 0] == 1).any() else 2.0
        if outputs == 2:
            # Dead when the safe output reaches this: at most dead_miss of the
            # unsafe positions get there (above 1: never dead).
            ps = p[:, 1]
            dead = ps[risk].quantile(1 - dead_miss).item() if risk.any() and dead_miss > 0 else 2.0
            reduced = ps >= dead
        else:
            # Dead below this: at most dead_miss of the risky positions fall under it.
            dead = pw[risk].quantile(dead_miss).item() if risk.any() and dead_miss > 0 else -1.0
            reduced = pw < dead
        out = bytearray(MAGIC_V4 if outputs == 2 else MAGIC_V3) + struct.pack("<I", len(ft)) + ft
        out += struct.pack("<II", sizes[1], sizes[2])
        if outputs == 2:
            out += struct.pack("<I", contexts)
        out += struct.pack("<ff", threshold, dead)
        for t in head:
            out += t.detach().float().cpu().numpy().astype("<f4").tobytes()
        open(path, "wb").write(out)
        print(f"wrote {path}: worthy from {threshold:.3f} (flags {(pw >= threshold).float().mean().item() * 100:.0f}%), "
              f"dead {'from' if outputs == 2 else 'below'} {dead:.4f} ({reduced.float().mean().item() * 100:.0f}% "
              f"searched shallower, {reduced[risk].float().mean().item() * 100:.1f}% of risky ones among them)",
              flush=True)

    write(args.out, args.recall, args.dead_miss)
    for pair in filter(None, args.grid.split(",")):
        recall, dead_miss = map(float, pair.split(":"))
        write(f"{args.out}.r{round(recall * 100)}-d{round(dead_miss * 100)}", recall, dead_miss)


if __name__ == "__main__":
    main()
