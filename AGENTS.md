# AGENTS.md

A guide for AI agents (and new contributors) working on Stardust. Read it before changing anything.

## What this is

Stardust is a chess engine written from scratch in Rust by one author, released under the MIT license. It is playable at <https://stardustchess.online>.

**The goal:** a strong engine on the CCRL and CEGT rating lists, built on two learned models. Version 1.0.0 is released (GitHub Releases) and beats Stockfish's `UCI_Elo=3190` setting in long games; the next targets are a clearly higher rating and full-strength Stockfish.

**The stack (the project's research focus; keep all work on it):**
1. **Evaluator:** a 1024-wide NNUE (`src/nnue.rs`, `nets/stardust.nnue`). Train it further on Kaggle (`kaggle/train.ipynb`, warm start from the installed file) until it beats the archived 512 network, then keep growing it as data allows.
2. **Search-worthiness model:** `src/worth.rs`, arguably the more important of the two. A network about half the evaluator's size (its own input layer, 512 per side and updated incrementally, then the 1,024 values plus 3 search-context inputs (depth left, static score minus alpha, evaluator error) → 32 → 32 → 2 outputs, P(worthy) and P(safe); the input layer starts as a copy of the evaluator's 512 most important neurons) judges each shallow non-PV node (2 to 10 plies left) once:
   - **worthy** (P(worthy) above its threshold: searching 3 plies deeper would lift the node above alpha where the normal search does not): nothing is pruned there when the score is below alpha;
   - **dead** (P(safe) above its threshold: searching it less reaches the same conclusion): searched 1 ply shallower, 2 from depth 6. This is how it buys depth with fewer nodes;
   - **unsure**: normal search.

   Labels are harvested with `gen-worth --decide 2`: every node a depth-16+ search asks about, judged by what the same search found at that node shallower, at its depth and 3+ deeper (iterative deepening revisits it), tagged `0xC0 | depth`; rounds (`kaggle/worth-round.ipynb`, `launch.py worth-round N`) train on them and play each model against the last champion. Before that, labels came from `gen-worth --decide 1`: nodes from inside real searches, where the model is asked, with their context (depth, static score minus alpha, uncertainty), each searched at its depth, shallower, and 3 deeper; *safe* when the shallower search lands on the same side of alpha as the deeper, *worthy* when the deeper rises above alpha and the normal does not. Model version 4 (`SDWORTH4`) reads the context and has two outputs. Older score labels: positions searched to depth 6 and to 12 or 16 (`--tree` takes them from inside searches); a position is worthy when the deep search finds 100+ cp more than the short one (what a short search misses, about 12% of positions). `kaggle/train_worth.py` sets the worthy threshold to catch a chosen share (recall) of worthy labels and the dead threshold so at most a chosen share of unsafe labels are reduced, and writes several such versions (`--grid`) for games to choose from. Format `SDWORTH3` (older `SDWORTH1`/`2` heads on the evaluator's accumulator still load); `stardust worth-eval` prints a position's probabilities; `stardust depth-check` measures nodes and time to a fixed depth with and without a model; `stardust compare-nets` measures how two evaluators differ. Labelling runs on Kaggle (`kaggle/worth.ipynb`), and `kaggle/worth-train.ipynb` trains one model on every finished run's labels. Loaded with UCI `WorthFile`; not built in until a trained file wins at 60+0.6.

**Training data:** every position is scored by Stardust itself: self-play games, and Lichess human games searched by Stardust (`score-games`, `kaggle/games.ipynb`). **No other engine's evaluations are used** (not Stockfish's, not Leela's, not the Lichess evaluation database). The short-term goal is a billion positions.

Older networks live in `nets/archive/` for comparison. Side experiments (root culling, probability depth, layer-stack networks, position volatility, the reduction controller, the per-move ranker) were removed; don't revive them. Everything in the repository serves playing strength.

**Where it stands (December 2026), one thread each:**
- Against Stockfish `UCI_Elo=3190` at 60 s + 0.6 s: **+134 ± 59** (32 / 18 / 10). At 200 ms per move the same build scored −86 ± 49, and at 20 ms a misleading +83: Stockfish's Elo setting is calibrated at 60+0.6 and plays far below it in fast games, so never judge against it with fast games.
- Against full-strength Stockfish at 60+0.6: 0 wins, 3 draws, 7 losses (10 games).
- The installed 1024 network is still about 29 Elo behind the archived 512 in fast games.
- Search shape against full Stockfish (`STARDUST_SEARCH_LOG`): Stardust searches ~2× the nodes per second and ~2× the nodes per move, at the same median depth (17), but Stockfish's 90th-percentile depth is 26 against our 20. Its pruning and evaluation buy more depth per node. That gap is what the search-worthiness model targets.

## Repository map

| Path | What it holds |
|---|---|
| `src/board.rs`, `movegen.rs`, `attacks.rs`, `types.rs` | Bitboards, magic sliders, fully legal move generation, FEN, Zobrist hashing, SEE. Supports Chess960. |
| `src/eval.rs` | The `Evaluator` enum: `Nnue` (default) or `Classic` (hand-written). Every evaluation returns a **score and an uncertainty**. |
| `src/nnue.rs` | The network: (768 × king buckets → 1024) × 2 perspectives → 8 piece-count buckets × 2 outputs (score, uncertainty). Incrementally updated, with a per-thread refresh cache for king moves that change bucket. File format v3 stores the king-bucket layout; The built-in network uses 8 king buckets; v2 files (one bucket) still load. |
| `src/search.rs` | Iterative-deepening PVS: aspiration windows, null move, ProbCut, singular extensions, late-move reductions, quiet and capture history, four correction-history tables (pawn, each side's non-pawn pieces, last two moves), hindsight depth adjustment for reduced moves, the search-worthiness verdict, Lazy SMP threads, time management, pondering, Syzygy probing. The largest file. |
| `src/pruning.rs` | 41 learned weights that adjust the hand-written pruning and reduction rules. All zeros gives the plain rules. |
| `src/worth.rs` | The search-worthiness model (see the stack above): file format, inference on the accumulator, and `gen-worth` labelling. |
| `src/tt.rs` | Lock-free transposition table, with four slots per 64-byte bucket and XOR-checked entries, prefetched during `make_move`. |
| `src/syzygy.rs`, `fathom/`, `build.rs` | Syzygy tablebases through vendored Fathom (C, MIT), behind the `syzygy` Cargo feature, which is on by default. |
| `src/uci.rs` | UCI front end. Options: `Hash` (default 256 MB, as CCRL testers prefer), `Threads`, `Ponder`, `UCI_Chess960`, `EvalFile`, `PruningFile`, `WorthFile`, `SyzygyPath`. |
| `src/selfplay.rs` | Engine-vs-engine games used for training data, `learn-pruning`, and the strength matches; `score-games` scores `fen\|result` lines (Lichess games) with Stardust's search. Self-play games end once the result is clear, or by tablebase with `--syzygy`. |
| `src/train.rs` | A CPU NNUE trainer with hand-written gradients (the real training is `kaggle/train_gpu.py`), plus `convert` for text → binary data. |
| `src/arena.rs` | UCI client and referee for matches against outside engines (the `versus` command and the website's Arena tab). `STARDUST_SEARCH_LOG=file` keeps each engine's last search report (depth, nodes) per move. |
| `src/server.rs`, `play.rs`, `game.rs`, `clock.rs` | The local web server, and engine calls shared by the server and the browser build. |
| `src/main.rs` | CLI subcommands. Any unknown command prints the full list. |
| `nets/` | Built-in models, compiled into the binary with `include_bytes!` and `include_str!`: `stardust.nnue`, `stardust.prune`. |
| `web/` | The static website (plain JS modules, no bundler). `web/stardust.wasm` is the browser engine and **is committed**. |
| `wasm/` | A separate crate that builds `web/stardust.wasm` without the `syzygy` feature. |
| `scripts/`, `TRAINING.md` | `quick.sh`: the standard strength check (all cores, 60+0.6 by default, SPRT; `SF=3190` plays Stockfish's Elo setting). `tune.sh` retunes the 41 search settings. Training runs on Kaggle only (TRAINING.md). |
| `kaggle/` | Notebooks for free cloud compute, started with `launch.py` (`gen`, `games`, `worth`, `harvest`, `worth-round`, `worth-train`, `train`, `status`): `generate.ipynb` (self-play data), `games.ipynb` (Lichess human games scored by Stardust), `worth.ipynb`, `worth-round.ipynb` and `worth-train.ipynb` (search-worthiness labels, rounds and training), `train.ipynb` and `train_gpu.py` (the PyTorch trainer: king buckets with a shared factor, `--init` warm start, shuffled streaming for data larger than half the RAM). |
| `tests/`, `.github/` | `perft.rs` checks move generation against published counts; `search.rs` holds search sanity tests. CI (`ci.yml`) runs on every push and pull request: fmt, clippy, tests, the wasm build, and an engine job (perft, a UCI game on a clock, bench, Python and notebooks parse). Both jobs must pass before a pull request merges; main cannot be force-pushed or deleted. `release.yml` builds Windows, Linux (AVX2 and x86-64-v2) and macOS binaries and publishes on a `v*` tag. |
| `PAPER.md` | The working paper: the two-network architecture, and what was tried, what worked and what failed. |
| `data/` | Local scratch space (git-ignored): logs, training data, match scripts, and `limit.sh`. |

## Build, test, run

```bash
cargo build --release                 # target/release/stardust, a UCI engine
cargo test --release                  # unit, perft and search tests
cargo fmt                             # rustfmt.toml sets use_small_heuristics = "Max"
cargo run --release -- serve          # website with Arena at http://localhost:8080
./target/release/stardust bench       # fixed search benchmark
./wasm/build.sh                       # rebuild web/stardust.wasm (needs: rustup target add wasm32-unknown-unknown)
```

## How to judge a change

Playing strength is the only measure that counts.

- **Measure with matches, long games first.** Strength at slow time controls is what the rating lists measure, so it comes first; fast games are only a screen.
  - `scripts/quick.sh [NET] [WORTH]` is the standard check: all cores, 60 s + 0.6 s, SPRT with wide bounds. `SF=3190` plays Stockfish's Elo setting, `MS=20` a fast screen.
  - `stardust match` compares settings or networks inside one binary; `stardust versus --a X --b Y` plays any two UCI programs (`--tc 60+0.6` or `--movetime`). Setting `--elo0` and `--elo1` equal plays every game instead of stopping early.
- **Other numbers don't prove anything.** Faster nodes per second, deeper reported depth, or a lower held-out training loss can all come with an Elo *loss*. Several pruning models with better held-out loss made the engine weaker. See PAPER.md.
- **Calibrating against Stockfish:** `UCI_LimitStrength=true,UCI_Elo=3190` at 60+0.6, never in fast games. Full strength is the next yardstick. Stockfish's Elo setting is rough; an anchored gauntlet against CCRL-rated engines is the citable number (issue #13).
- **Never train on another engine's evaluations.** Stockfish is only an opponent. Lichess games are used only for their moves and results; every score comes from Stardust's own search.
- **Only replace a model in `nets/` after a match win.** That covers the network, the search-worthiness model and the pruning weights. Keep the old file in git history.

## Constraints and preferences

- **No new dependencies.** Everything is written here. The only exceptions are Fathom (vendored C) and `cc`, which builds it. Ask before adding a crate.
- **Compute:** heavy work (data, labels, training) belongs on Kaggle, which is the only cloud in use (5 CPU notebooks at once, 30 GPU hours a week; `data/selfplay-keeper.sh` keeps the slots filled, search-worthiness labelling first). Strength tests may use all but one of the author's cores, with `nice`.
- **Git:** the author wants each finished change committed and pushed to `main` straight away (admins bypass the PR checks). Commit with explicit paths, never `git commit -a`. Website work sometimes happens on a separate branch (for example `website-dither`).
- **Releases:** binaries must embed the network, carry the version in the file name and UCI id, and include a Windows AVX2 exe; CCRL testers pick engines from release announcements on their forum, posted by the author.
- **Rebuilding `web/stardust.wasm` changes the live site** on its next deploy, so ask before doing it.
- **Adding a web file:** the local server embeds every web file with `include_str!` in `src/server.rs`. A new file needs a route there too, or `serve` returns 404 for it.
- **The browser build** has one thread and no tablebases. Code shared with it (`play.rs`, `clock.rs`) must stay WASM-safe: no threads, no file system, use `crate::clock::Instant`, not `std::time::Instant`.
- **Style:**
  - Short, plain module doc comments (`//!`) that explain *why*.
  - Small functions, no unnecessary abstraction.
  - Keep `cargo test` and `cargo fmt` clean.

## History: what worked and what didn't

| Change | Result |
|---|---|
| NNUE vs hand-written evaluation | +395 ± 67 |
| 512-neuron network vs 256 | +42 ± 21, then +24 ± 22 on fresh openings |
| Learned pruning (26 weights) vs hand-written rules | +43 ± 20 |
| 12 more learned settings | +91 ± 20 |
| 3 more (ProbCut, capture history) | +23 ± 18, +26 ± 17 |
| 4 threads vs 1 | +195 ± 50 |
| Bucketed TT, prefetch, one-pass network output, Syzygy | +18 ± 18 |
| Retraining the 41 pruning weights (two more rounds) | −6 ± 17, −4 ± 19 (plateaued) |
| Controller v1 (picks reductions) vs formula | about 0 to −11 |
| Controller v2: wider options, built on the learned weights | **−40 ± 17**. Its held-out cost was worse than the formula's. The code is in `git stash` on the author's `main` checkout. |
| Most aggressive learned skip model | −105 |
| 8 king buckets, warm-started from the 512 network, 85M positions (45M fresh Kaggle self-play), trained on a Kaggle T4 with keep-best | **+56 ± 19** (592 games, SPRT passed). A first try on 43M positions overfit after one epoch. |
| 1024-wide network vs the 512 (fast games) | −70 ± 32 early, −29 ± 27 after more training; still behind |
| Per-move search-worthiness ranker | −149 and −130; reduce/skip only: −72 ± 29. Retired |
| Correction history (4 tables) | +2 ± 13 (1200 games), kept |
| Hindsight depth adjustment | +4 ± 13 (1200 games), kept |
| 1024 network vs Stockfish `UCI_Elo=3190`, 60+0.6 | **+134 ± 59** (60 games); −86 ± 49 at 200 ms |
| vs full-strength Stockfish, 60+0.6 | 0 / 3 / 7 (10 games) |

**The lessons:** learning from game results (nudged settings played against their opposites) worked. Predicting individual pruning decisions, or each move's depth, did not: the per-move signal is too noisy and deepening blew up the tree. The position-level search-worthiness model, labelled by deliberately deep searches, is the current bet, alongside a stronger network from more data. Stardust gains relative to its opponents as time grows, so long games are the measure.

## Open threads

The issue tracker on GitHub lists open work with what "done" means. The main threads:

- **Search-worthiness model:** trained in rounds on Kaggle (`launch.py harvest`, `launch.py worth-round N`); each round's `results.txt` has the depth check and the 60+0.6 results against the last champion and against no model. Locally, test a `.worth` with `stardust depth-check --worth model.worth` first (minutes), then `scripts/quick.sh nets/stardust.nnue model.worth` at 60+0.6. Build it in only after it wins. Its first layer is cached by position hash; the pure inference cost is about 20% in endgames and close to nothing in middlegames.
- **Evaluator:** warm-started training stalls after one pass at the current learning rate (issue #12); retrain until the 1024 beats the 512 (issue #3), then grow the width as data allows.
- **Data:** toward a billion positions from self-play and Stardust-scored Lichess games (issue #5).
- **Time management** for long games (issue #2).
- **Anchored rating** against CCRL-rated engines (issue #13) before announcing improvements.
- **Live site:** it still runs an older `web/stardust.wasm`; rebuild only with the author's yes.
