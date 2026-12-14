# Roadmap: toward 3600+ and full-strength Stockfish

The goal is to stand level with Stockfish at full strength. That is roughly a 400 Elo climb from where Stardust is today. Every item below is judged the same way: **a match at 60 s + 0.6 s with SPRT** (`scripts/quick.sh`), never by nodes per second, depth or training loss alone.

## Where we stand (December 2026)

- About 3200: **+134 ± 59** against Stockfish `UCI_Elo=3190` at 60+0.6, one thread each.
- Against full Stockfish at 60+0.6: 0 wins, 3 draws, 7 losses.
- Same median depth as Stockfish (17), but its deep lines go much further (90th percentile 26 against our 20). Stockfish searches about half our nodes per second, but its pruning and evaluation buy more depth per node.
- Data rule: every training score comes from Stardust's own search. Stockfish's networks learn from Leela data, so we must make up for that with our own compute.

## Milestones

| | Gate | Meaning |
|---|---|---|
| M1 | +150 or more against `UCI_Elo=3190`, 300+ games at 60+0.6 | About 3300-3350 |
| M2 | First CCRL rating published | An anchored number for the paper |
| M3 | 25% or more against full Stockfish, 100+ games at 60+0.6 | About 200 Elo behind |
| M4 | 40% or more against full Stockfish | Top-10 level engine |
| M5 | 50% against full Stockfish | The goal |

## 1. Search-worthiness model (first priority)

- [x] Labels compare a deep search with a depth-6 search, not the static score
- [x] All 5 of Kaggle's CPU slots work on it; training runs on CPU (the GPU queue held a 20-second job for 8 hours)
- [x] First model on the new labels (280k): +29 ± 55 after 24 games at 60+0.6, stopped early
- [x] Label the positions the search actually asks about, from inside searches (`--tree`), at depth 12 against 6: about 4× the labels per hour of depth 16
- [ ] Model on 1M+ tree labels; test with the same evaluator on both sides: `BASE=nets/stardust.nnue scripts/quick.sh nets/stardust.nnue new.worth`
- [x] First GPU model (238k game-position labels): −82 ± 21 in 600 games at 50 ms. It flags 46% of positions worthy (no pruning there) and only 2% dead, so it costs pruning and buys no depth
- [ ] Tune the worthy and dead thresholds by match, not by recall (#4): every training run now screens six versions, from today's to dead-only
- [x] Decision labels: nodes from real searches, testing the actual verdicts (is searching less safe? does deeper find more?), about 8× the labels per hour (`gen-worth --decide 1`)
- [x] Harvested labels: every asked node of a depth-16+ search, judged by the same search's own shallower and 3+ deeper results, about 4M labels an hour per core (`gen-worth --decide 2`)
- [x] Rounds of about six hours, each model played against the last champion at 60+0.6 (`launch.py worth-round N`)
- [x] Depth check in every round: nodes and time to a fixed depth with and without the model (`stardust depth-check`). The GPU model above needed 1.31× the nodes, which explains its loss
- [x] A small local gauge model, about 16× smaller (32 per side → 32 → 32 → 2), trained on one core (`scripts/worth-small.sh`)
- [ ] Round 1 (15 Dec), then a round every ~6 hours; build in the first champion that beats no model at 60+0.6
- [x] Search context as inputs: depth left, margin to alpha, evaluator uncertainty (#21); model version 4 has two outputs, worthy and safe
- [x] Verdict statistics after each search (#26)
- [x] Cache the model's first layer by position (#11): 2× faster with a model in endgames
- [ ] Faster inference, so it can be asked at more nodes (#11)
- [ ] Widen where it acts: deeper nodes (now 2 to 10 plies), and move-level verdicts for late moves
- [ ] Build the winning model into the binary (like `nets/stardust.nnue`) once it passes at 60+0.6
- [x] One million labels, then ten million: harvesting makes 10-17 million per Kaggle session-hour

## 2. Evaluator (NNUE)

- [ ] Get the GPU training running again and beat the archived 512 network (#3, #12)
- [ ] Direct 512 vs 1024 match at 60+0.6: the paper's cleanest test of evaluator width (static scores already agree with correlation 0.99, `stardust compare-nets`)
- [ ] **Hidden layers** after the input layer (for example 1024 → 16 → 32 → 1 per output bucket). Every top engine has them; ours goes straight from 1024 to the output
- [ ] Threat inputs (#14)
- [ ] Grow the data: a billion positions (#5), without duplicates (#20)
- [ ] Each new network plays the next round of self-play, so the data keeps getting stronger
- [ ] Larger input layer (1536 or 2048) once the data supports it

## 3. Search

- [ ] Continuation history at 4 and 6 plies back (now 1 and 2)
- [ ] Pawn-structure history for quiet move ordering
- [ ] Threat-aware history (is the moving piece attacked, is the target square attacked)
- [ ] Retune all search settings at a long time control after every new network (`scripts/tune.sh`)
- [ ] Time management that uses how much of the search went to the best move (#2)
- [ ] Multi-thread scaling checked at 4 and 8 threads, since rating lists also test 4-CPU versions

## 4. Measurement and release

- [ ] Every change: 60+0.6 SPRT; anything touching the search keeps `bench` deterministic
- [ ] Each month: 100 games against full Stockfish at 60+0.6, logged here
- [ ] Anchored gauntlet against CCRL-rated engines (#13)
- [ ] v2.0.0 with both trained models, then submit it to CCRL

## Compute plan

- Kaggle (5 CPU sessions at a time): one runs search-worthiness rounds, one after another; the other four harvest labels for the next round (2 hours each). The keeper script on the author's machine starts them as slots free up. NNUE data is paused; `DATA=1` gives it a slot back.
- The author's machine runs no training. Local work stays under 20% of the CPU: tests, short checks and the paper's measurements.
