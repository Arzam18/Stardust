# Learned Adaptive Search Pruning with Compact Neural Evaluation in Computer Chess

*Working title. Research draft, started 9 December 2026, last updated 14 December 2026. Stardust, an open-source chess engine: [github.com/farilyaz/Stardust](https://github.com/farilyaz/Stardust).*

> **Status of this draft.** Sections 1 to 5 describe the system as it stands in the repository today. Section 6 reports every result measured so far, including the negative ones. The rows marked *pending* are experiments that are running now; they fill in as rounds finish (Section 6.6). Notes for the author are in [Appendix C](#appendix-c-notes-for-the-author).

## Abstract

A chess engine spends most of its time deciding which lines not to look at. Modern engines make that decision with hand-written rules, tuned constants and a neural evaluator that scores positions. Stardust gives part of the decision to a second, small neural network inside alpha–beta search. A compact NNUE evaluator (1,024 neurons per side, 12.6 MB) scores positions and estimates its own error. A separate *search-worthiness* network reads its own copy of the board plus the search context and decides, at each eligible node, whether to protect it from pruning, search it shallower, or leave it to the usual rules.

We report four things. First, doubling the evaluator barely changes what it says but does change what the engine plays: the 512- and 1,024-neuron evaluators score 10,000 self-play positions with a correlation of 0.989, and agree equally well with Stockfish's network, which is 8.6 times larger (rank correlation 0.926 each). Yet at depth 10 they pick different moves in 35% of positions, more often than one extra ply changes the move (14%). Whether those different moves are better is a question only games can answer. Second, learning the search's 41 pruning constants from game results gave the largest single gain (+43, +91 and +26 Elo in three successive rounds at 50 ms per move). Models that learned individual pruning decisions predicted better than the rules but never played better (−8 to −149 Elo). Third, Stardust v1.0.0 scored +134 ± 59 Elo against Stockfish limited to `UCI_Elo` 3190 at 60 s + 0.6 s per game. Fourth, a new labelling method harvests training labels from every eligible node of one depth-16+ search, 4.3 million labels per core-hour against 67,000 for searching each node again. The search-worthiness network's effect on playing strength is being measured in six-hour rounds; the first models lost strength by flagging too many positions worthy.

**Keywords:** computer chess, alpha–beta search, selective search, learned pruning, late-move reductions, NNUE evaluation, self-play

## 1. Introduction

In 1997 Deep Blue beat Garry Kasparov in a six-game match [1]. Twenty-three years later, Stockfish 12 put a small neural network inside the alpha–beta search of a program that runs on a phone [2]. The network, an *efficiently updatable neural network* (NNUE), is cheap enough to evaluate at every node because a move changes only a few of its inputs.

Shannon estimated about 10¹²⁰ possible games of chess [3]. No program searches more than a sliver of that tree. Alpha–beta search skips any line that provably cannot change the result, and modern engines go much further: they *forward-prune* moves that probably cannot matter, and they *reduce* late moves, searching them a few plies shallower than the rest. A ply is one move by one side. These rules are what let an engine reach depth 30 in seconds. They are also where it goes wrong.

Consider an attack that seems to win a rook. The defender can give a check, trade queens, or quietly move a pawn to give the king an escape square. If the pawn move comes late in the engine's move ordering, it gets the shortest search, or none. Yet that move may refute the whole attack, and the refutation may only show five or ten moves deeper. A sacrifice works the other way: it looks losing until the search is deep enough to see the mate. **Which branches deserve the time?**

This paper is built on one hypothesis: *at the strength level of modern engines, extra depth in the right lines is worth more than a bigger evaluator.* A larger network may score a position a little more accurately, but most of that difference disappears once both are inside the same search (Section 2). The search, by contrast, discards information every time it prunes. We therefore spend our training compute on a second network whose only job is to say where the search should look harder and where it can look less.

**Research question.** What is the marginal gain in playing strength from spending additional training compute on branch selection rather than on position evaluation?

**Contributions.**

1. A measurement of how much two evaluators of different size disagree, statically, inside the search and against a much larger network (Section 2).
2. A two-network design in which a search-worthiness network, initialised from the evaluator's own neurons, issues one of three verdicts per node (Section 3).
3. A formulation of pruning as a budgeted decision with labels that test the search's own decisions (Section 4), and a way to harvest those labels from a single deep search at 65 times the previous rate (Section 5).
4. Match results for every design we tried, including five negative ones (Section 6).

## 2. How much does a bigger evaluator know?

If depth matters more than evaluation, two evaluators of different size should agree on most positions, and their disagreements should matter less than one extra ply of search. We tested this directly with the archived 512-neuron evaluator and the current 1,024-neuron one. Both were trained by the same code on positions scored by Stardust itself.

**Method.** `stardust compare-nets` plays self-play games from random openings and stops at a random ply (0 to 79). At each position not in check it records both networks' static scores. At every fourth position it also searches to depth 10 with each network and once more with the 1,024-neuron network at depth 11.

![Static scores from the 512- and 1,024-neuron evaluators on the same self-play positions lie close to the line of equal scores.](assets/paper/fig-evaluators.svg)

*Figure 1. Static scores of the same positions from both evaluators, in centipawns from the side to move's perspective. The dashed line marks equal scores.*

| Measure | 512 vs 1,024 neurons |
|:---|---:|
| Positions | 10,000 |
| Correlation of static scores | 0.989 |
| Mean absolute difference | 45.6 cp |
| Median / 90th percentile difference | 31 / 102 cp |
| Within 25 / 50 / 100 cp | 43.8% / 69.2% / 89.7% |
| Same side ahead, where either says ±50 cp or more (8,430 positions) | 97.3% |
| Same move at depth 10 (2,500 positions) | 64.5% |
| *Reference:* the 1,024-neuron network at depth 10 vs depth 11 | 86.1% |

*Table 1. Agreement between the two evaluators. The last row is the yardstick: how often one more ply of search changes the move chosen with the same network.*

Two positions illustrate the range. On the left, a position with the median disagreement. On the right, the largest disagreement among positions both networks call within ±6 pawns.

| Typical disagreement | Largest disagreement |
|:---:|:---:|
| ![A middlegame position where the two evaluators differ by the median amount.](assets/paper/board-typical.svg) | ![The position where the two evaluators differ most.](assets/paper/board-largest.svg) |

*Figure 2. Positions from the comparison, drawn with the engine's own piece set. Scores are from the side to move. Right: the 512-neuron network gives Black +569 cp, the 1,024-neuron network +11. Black's queen simply takes the rook on h8, and a depth-16 search scores the position +2,095 cp for Black. One ply of search settles what the two static scores disagree about.*

**Interpretation.** The networks agree on who is better in nearly every position with a clear advantage, and seven in ten scores are within half a pawn. The search, however, amplifies the remaining differences: in many positions two or three moves are nearly equal, and a few centipawns decide among them. The two networks then choose different moves in 35.5% of positions, while one more ply changes the move in only 13.9%. This contradicts the simplest form of our hypothesis. Doubling the evaluator does change the engine's choices more than one extra ply of search does. A different move is not necessarily a better one, though, and most of these are choices between near-equal moves. Width does still help in direct play: the 512-neuron evaluator beat the 256-neuron one by +42 ± 21 and +24 ± 22 (Section 6.3). A direct match between the 512- and 1,024-neuron evaluators at 60 s + 0.6 s has not been played yet; it is the cleanest test of the hypothesis and is listed as pending. Until it is played, the evidence is mixed: the static scores say width buys little information, and the move agreement says it buys a different engine.

**A much larger network.** For scale, we also scored 3,000 of the same positions with Stockfish's current network (109 MiB, 86,896 inputs into a 1,024-wide first layer, about 8.6 times Stardust's file size), as an analysis only. Its scores are in Stockfish's internal units, so the rank correlation is the fairest measure.

| Measure, 3,000 positions | 512 neurons vs Stockfish | 1,024 neurons vs Stockfish | 512 vs 1,024 |
|:---|---:|---:|---:|
| Rank (Spearman) correlation | 0.926 | 0.926 | 0.976 |
| Linear correlation, scores clipped to ±1,000 | 0.857 | 0.858 | 0.988 |
| Same side ahead, where either says ±50 or more | 92.7% | 93.1% | 97.4% |

*Table 2. Doubling Stardust's evaluator does not bring its scores any closer to a network 8.6 times larger. The two Stardust networks are much closer to each other than either is to Stockfish's, which was trained on different data. No Stockfish output is used in any training data.*

## 3. The architecture

Stardust is a principal variation search (PVS) engine written in Rust. Its search uses a shared transposition table, several threads (Lazy SMP), Syzygy endgame tablebases, four correction-history tables that adjust the static score by pawn structure, each side's other pieces and the last two moves, and *hindsight reductions* that adjust a reduced move's depth once its static score is known. Forty-one constants in its reductions, pruning margins, null-move pruning, ProbCut, singular extensions and quiescence search are learned from game results (Section 6.1). Two networks sit inside this search.

![The evaluator scores positions; the search-worthiness network reads its own copy of the board and the search context and tells the search where to spend depth.](assets/paper/fig-architecture.svg)

*Figure 3. The two networks. Blue: the evaluator. Orange: the search-worthiness network. Dashed arrows are initialisation (left) and a shared input (right).*

### 3.1 The evaluator

The evaluator is an NNUE. Its inputs are the 768 piece-square features (6 piece types × 2 colours × 64 squares), seen from each side and conditioned on 8 king-location buckets. They feed 1,024 neurons per side, updated incrementally as moves are made and undone. The two halves are clipped, squared (SCReLU) and passed to one of 8 output buckets chosen by the material left. It has two outputs: the score and an estimate of its own absolute error. The pruning margins widen when that error is large, so the search trusts the static score less where the network is unsure.

| Property | Value |
|:---|:---|
| Inputs | 768 piece-square features × 8 king buckets, both perspectives |
| First layer | 1,024 per side, incremental |
| Activation | squared clipped ReLU |
| Output | 8 material buckets × 2 outputs (score, expected error) |
| File size | 12,650,604 bytes |
| Training data | Stardust self-play, and Lichess games scored by Stardust's search |

*Table 3. The evaluator. Every training score comes from Stardust's own search; no other engine's evaluations are used.*

### 3.2 The search-worthiness network

The second network answers a narrower question than the evaluator: *at this node, with this much depth left and this far below the bound, is it safe to search less, and would searching more find something?*

- **Input layer.** Its own 512 neurons per side, updated incrementally like the evaluator's. They start as a copy of the evaluator's 512 most important neurons, ranked by the size of their output weights, and are then fine-tuned at a tenth of the learning rate. The network therefore starts from what the evaluator already knows about the position, and learns from far fewer labels than training from scratch would need.
- **Search context.** Three inputs that the board alone cannot provide: the depth left (÷10), the static score minus α (clipped to ±1,000 cp, ÷400), and the evaluator's expected error (clipped to 1,000, ÷200).
- **Head.** 1,027 → 32 → 32 → 2, with ReLU, giving two probabilities: *worthy* and *safe*.

At a node that is not on the principal variation, not in check, has no excluded move and has 2 to 10 plies left, the search asks the network and acts on its verdict.

| Verdict | Condition | What the search does |
|:---|:---|:---|
| Worthy | P(worthy) ≥ τ_w | No forward pruning at this node (move-count, futility, history and exchange filters), if ≤ 8 plies remain and the static score is at or below α |
| Dead | otherwise, P(safe) ≥ τ_s | Search the node 1 ply shallower, 2 if 6 or more plies remain |
| Unsure | otherwise | The usual rules |

*Table 4. The three verdicts. Thresholds τ_w and τ_s are set on held-out labels (Section 4.3).*

![At a worthy node nothing is pruned; at a dead node every move is searched shallower; elsewhere the usual rules apply.](assets/paper/fig-verdicts.svg)

*Figure 4. What each verdict does to one node's subtree.*

The design is the result of two failures. A per-move network that set each move's depth lost 130 to 149 Elo (Section 6.2), and a version that read the evaluator's accumulator directly through a tiny head (2 × 1,024 → 8 → 1) could not tell positions apart well enough. Giving the network its own input layer, initialised from the evaluator, fixed the second problem; asking one question per node rather than per move fixed the cost of the first.

## 4. A budgeted decision problem

### 4.1 The decision

At a node *n* with *d* plies left, the search must choose how much effort the node gets. Call the choices *reduce* (search *n* to depth *d* − δ, with δ = 1, or 2 when *d* ≥ 6), *normal* (the usual rules, including their own pruning) and *protect* (no forward pruning at *n*). The engine's node budget is fixed by the clock, so every node saved here is spent elsewhere, usually as one more iteration of the whole search.

Effort grows exponentially with depth. With an effective branching factor *b*, a search to depth *D* costs about *bᴰ* nodes, so the depth reached on a budget of *N* nodes is

$$D \approx \frac{\log N}{\log b}.$$

| Effective branching factor *b* | Nodes for depth 20 | Nodes for depth 40 |
|---:|---:|---:|
| 2.0 | 1.0 × 10⁶ | 1.1 × 10¹² |
| 1.6 | 1.2 × 10⁴ | 1.5 × 10⁸ |
| 1.3 | 1.9 × 10² | 3.6 × 10⁴ |

*Table 5. Why depth cannot simply be bought. More threads or a faster network multiply N by 10 to 60, worth 3 to 6 plies at b = 2. Lowering b is the only way to much greater depth, and that is exactly what pruning does, at the risk of discarding the line that matters.*

### 4.2 What the labels measure

A pruning decision is wrong only if it changes what the search concludes. For a node searched in a window with lower bound α, the search concludes one thing: whether the node's value is above α. Let *v*ₖ be the node's value when searched to depth *k*. We define two labels:

$$\text{safe}(n) = \mathbb{1}\left[\, v_{d-\delta} > \alpha \;\Leftrightarrow\; v_{d+3} > \alpha \,\right]$$

$$\text{worthy}(n) = \mathbb{1}\left[\, v_{d+3} > \alpha \;\wedge\; v_{d} \le \alpha \,\right]$$

A node is *safe* when searching it less reaches the same conclusion as searching it 3 plies more. It is *worthy* when the deeper search finds the node above α and the normal search does not: something the usual search would have missed, such as a quiet defence or a sacrifice.

This replaces an earlier, looser target: a position was "worthy" when a depth-16 search beat a depth-6 search by 100 centipawns. That target counted improvements that change nothing (the first move already wins) and missed small ones that change everything (a defence worth 30 centipawns that holds a draw). It also flagged 21% to 46% of positions, which is far too many to protect without losing depth (Section 6.4).

### 4.3 Thresholds

The network outputs probabilities, and the thresholds turn them into verdicts. Both are set on held-out labels:

- τ_w catches a chosen share *r* (the recall) of worthy labels; *r* = 0 never protects.
- τ_s is the (1 − *m*) quantile of P(safe) over unsafe labels, so at most a share *m* of unsafe nodes are searched shallower; *m* = 0 never reduces.

Each training run writes several (*r*, *m*) versions, from cautious (*r* = 0.3, *m* = 0.05) to aggressive (*r* = 0, *m* = 0.2), and lets games choose among them, because the right trade-off depends on how much depth a saved node buys.

## 5. Data flow and inference cost

### 5.1 Harvesting labels from one search

The obvious way to make a label is to take a node, then search it three times from an empty table: shallower, normally and deeper. That gave 67,000 labels per core-hour. Most of the work is wasted, because one deep search already contains the answer for thousands of nodes.

Iterative deepening searches the root to depth 1, then 2, then 3, and so on. A node at ply *p* is therefore visited in iteration *k* with *k* − *p* plies left, in iteration *k* + 1 with one more, and so on. A single search to depth 16 or more has already searched most of its nodes shallower, at the depth asked, and 3 or more plies deeper. Stardust records every node's result during the search: exact, a lower bound or an upper bound, with the depth searched. Afterwards, each asked node is labelled from its own later and earlier results.

![Iterative deepening already searches each node shallower, as asked, and deeper, so every asked node in one deep search becomes a label.](assets/paper/fig-harvest.svg)

*Figure 5. Harvesting. A bound that cannot decide "above α" is dropped; so is a node whose results at one depth disagree.*

Three rules keep the labels varied: positions come from self-play games (3,000 nodes a move, every 8th position), each search keeps at most one label per position and depth, and at most 150 labels per depth, so the very common shallow nodes do not crowd out the rare deep ones.

| Label kind | Source | Labels per core-hour | Worthy | Safe to reduce |
|:---|:---|---:|---:|---:|
| Score labels, game positions | depth 12 vs depth 6, empty table | ≈ 8,000 | 21.5% | — |
| Score labels, nodes from inside searches | depth 12 vs depth 6, empty table | ≈ 8,000 | 31.5% | — |
| Decision labels, one node per search | that node searched 3 times, empty table | 67,000 | 3% | 83% |
| **Harvested decision labels** | every asked node of one depth-16+ search | **4,300,000** | **1.5%** | **97%** |

*Table 6. Label kinds. "Worthy" for score labels means the deep search beat the short one by 100 cp; for decision labels it is the definition in Section 4.2. Samples: 400 positions each for score labels, 300 for single-node decision labels, 20,421 for harvested labels (one core, 17 s).*

The harvested labels say that searching less is safe far more often (97% against 83%). Both numbers are honest; they measure different searches. The single-node labels search from an empty table, with no move ordering history, which makes shallow searches unusually unreliable. The harvested labels come from the search as it actually runs, with its tables warm, and so describe the decisions the engine really makes.

| Depth left | Labels | Safe to reduce | Worthy |
|---:|---:|---:|---:|
| 2 | 3,450 | 95% | 2.3% |
| 3 | 3,450 | 96% | 1.1% |
| 4 | 3,392 | 97% | 1.2% |
| 5 | 3,195 | 98% | 1.9% |
| 6 | 2,602 | 98% | 1.7% |
| 7 | 1,662 | 98% | 1.3% |
| 8 | 1,211 | 97% | 1.3% |
| 9 | 825 | 97% | 0.7% |
| 10 | 634 | 95% | 0.8% |

*Table 7. Harvested labels by depth left, from one core in 17 seconds. Deep nodes are rarer because a search has fewer of them.*

### 5.2 One training round

Training runs on free Kaggle CPU sessions (4 cores, up to 12 hours each, 5 at a time). A *round* takes about six hours on one session, while the other four harvest labels for the next round.

![One round: harvest, train, set thresholds, check depth, screen, then play the new model against the last champion at 60+0.6.](assets/paper/fig-pipeline.svg)

*Figure 6. One search-worthiness round. Each round's champion is the next round's opponent, so every round answers "is the new version better than the last one?" directly.*

| Step | Time | Output |
|:---|---:|:---|
| Harvest labels | 1 h | 10 to 17 million labels |
| Train (all harvests so far, ≤ 30 million) | ≤ 40 min | one network, early stopping on held-out loss |
| Write threshold versions | seconds | 4 versions |
| Depth check: nodes and time to depth 13 on 40 positions, with and without | minutes | does the model buy depth? |
| Screen each version at 10 s + 0.1 s, 80 game pairs | ≈ 1 h | the best version |
| 60 s + 0.6 s: new vs last champion, new vs no model | remaining ≈ 3 h | the verdict and the next champion |

*Table 8. One round. The depth check is fast and has little noise; the games decide.*

### 5.3 What inference costs

The network is asked at most nodes with 2 to 10 plies left, so its cost is paid millions of times a second. Its incremental first layer is cheap; the head (1,027 × 32 + 32 × 32 + 32 × 2 ≈ 34,000 multiply–adds) is not. Positions recur across iterations, so each thread caches the first layer's output by position hash (16,384 entries) and adds the context afterwards.

| Configuration, endgame position | Nodes per second | Depth reached |
|:---|---:|---:|
| No model | 3.7 M | 30 |
| Model, before the cache | 0.98 M | 25 |
| Model, with the cache | 2.06 M | — |
| Model that never acts (pure cost), fixed depth 26 | 2.76 M vs 3.43 M | same nodes |

*Table 9. Inference cost, one thread on an Apple M2. The pure cost is about 20% in endgames and close to zero in middlegames, where evaluation dominates. A model has to save more than this in nodes to buy depth.*

## 6. Experiments and results

All games are paired: each opening is played twice with colours reversed. Elo differences are 400 log₁₀(*p* / (1 − *p*)) for a score fraction *p*, with approximate 95% margins. One thread per engine unless stated.

### 6.1 Learning the search's constants from game results

Twenty-six weights adjust the hand-written rules; all zeros reproduce them exactly, node for node. Training uses simultaneous perturbation (SPSA): each step nudges every weight by ±1 at random, plays a pair of games between the nudged settings and their opposite, and moves the weights toward the winner. The first round used 25,000 pairs at 6,000 nodes per move, about an hour on eight cores. Two later rounds made 12 and then 3 more constants learnable.

| Comparison, 50 ms per move | Games | W / D / L | Elo |
|:---|---:|:---:|---:|
| 26 learned settings vs hand-written | 600 | 233 / 198 / 169 | +37 ± 22 |
| same, fresh openings | 600 | 233 / 208 / 159 | **+43 ± 20** |
| 38 learned settings vs the 26 | 600 | 256 / 218 / 126 | +77 ± 19 |
| same, fresh openings | 600 | 275 / 204 / 121 | **+91 ± 20** |
| same, 200 ms per move | 300 | 119 / 115 / 66 | +62 ± 28 |
| 41 learned settings vs the 38 | 600 | 196 / 248 / 156 | +23 ± 18 |
| same, fresh openings | 600 | 202 / 241 / 157 | **+26 ± 17** |

*Table 10. The largest single gain in the project. The biggest change was in quiescence search, which now keeps captures that need up to about 465 cp to reach α, where the hand-written rule gave up at 180.*

### 6.2 Learning individual decisions: five negative results

Before the search-worthiness network, three designs learned from single decisions sampled during self-play. At a random decision the search tried one action, then searched the same move again at full depth as a reference.

| Design | Offline result | At equal time, 50 ms per move |
|:---|:---|---:|
| Reduction controller (15 → 16 → 8), adjusts the reduction by −1 to +2 plies | held-out cost 0.666 vs 0.821 for the formula | −10 to +4 ± 17 |
| Same, also shown the evaluator's accumulator | held-out loss 0.05582 → 0.05545 | not played |
| Shown the evaluation after the move | held-out loss 0.0558 → 0.0490 | −22 to +6 ± 30 |
| Replaces the skip rules | skips 74% of moves at depth 4 (rules: 62%) at equal misses | **−105 ± 30**, −80 ± 30 |
| Per-move ranker, 12.8 M and 13.6 M labels | reducing ≥ 2 plies touches 31% of useless moves, 1.6% of valuable ones | **−149 ± 22**, −130 ± 23 |

*Table 11. Every model predicted better than the rules it replaced, and none played better.*

Three reasons seem likely. The reference is local: a "miss" counts any move that would have beaten α, whether or not it changes the move played. The engine changes what it sees: a policy trained on one engine's decisions visits different positions once it is in charge. And inference costs time: a shortened search often finds the same information cheaply by itself. The ranker failed for a fourth reason: about 9% of moves were valuable, so many moves crossed the threshold for an extra ply, and at a fixed depth the tree grew threefold.

The decision-level data also show the trade-off any pruning model has to manage. Across 8,208,189 sampled decisions, adding one ply to the usual reduction at 4 to 5 plies left cut mean relative work from 0.544 to 0.198, and raised missed bound crossings from 3.53 to 6.86 per thousand decisions.

![Mean relative work and missed bound crossings by assigned reduction and remaining depth.](assets/paper/reduction-effects.svg)

*Figure 7. Randomised reduction trials. Each point represents between 816,901 and 1,235,464 decisions; the zero offset is the usual reduction.*

| Depth left | Extra reduction | Decisions | Misses per 1,000 | Mean relative work |
|:---|---:|---:|---:|---:|
| 4–5 plies | 0 | 1,234,675 | 3.53 | 0.544 |
| 4–5 plies | +1 | 1,235,464 | 6.86 | 0.198 |
| ≥ 6 plies | 0 | 817,066 | 2.43 | 0.455 |
| ≥ 6 plies | +1 | 816,922 | 4.01 | 0.235 |

*Table 12. One extra ply of reduction saves about a third of the work for a few extra misses per thousand. The question is which few.*

### 6.3 Strength against Stockfish

Stockfish's `UCI_Elo` option limits its strength to a target rating. It is a rough yardstick, not a rating list, but it is the same yardstick for every build.

| Stardust build | Stockfish setting | Time control | Games | W / D / L | Elo |
|:---|:---|:---|---:|:---:|---:|
| 26 learned settings, earlier evaluator | `UCI_Elo` 3190 | 200 ms per move | 100 | — | −182 ± 51 |
| 38 learned settings, earlier evaluator | `UCI_Elo` 3190 | 200 ms per move | 100 | — | −196 ± 60 |
| 41 learned settings, 256-neuron evaluator | `UCI_Elo` 3190 | 200 ms per move | 100 | 30 / 24 / 46 | −56 ± 66 |
| 41 learned settings, 512-neuron evaluator | `UCI_Elo` 3190 | 200 ms per move | 100 | 19 / 27 / 54 | −127 ± 46 |
| **v1.0.0** (1,024 neurons, 41 settings) | `UCI_Elo` 3190 | **60 s + 0.6 s** | 60 | **32 / 18 / 10** | **+134 ± 59** |
| v1.0.0 | full strength | 60 s + 0.6 s | 10 | 0 / 3 / 7 | — |

*Table 13. Against strength-limited and full Stockfish, one thread each. The 512-neuron evaluator beat the 256-neuron one directly (+42 ± 21 and +24 ± 22) yet scored worse against Stockfish, which shows how noisy 100-game samples are. v1.0.0 changed the evaluator and the clock at once, so its gain cannot be split between them. The 10 games against full Stockfish are a reference point, not a measurement.*

At 60 s + 0.6 s both engines reach a median depth of 17, but Stockfish's deepest lines go much further (90th percentile 26 against 20), on about half Stardust's nodes per second. Its pruning and evaluation buy more depth per node. That gap is what the search-worthiness network is meant to close.

### 6.4 The first search-worthiness models

| Model | Labels | Test | Games | W / D / L | Elo |
|:---|:---|:---|---:|:---:|---:|
| Version 3, local | 280k score labels | 60 s + 0.6 s vs no model | 24 | 5 / 16 / 3 | +29 ± 55 |
| Version 3, GPU | 238k score labels | 50 ms per move vs no model | 600 | 128 / 205 / 267 | **−82 ± 21** |

*Table 14. The first models, both on score labels (Section 4.2). The first match was stopped early; the second is conclusive.*

The verdict counts explain the loss. In a depth-14 middlegame search, the GPU model called 5,439 nodes worthy, 0 dead and 8,914 unsure: 38% of all asked nodes were protected from pruning and none were reduced. The new depth check confirms it: on 12 self-play positions, that model needed **1.31 times the nodes** and 1.38 times the time to reach depth 12. A toy model trained on 2,000 harvested labels needed 0.89 times the nodes, but picked the depth-15 move in 7 of the 12 positions against 9 without it: saving nodes is not enough on its own. The score labels taught the network that a third of all positions hide something, so it protected a third of the tree. The decision labels of Section 4.2 call 1.5% of nodes worthy, which is the scale at which protection can pay for itself.

### 6.5 The evaluator

The first eight-king-bucket evaluator gained 56 ± 19 Elo in 592 games, and its successor 33 ± 14 in 1,042 games. The 1,024-neuron evaluator's latest training run lowered held-out loss only from 0.00481 to 0.00475 before stopping (best at epoch 1 of 5). A newer candidate drew 7 of 8 games against it at 60 s + 0.6 s (+1 =7 −0) before the match was stopped to free compute for the search-worthiness network. Held-out loss is a weak guide: an earlier run whose loss rose from 0.00464 to 0.00467 still won its match.

### 6.6 Search-worthiness rounds

| Round | Labels | Depth check: nodes to depth 13 | vs no model, 60 s + 0.6 s | vs last champion, 60 s + 0.6 s | Champion after |
|:---|---:|---:|---:|---:|:---|
| Baseline: version 3 on all score labels | 14 label runs | *pending* | *pending* | — | — |
| Round 1: version 4, harvested labels | *pending* | *pending* | *pending* | — (first round) | *pending* |
| Round 2 | *pending* | *pending* | *pending* | *pending* | *pending* |

*Table 15. To be filled as rounds finish. The baseline finishes on 14 December 2026, round 1 on 15 December.*

**A small local gauge.** To learn cheaply how much the network's size matters, we also train a model about 16 times smaller on one core of the author's machine: 32 input neurons per side instead of 512, then the same 32 → 32 → 2 head (about 225,000 weights against 3.6 million). On 1,031,039 labels harvested locally in 13 minutes, it trained in under a minute (best held-out loss at epoch 7 of 12).

| Small model version (recall : dead-miss) | Nodes to depth 13 | Time to depth 13 | Same move as depth 16, of 40 |
|:---|---:|---:|---:|
| No model | 1.000 | 1.000 | 33 |
| 0.5 : 0.1 | 0.999 | 0.954 | 28 |
| 0.3 : 0.05 | 0.940 | 1.019 | 29 |
| 0 : 0.1 (reduce only) | 0.753 | 0.767 | 26 |
| 0.3 : 0.2 | 0.760 | 0.752 | 28 |

*Table 16. The gauge model's depth check on 40 self-play positions. Reducing "dead" nodes saves up to a quarter of the nodes, but at a fixed depth the chosen move matches a deeper search less often. The trade is only settled at equal time, by games.*

At equal time the trade went against the model: the 0.3 : 0.2 version scored 39 wins, 96 draws and 65 losses against no model (200 games at 10+0.1, about −45 ± 23 Elo). The quarter of nodes it saves does not pay for the moves it gets wrong, so the gauge model is a measuring tool, not a candidate.

## 7. Explorations

Techniques from other games that could transfer to this design, and where each stands.

| Idea | From | Status in Stardust |
|:---|:---|:---|
| Realization-probability search: depth set by move probability | Shogi [4] | Built as the per-move ranker; lost (Table 11) |
| ProbCut: cut when a shallow search predicts the deep one | Othello [5] | In the engine, constants learned |
| Multi-ProbCut: several depth pairs, confidence per game stage | Othello | Proposal: harvested results give every depth pair for free |
| Policy priors guiding the search | Go (AlphaZero) [6] | Proposal: order quiet moves by P(worthy) of the child |
| Sequential halving at the root | Go (Gumbel AlphaZero) | Proposal: time allocation among root moves |
| Auxiliary outputs beyond the score | Go (KataGo) | In the engine: the evaluator predicts its own error |
| Comparison training on the deep search's move | Shogi (Bonanza) | Proposal: a second loss for the evaluator |

*Table 17. Ideas from other games.*

Three directions follow from the results so far.

- **Root-level labels.** A node's label still asks a local question (above α or not). The question that matters is whether the move played at the root changes. Replaying a search with one decision changed answers it exactly, at far higher cost per label (Figure 8). Harvested labels could pick which nodes are worth replaying.
- **Move-level verdicts.** The network judges a node; the losses in Table 11 came from judging moves one at a time. A hybrid would ask the node-level network once and use the child positions' P(worthy) only to choose which late moves keep their full depth.
- **Deeper nodes.** The network acts at 2 to 10 plies left. Above that the savings per decision are larger and the decisions rarer, so inference costs relatively less.

![Two searches restore the same state and differ at one veto decision before their final choices are scored.](assets/paper/paired-replay.svg)

*Figure 8. Proposed root-level labels: replay a search with one decision changed, and score each version's final move with a deeper reference search.*

## 8. Limitations

- **Small samples against Stockfish.** The headline result is 60 games (±59 Elo). Rating-list results from CCRL will replace it.
- **`UCI_Elo` is not a rating list.** Limited Stockfish plays deliberately weaker moves, and its strength depends on the time control.
- **Correlated labels.** Labels from one search share a root and a game. Training holds out 5% of labels at random rather than whole games, so the held-out loss is optimistic. A game-level split is needed before reporting held-out accuracy.
- **Harvested labels depend on the search that made them.** They describe the engine with no model. Once a model changes the search, the positions it visits change too, which is why every model is judged by games, never by held-out loss alone.
- **Hardware.** Local results are from one Apple M2; Kaggle results from 4-core cloud CPUs. Elo differences from different machines and builds cannot be added.

## 9. Conclusion

Doubling Stardust's evaluator changed its static scores by less than half a pawn in most positions and brought them no closer to a network 8.6 times larger, yet it changed the chosen move in a third of positions, more than one extra ply does. A compact evaluator knows nearly as much; whether its different choices are better is the match still to be played. The largest gains in this project came from the search: learning its 41 constants from game results gave more than 150 Elo across three rounds, and v1.0.0 scored +134 ± 59 against Stockfish at its 3190 setting with a 12.6 MB network.

Models that learned single pruning decisions all lost, by up to 149 Elo, and the first search-worthiness models lost because they protected a third of the tree. The current design asks one question per node, learns from labels that test the search's own decision, and makes those labels 65 times faster by reading them out of a search that has already been run. Whether it buys enough depth to pay for itself is measured round by round, each version against the last, at 60 s + 0.6 s.

## References

[1] IBM. [Deep Blue](https://www.ibm.com/history/deep-blue). IBM history.

[2] Stockfish developers (2020). [Stockfish 12](https://stockfishchess.org/blog/2020/stockfish-12/). Release announcement.

[3] Shannon, C. E. (1950). [Programming a computer for playing chess](https://people.math.harvard.edu/~knill/various/queengambit/shannon_chess.pdf). *Philosophical Magazine*, 41, 256–275.

[4] Tsuruoka, Y., Yokoyama, D. & Chikayama, T. (2002). [Game-tree search algorithm based on realization probability](https://www.nactem.ac.uk/tsuruoka/papers/icga02.pdf). *ICGA Journal*, 25, 146–153.

[5] Buro, M. (1995). ProbCut: An effective selective extension of the alpha-beta algorithm. *ICCA Journal*, 18, 71–76.

[6] Silver, D. et al. (2018). [A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play](https://doi.org/10.1126/science.aar6404). *Science*, 362, 1140–1144.

[7] David-Tabibi, O., Koppel, M. & Netanyahu, N. S. (2010). [Optimizing selective search in chess](https://arxiv.org/abs/1009.0550). ICML Workshop on Machine Learning and Games.

[8] Lai, M. (2015). [Giraffe: Using deep reinforcement learning to play chess](https://arxiv.org/abs/1509.01549). arXiv:1509.01549.

[9] Björnsson, Y. & Marsland, T. A. (2000). [Risk management in game-tree pruning](https://doi.org/10.1016/S0020-0255(99)00097-3). *Information Sciences*, 122, 23–41.

## Appendix A. Reproducing the results

```bash
cargo build --release
# Section 2: evaluator agreement
target/release/stardust compare-nets --a nets/archive/stardust-512.nnue --b nets/stardust.nnue --count 10000 --depth 10 --csv nets-cmp.csv
node assets/paper/figures.mjs nets-cmp.csv          # redraws every figure
python3 assets/paper/stockfish_compare.py nets-cmp.csv 3000   # Table 2, needs stockfish on PATH; analysis only
# Section 5: harvested labels, and a model's depth check
target/release/stardust gen-worth --out labels.bin --count 20000 --depth 16 --decide 2 --threads 1
target/release/stardust depth-check --worth model.worth --depth 13 --count 40
# Section 6.6: the small local gauge model (one core)
scripts/worth-small.sh data/worth-small/harvest-1.bin
# Section 6.1: learned search constants
target/release/stardust learn-pruning --out p.prune --games 30000 --nodes 6000 --threads 8
# Rounds on Kaggle
python3 kaggle/launch.py harvest 1 2 3 4
python3 kaggle/launch.py worth-round 1
```

## Appendix B. Data availability

[Match totals](assets/paper/matches.csv) support recalculating the point estimates in Tables 10 to 13. The [decision counts](assets/paper/reduction-trials.csv) and [analysis script](assets/paper/reduction_trials.py) reproduce Figure 7. Every figure is drawn by [figures.mjs](assets/paper/figures.mjs) from the CSV that `compare-nets` writes. Raw game records, training logs and model files for each round are kept in the Kaggle notebooks' outputs.

## Appendix C. Notes for the author

*Delete before submission.*

- **Facts to check in the handwritten draft.** Deep Blue beat Kasparov in May 1997 (it lost their 1996 match). Stockfish dates from 2008; NNUE arrived in Stockfish 12, in September 2020. "Stockfish 19" (or 17, 18) is a version number, not a search depth. 10¹²⁰ is Shannon's estimate of possible *games*; the number of legal *positions* is about 10⁴⁴. Chess is finite, so it is not NP-hard in the formal sense (generalised n × n chess is EXPTIME-complete); "far too large to search exhaustively" says what you mean.
- **"8,000 vs 500 neurons".** No 8,000-neuron evaluator exists for this engine. Section 2 compares 512 and 1,024 neurons (same data, same trainer) and, for scale, Stockfish's 109 MiB network. Training a wider network would be the clean test; it costs more GPU time than the project has spent on the evaluator so far.
- **Conclusion numbers.** Use measured results only: v1.0.0 against `UCI_Elo` 3190 (+134 ± 59) and the 10 games against full Stockfish. Rating claims about Stockfish itself ("3900") are not ours to make.
- **Before submission.** Split labels by game before training; fix the primary time control, the minimum effect worth detecting and the stopping rule in advance; repeat the round results across seeds; archive per-pair results, binaries, model hashes and seeds; add author details, contributions and funding.
