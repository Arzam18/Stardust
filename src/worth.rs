//! The search-worthiness model: does this position hide something (a
//! sacrifice, a defence, a deep resource) that only a deep search finds?
//!
//! It is a small head on the evaluation network's own accumulator, so it reads
//! the same position features the evaluator does and costs one tiny layer.
//! Labels come from `gen-worth`: positions are searched deliberately deep and
//! briefly from an empty table, and a position is *worthy* when the deep score
//! beats the brief one by a clear margin. Most positions (`--tree` percent) are
//! taken from inside a real search, at the nodes where the search asks the
//! model, so it learns on the positions it is actually asked about (lopsided
//! ones, after a poor move) rather than only on positions from games. The search then never
//! prunes moves (quiet or losing captures) in a position the model calls
//! worthy. At the other end, a position it is very sure is *dead* (nothing a
//! deep search would find) is searched shallower, which is where the saved
//! nodes and the extra depth come from. The dead threshold is set strictly, so
//! almost no position with a hidden resource falls under it.
//!
//! Two shapes. Version 3 (the default) is a network of its own, about half the
//! evaluator's size: its own input layer (768 inputs per king bucket → 512 per
//! side, updated incrementally like the evaluator's), then 1024 → 32 → 32 → 1.
//! Its input layer starts as a copy of the evaluator's most important neurons
//! and is fine-tuned, so it learns its own patterns without needing millions
//! of labels. Versions 1 and 2 are a tiny head on the evaluator's accumulator.
//!
//! File v3: magic, u32 n, n bytes of an `SDNNUE03` input layer (its output
//! layer is unused), u32 L1, u32 L2, f32 threshold, f32 dead threshold, then
//! f32 w1 [L1][2H], b1 [L1], w2 [L2][L1], b2 [L2], w3 [L2], b3.
//! File v1/v2: magic, u32 H (network width), u32 K (hidden), f32 threshold,
//! (v2) f32 dead threshold, then f32 w1 [K][2H], b1 [K], w2 [K], b2.
//! Inputs are squared clipped accumulator values, side to move first.
use crate::board::Board;
use crate::nnue::{Accumulator, Network, QA};
use crate::search::{Limits, Searcher};
use crate::selfplay::random_opening;
use crate::train::{record, RECORD};
use crate::types::*;
use std::io::Write;
use std::sync::{Arc, Mutex};

pub const MAGIC: &[u8; 8] = b"SDWORTH3";
/// Version 4: version 3 plus the search's context as inputs and two outputs,
/// trained on labels that test the search's own decisions (`gen-worth --decide`).
pub const MAGIC_V4: &[u8; 8] = b"SDWORTH4";
/// Context inputs of a version 4 model.
pub const CONTEXT: usize = 3;
/// The first layer's sums for one position, before any context.
pub type FirstLayer = [f32; MAX_LAYER];
const MAGIC_V2: &[u8; 8] = b"SDWORTH2";
const MAGIC_V1: &[u8; 8] = b"SDWORTH1";
pub const MAX_LAYER: usize = 64;

/// The search's context at a node, as a version 4 model reads it: depth left,
/// static score minus alpha, and the evaluator's uncertainty, scaled to about
/// one. `gen-worth --decide` stores the same three numbers with each label.
pub fn context(depth: i32, margin: i32, uncertainty: i32) -> [f32; CONTEXT] {
    [
        depth as f32 / 10.0,
        margin.clamp(-1000, 1000) as f32 / 400.0,
        uncertainty.clamp(0, 1000) as f32 / 200.0,
    ]
}

/// The version 3 network: its own input layer and two hidden layers.
#[derive(Clone, Debug)]
pub struct Own {
    pub ft: Network,
    l1: usize,
    l2: usize,
    /// In memory [2H][L1], so each active input adds one row.
    w1: Vec<f32>,
    b1: Vec<f32>,
    /// In memory [L1][L2].
    w2: Vec<f32>,
    b2: Vec<f32>,
    /// Context weights, in memory [CONTEXT][L1] (version 4; empty before).
    wc: Vec<f32>,
    /// One output (version 3: worthy) or two (version 4: worthy, safe to reduce),
    /// in memory [outputs][L2].
    w3: Vec<f32>,
    b3: Vec<f32>,
}

/// What the model says about a position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    /// A deep search may find much more here: prune nothing.
    Worthy,
    /// Very likely nothing hidden: search it shallower.
    Dead,
    Unsure,
}

#[derive(Clone, Debug)]
pub struct Worth {
    pub hidden: usize,
    pub k: usize,
    /// A position is worthy when its probability reaches this.
    pub threshold: f32,
    /// A position is dead below this (negative: never).
    pub dead: f32,
    /// Version 3 and 4: a network of its own. Versions 1 and 2 use the fields below.
    pub own: Option<Own>,
    /// Version 4: `dead` is the other way round, a lower bound on the probability
    /// that a shallower search reaches the same verdict.
    pub decides: bool,
    /// In memory [2H][K], so each active input adds one row.
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
}

impl Worth {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if let Some(body) = data.strip_prefix(MAGIC.as_slice()) {
            return Self::own_from_bytes(body, false);
        }
        if let Some(body) = data.strip_prefix(MAGIC_V4.as_slice()) {
            return Self::own_from_bytes(body, true);
        }
        let (body, v2) = match data.strip_prefix(MAGIC_V2.as_slice()) {
            Some(b) => (b, true),
            None => {
                (data.strip_prefix(MAGIC_V1.as_slice()).ok_or("not a Stardust worth model")?, false)
            }
        };
        let head = if v2 { 16 } else { 12 };
        if body.len() < head {
            return Err("worth model too short".into());
        }
        let u = |i: usize| u32::from_le_bytes(body[i..i + 4].try_into().unwrap()) as usize;
        let g = |i: usize| f32::from_le_bytes(body[i..i + 4].try_into().unwrap());
        let (hidden, k, threshold) = (u(0), u(4), g(8));
        let dead = if v2 { g(12) } else { -1.0 };
        let f: Vec<f32> = body[head..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes((&b[..]).try_into().unwrap()))
            .collect();
        let n = 2 * hidden;
        if hidden == 0 || k == 0 || k > 64 || f.len() != k * n + 2 * k + 1 {
            return Err("worth model has the wrong size".into());
        }
        let mut w1 = vec![0.0; k * n];
        for j in 0..k {
            for i in 0..n {
                w1[i * k + j] = f[j * n + i];
            }
        }
        let rest = &f[k * n..];
        Ok(Worth {
            hidden,
            k,
            threshold,
            dead,
            own: None,
            decides: false,
            w1,
            b1: rest[..k].to_vec(),
            w2: rest[k..2 * k].to_vec(),
            b2: rest[2 * k],
        })
    }

    fn own_from_bytes(body: &[u8], decides: bool) -> Result<Self, String> {
        let short = || "worth model too short".to_string();
        let u = |i: usize| -> Result<usize, String> {
            Ok(u32::from_le_bytes(body.get(i..i + 4).ok_or_else(short)?.try_into().unwrap())
                as usize)
        };
        let n = u(0)?;
        let ft = Network::from_bytes(body.get(4..4 + n).ok_or_else(short)?)?;
        let at = 4 + n;
        let (l1, l2) = (u(at)?, u(at + 4)?);
        let (ctx, at) = if decides { (u(at + 8)?, at + 4) } else { (0, at) };
        if decides && ctx != CONTEXT {
            return Err(format!(
                "worth model has {ctx} context inputs, the engine gives {CONTEXT}"
            ));
        }
        let outputs = if decides { 2 } else { 1 };
        let g = |i: usize| f32::from_le_bytes(body[i..i + 4].try_into().unwrap());
        let rest = body.get(at + 8..).ok_or_else(short)?;
        if rest.len() < 8 {
            return Err(short());
        }
        let (threshold, dead) = (g(at + 8), g(at + 12));
        let f: Vec<f32> = rest[8..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes((&b[..]).try_into().unwrap()))
            .collect();
        let inputs = 2 * ft.hidden + ctx;
        let size = l1 * inputs + l1 + l2 * l1 + l2 + outputs * l2 + outputs;
        if l1 == 0 || l2 == 0 || l1 > MAX_LAYER || l2 > MAX_LAYER || f.len() != size {
            return Err("worth model has the wrong size".into());
        }
        let board_inputs = 2 * ft.hidden;
        let mut w1 = vec![0.0; board_inputs * l1];
        let mut wc = vec![0.0; ctx * l1];
        for j in 0..l1 {
            for i in 0..board_inputs {
                w1[i * l1 + j] = f[j * inputs + i];
            }
            for c in 0..ctx {
                wc[c * l1 + j] = f[j * inputs + board_inputs + c];
            }
        }
        let mut at = l1 * inputs;
        let b1 = f[at..at + l1].to_vec();
        at += l1;
        let mut w2 = vec![0.0; l1 * l2];
        for j in 0..l2 {
            for i in 0..l1 {
                w2[i * l2 + j] = f[at + j * l1 + i];
            }
        }
        at += l2 * l1;
        let b2 = f[at..at + l2].to_vec();
        at += l2;
        let w3 = f[at..at + outputs * l2].to_vec();
        let b3 = f[at + outputs * l2..].to_vec();
        Ok(Worth {
            hidden: ft.hidden,
            k: 0,
            threshold,
            dead,
            own: Some(Own { ft, l1, l2, w1, b1, w2, b2, wc, w3, b3 }),
            decides,
            w1: Vec::new(),
            b1: Vec::new(),
            w2: Vec::new(),
            b2: 0.0,
        })
    }

    pub fn load(path: &str) -> Result<Self, String> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
    }

    /// Probability that a deep search finds much more here than the static
    /// score. `acc` is the model's own accumulator for version 3, the
    /// evaluator's for versions 1 and 2.
    pub fn probability(&self, acc: &Accumulator, board: &Board) -> f32 {
        if let Some(own) = &self.own {
            return own.finish(&own.first(acc, board), &[0.0; CONTEXT])[0];
        }
        let (h, k) = (self.hidden, self.k);
        let mut a = [0f32; 64];
        a[..k].copy_from_slice(&self.b1);
        for (side, view) in [board.stm, !board.stm].into_iter().enumerate() {
            for (i, &v) in acc.0[view.idx() * h..][..h].iter().enumerate() {
                if v > 0 {
                    let x = v.min(QA as i16) as f32 / QA as f32;
                    let row = &self.w1[(side * h + i) * k..][..k];
                    for (s, w) in a[..k].iter_mut().zip(row) {
                        *s += x * x * w;
                    }
                }
            }
        }
        let out = a[..k].iter().zip(&self.w2).map(|(x, w)| x.max(0.0) * w).sum::<f32>() + self.b2;
        1.0 / (1.0 + (-out).exp())
    }

    /// Whether the verdict depends on the position alone (version 3 models:
    /// one output, no search context), so the search can cache the probability.
    pub fn context_free(&self) -> bool {
        !self.decides && self.own.as_ref().is_some_and(|own| own.wc.is_empty())
    }

    /// The verdict from a probability.
    pub fn judge(&self, p: f32) -> Verdict {
        if p >= self.threshold {
            Verdict::Worthy
        } else if p < self.dead {
            Verdict::Dead
        } else {
            Verdict::Unsure
        }
    }

    pub fn verdict(&self, acc: &Accumulator, board: &Board) -> Verdict {
        self.judge(self.probability(acc, board))
    }

    /// Both probabilities of a version 3 or 4 model: worthy, and (version 4)
    /// safe to search shallower.
    pub fn probabilities(&self, first: &FirstLayer, context: &[f32; CONTEXT]) -> [f32; 2] {
        self.own.as_ref().map_or([0.0; 2], |own| own.finish(first, context))
    }

    /// The verdict of a version 3 or 4 model from its first layer's sums (which
    /// depend only on the position, so the search caches them) and the search's
    /// context (used by version 4 only).
    pub fn decide(&self, first: &FirstLayer, context: &[f32; CONTEXT]) -> Verdict {
        let Some(own) = &self.own else { return Verdict::Unsure };
        let [worthy, safe] = own.finish(first, context);
        if !self.decides {
            return self.judge(worthy);
        }
        if worthy >= self.threshold {
            Verdict::Worthy
        } else if safe >= self.dead {
            Verdict::Dead
        } else {
            Verdict::Unsure
        }
    }
}

impl Own {
    /// The first layer's sums from the position alone.
    pub fn first(&self, acc: &Accumulator, board: &Board) -> FirstLayer {
        let (h, l1) = (self.ft.hidden, self.l1);
        let mut a = [0f32; MAX_LAYER];
        a[..l1].copy_from_slice(&self.b1);
        for (side, view) in [board.stm, !board.stm].into_iter().enumerate() {
            for (i, &v) in acc.0[view.idx() * h..][..h].iter().enumerate() {
                if v > 0 {
                    let x = v.min(QA as i16) as f32 / QA as f32;
                    let x = x * x;
                    let row = &self.w1[(side * h + i) * l1..][..l1];
                    for (s, w) in a[..l1].iter_mut().zip(row) {
                        *s += x * w;
                    }
                }
            }
        }
        a
    }

    /// The probabilities, from the first layer's sums and the context: worthy,
    /// and (version 4) safe to search shallower.
    fn finish(&self, first: &FirstLayer, context: &[f32; CONTEXT]) -> [f32; 2] {
        let (l1, l2) = (self.l1, self.l2);
        let mut a = *first;
        if !self.wc.is_empty() {
            for (c, &x) in context.iter().enumerate() {
                for (s, w) in a[..l1].iter_mut().zip(&self.wc[c * l1..][..l1]) {
                    *s += x * w;
                }
            }
        }
        let mut b = [0f32; MAX_LAYER];
        b[..l2].copy_from_slice(&self.b2);
        for (i, &x) in a[..l1].iter().enumerate() {
            let x = x.max(0.0);
            if x > 0.0 {
                for (s, w) in b[..l2].iter_mut().zip(&self.w2[i * l2..][..l2]) {
                    *s += x * w;
                }
            }
        }
        let mut out = [0f32; 2];
        for (o, (bias, row)) in out.iter_mut().zip(self.b3.iter().zip(self.w3.chunks_exact(l2))) {
            let z = b[..l2].iter().zip(row).map(|(x, w)| x.max(0.0) * w).sum::<f32>() + bias;
            *o = 1.0 / (1.0 + (-z).exp());
        }
        out
    }
}

/// Labelled positions for the model, in the network's binary format: the deep
/// score goes in the score field, and the score of a short search of `shallow`
/// plies in bytes 29 and 30 (both for the side to move, centipawns), with
/// `shallow` in byte 31, so the trainer reads them with the same decoder. A
/// position is worth searching when the deep search finds what the short one
/// cannot: ordinary tactics the short search already sees do not count. (Byte
/// 31 is 0 in older files, which held the static score instead.) Positions come from fast self-play games; each is searched to
/// `depth` from an empty table, one position per thread at a time.
#[allow(clippy::too_many_arguments)]
pub fn generate(
    out: &str,
    positions: usize,
    depth: i32,
    shallow: i32,
    seed: u64,
    threads: usize,
    tree: usize,
    decide: usize,
    evaluator: crate::eval::Evaluator,
    champion: Option<Arc<Worth>>,
) -> std::io::Result<()> {
    let file = Arc::new(Mutex::new(std::io::BufWriter::new(std::fs::File::create(out)?)));
    let done = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    std::thread::scope(|scope| {
        for t in 0..threads.max(1) {
            let (file, done, evaluator) = (file.clone(), done.clone(), evaluator.clone());
            let champion = champion.clone();
            scope.spawn(move || {
                let mut rng = Rng(seed.wrapping_mul(1_000_003) ^ ((t as u64 + 1) * 0x9E37_79B9));
                let mut player = Searcher::new(16, evaluator.clone());
                let mut probe = Searcher::new(64, evaluator.clone());
                // Co-evolution (move labels): the last champion pruner plays the
                // games and picks positions from inside its own searches; the
                // labels still come from the plain deep search in `probe`.
                let mut scout = Searcher::new(16, evaluator.clone());
                if let Some(w) = &champion {
                    for s in [&mut player, &mut scout] {
                        s.worth = Some(w.clone());
                        s.worth_mode = 5;
                    }
                }
                let net = evaluator.network().cloned();
                use std::sync::atomic::Ordering::Relaxed;
                while done.load(Relaxed) < positions {
                    let mut board = random_opening(&mut rng, &mut player, 300);
                    for ply in 0..160 {
                        if done.load(Relaxed) >= positions
                            || board.legal_moves().is_empty()
                            || board.halfmove >= 100
                            || board.insufficient_material()
                        {
                            break;
                        }
                        if ply % 4 == 0 && !board.in_check() && decide == 4 {
                            // `tree` percent of positions come from inside a short search.
                            let mut target = board;
                            if rng.below(100) < tree {
                                scout.clear();
                                scout.sampling = true;
                                let limits = Limits { nodes: Some(20_000), ..Default::default() };
                                scout.search(&board, &[], limits, |_| {});
                                scout.sampling = false;
                                scout.results.clear();
                                let samples = std::mem::take(&mut scout.samples);
                                if !samples.is_empty() {
                                    target = samples[rng.below(samples.len())].board;
                                }
                            }
                            let recs = move_labels(&mut probe, &target, depth);
                            let mut f = file.lock().unwrap();
                            for rec in &recs {
                                f.write_all(rec).ok();
                            }
                            f.flush().ok();
                            drop(f);
                            let n = done.fetch_add(recs.len(), Relaxed) + recs.len();
                            eprintln!("{n} positions");
                        } else if decide == 4 {
                        } else if ply % 8 == 0 && !board.in_check() && decide >= 2 {
                            let recs = if decide >= 3 {
                                probed(&mut probe, &board, depth)
                            } else {
                                harvest(&mut probe, &board, depth, &mut rng)
                            };
                            let mut f = file.lock().unwrap();
                            for rec in &recs {
                                f.write_all(rec).ok();
                            }
                            f.flush().ok();
                            drop(f);
                            let n = done.fetch_add(recs.len(), Relaxed) + recs.len();
                            eprintln!("{n} positions");
                        } else if decide >= 2 {
                        } else if ply % 4 == 0 && !board.in_check() && decide == 1 {
                            if let Some(rec) = decision_label(&mut probe, &board, &mut rng) {
                                file.lock().unwrap().write_all(&rec).ok();
                                let n = done.fetch_add(1, Relaxed) + 1;
                                if n % 1000 == 0 {
                                    file.lock().unwrap().flush().ok();
                                    eprintln!("{n} positions");
                                }
                            }
                        } else if ply % 4 == 0 && !board.in_check() {
                            // A position the search itself asks about: from a short
                            // search of this one, one of the nodes it would ask at.
                            let mut target = board;
                            if rng.below(100) < tree {
                                probe.clear();
                                probe.sampling = true;
                                let limits = Limits { nodes: Some(20_000), ..Default::default() };
                                probe.search(&board, &[], limits, |_| {});
                                probe.sampling = false;
                                let samples = std::mem::take(&mut probe.samples);
                                if !samples.is_empty() {
                                    target = samples[rng.below(samples.len())].board;
                                }
                            }
                            let stat = net
                                .as_ref()
                                .map_or(0, |n| n.evaluate(&n.refresh(&target), &target).score);
                            // Long decided positions teach little and cost a deep search.
                            if target.legal_moves().is_empty()
                                || (stat.abs() > 2000 && rng.below(8) != 0)
                            {
                                let fast = Limits { nodes: Some(3000), ..Default::default() };
                                board.make_move(player.search(&board, &[], fast, |_| {}).best);
                                continue;
                            }
                            let board = target;
                            probe.clear();
                            let limits = Limits { depth: Some(shallow), ..Default::default() };
                            let short = probe.search(&board, &[], limits, |_| {}).score;
                            probe.clear();
                            let limits = Limits { depth: Some(depth), ..Default::default() };
                            let deep = probe.search(&board, &[], limits, |_| {}).score;
                            let white = |s: i32| if board.stm == Color::White { s } else { -s };
                            if let Some(mut rec) =
                                record(&board, white(deep.clamp(-3000, 3000)), 0.5)
                            {
                                let s = (short.clamp(-3000, 3000) as i16).to_le_bytes();
                                rec[29..31].copy_from_slice(&s);
                                rec[31] = shallow as u8;
                                debug_assert_eq!(rec.len(), RECORD);
                                file.lock().unwrap().write_all(&rec).ok();
                                let n = done.fetch_add(1, Relaxed) + 1;
                                if n % 1000 == 0 {
                                    file.lock().unwrap().flush().ok();
                                    eprintln!("{n} positions");
                                }
                            }
                        }
                        let fast = Limits { nodes: Some(3000), ..Default::default() };
                        let best = player.search(&board, &[], fast, |_| {}).best;
                        board.make_move(best);
                    }
                }
            });
        }
    });
    let mut f = file.lock().unwrap();
    f.flush()
}

/// A label that tests the search's own decisions at one of its nodes. A short
/// search of `board` collects the nodes where the model would be asked; one is
/// picked (each depth left equally likely, since deep nodes are rare but weigh
/// the most) and searched from an empty table at its depth d, at the shallower
/// depth a dead verdict would use, and 3 plies deeper. Relative to the node's
/// alpha: *safe* when the shallower search lands on the same side as the deeper
/// one (searching it less would not have changed the outcome), *worthy* when
/// the deeper search rises above alpha and the normal one does not (something
/// is hidden that pruning would lose).
///
/// Record: the position as usual; bytes 26-27 static score minus alpha (i16),
/// byte 28 bits (1 safe, 2 worthy, 4 deeper search above alpha), bytes 29-30
/// the evaluator's uncertainty (i16), byte 31 0x80 | depth.
fn decision_label(probe: &mut Searcher, board: &Board, rng: &mut Rng) -> Option<[u8; RECORD]> {
    probe.clear();
    probe.sampling = true;
    probe.search(board, &[], Limits { nodes: Some(20_000), ..Default::default() }, |_| {});
    probe.sampling = false;
    let samples = std::mem::take(&mut probe.samples);
    let mut depths: Vec<i32> = samples.iter().map(|s| s.depth).collect();
    depths.sort_unstable();
    depths.dedup();
    let depth = *depths.get(rng.below(depths.len().max(1)))?;
    let at: Vec<_> = samples.iter().filter(|s| s.depth == depth).collect();
    let s = *at[rng.below(at.len())];
    // Long decided positions teach little.
    if s.board.legal_moves().is_empty() || (s.margin.abs() > 2000 && rng.below(8) != 0) {
        return None;
    }
    let mut search = |d: i32| {
        probe.clear();
        probe
            .search(&s.board, &[], Limits { depth: Some(d.max(1)), ..Default::default() }, |_| {})
            .score
    };
    let reduced = search(s.depth - 1 - (s.depth >= 6) as i32);
    let normal = search(s.depth);
    let deeper = search(s.depth + 3);
    let above = |v: i32| v > s.alpha;
    let safe = above(reduced) == above(deeper);
    let worthy = above(deeper) && !above(normal);
    let mut rec = record(&s.board, 0, 0.5)?;
    rec[26..28].copy_from_slice(&(s.margin.clamp(-3000, 3000) as i16).to_le_bytes());
    rec[28] = safe as u8 | (worthy as u8) << 1 | (above(deeper) as u8) << 2;
    rec[29..31].copy_from_slice(&(s.uncertainty.clamp(0, 3000) as i16).to_le_bytes());
    rec[31] = 0x80 | s.depth as u8;
    Some(rec)
}

/// Decision labels for every node one deep search asks about. The root is
/// searched to `depth`, never less than 16: iterative deepening visits the same nodes
/// again and again, each time searching them deeper, so for a node asked at
/// remaining depth d the search itself has found what d-1 (or d-2), d and d+3
/// or deeper make of it. A node's result is exact or a bound; a label is kept
/// only where every result decides whether the node ends above the alpha it
/// was asked with, and where the results at one depth agree.
/// Labels kept per remaining depth from one search.
const PER_DEPTH: usize = 150;

/// How far below the best move a move may score and still be worth exploring.
pub const MOVE_MARGIN: i32 = 50;
/// The most nodes one move's search may use when labelling moves.
const MOVE_NODES: u64 = 4_000_000;

/// Move labels (`--decide 4`), one per legal move of `board`: the position after
/// the move, *worth exploring* when a deep search (the root to `depth`, at least
/// 16; each move to one less) scores the move within MOVE_MARGIN of the best,
/// so it could be the move played, and *prune* otherwise. Byte 28: bit 1 worth,
/// bit 2 a capture, bit 4 gives check; bytes 26-27 the deep score of `board`.
fn move_labels(probe: &mut Searcher, board: &Board, depth: i32) -> Vec<[u8; RECORD]> {
    let depth = depth.max(16);
    probe.clear();
    let limits = Limits { depth: Some(depth), nodes: Some(20_000_000), ..Default::default() };
    let report = probe.search(board, &[], limits, |_| {});
    // Decided positions teach little about which moves deserve a look.
    if report.depth < depth || report.score.abs() > 1500 {
        return Vec::new();
    }
    let bar = report.score - MOVE_MARGIN;
    let mut out = Vec::new();
    for &m in board.legal_moves().iter() {
        let mut next = *board;
        next.make_move(m);
        let worth = if next.legal_moves().is_empty() {
            next.in_check() || 0 >= bar
        } else {
            // The move scores at least `bar` when the reply side stays at or below
            // -bar. A move whose search needs too long is left unlabelled.
            match probe.window(&next, &[board.hash], -bar, depth - 1, MOVE_NODES) {
                Some(s) => s <= -bar,
                None => continue,
            }
        };
        let Some(mut rec) = record(&next, 0, 0.5) else { continue };
        rec[26..28].copy_from_slice(&(report.score.clamp(-3000, 3000) as i16).to_le_bytes());
        rec[28] = worth as u8 | (m.is_capture() as u8) << 1 | (next.in_check() as u8) << 2;
        rec[29] = 0;
        rec[30] = 0;
        rec[31] = 0xE0 | (depth - 1).clamp(0, 31) as u8;
        out.push(rec);
    }
    out
}

/// Labels from nodes probed inside one search (`--decide 3`): each was met by
/// the search and searched there shallower, at its depth and 3 deeper, with the
/// same window and table, so the labels describe the nodes the model will see.
fn probed(probe: &mut Searcher, board: &Board, depth: i32) -> Vec<[u8; RECORD]> {
    probe.clear();
    probe.probing = 64;
    probe.probe_cap = 40;
    let limits =
        Limits { depth: Some(depth.max(16)), nodes: Some(40_000_000), ..Default::default() };
    let report = probe.search(board, &[], limits, |_| {});
    probe.probing = 0;
    let mut out = Vec::new();
    for p in std::mem::take(&mut probe.probes) {
        let s = p.sample;
        let safe = p.reduced == p.deeper;
        let worthy = p.deeper && !p.normal;
        let Some(mut rec) = record(&s.board, 0, 0.5) else { continue };
        rec[26..28].copy_from_slice(&(s.margin.clamp(-3000, 3000) as i16).to_le_bytes());
        rec[28] = safe as u8 | (worthy as u8) << 1 | (p.deeper as u8) << 2;
        rec[29..31].copy_from_slice(&(s.uncertainty.clamp(0, 3000) as i16).to_le_bytes());
        rec[31] = 0xC0 | s.depth as u8;
        if std::env::var_os("STARDUST_PROBE_FENS").is_some() {
            println!("{}\t{}\t{}\t{}", s.board.fen(), s.depth, s.margin, s.uncertainty);
        }
        out.push(rec);
    }
    if std::env::var_os("STARDUST_HARVEST_STATS").is_some() {
        let n = out.len().max(1) as f64;
        let risky = out.iter().filter(|r| r[28] & 1 == 0).count() as f64;
        let worthy = out.iter().filter(|r| r[28] & 2 != 0).count() as f64;
        eprintln!(
            "probed: depth {} in {} nodes, {} labels, {:.1}% risky, {:.1}% worthy",
            report.depth,
            report.nodes,
            out.len(),
            100.0 * risky / n,
            100.0 * worthy / n
        );
    }
    out
}

fn harvest(probe: &mut Searcher, board: &Board, depth: i32, rng: &mut Rng) -> Vec<[u8; RECORD]> {
    use crate::tt::Bound;
    use std::collections::HashMap;
    probe.clear();
    probe.sampling = true;
    let limits =
        Limits { depth: Some(depth.max(16)), nodes: Some(80_000_000), ..Default::default() };
    probe.search(board, &[], limits, |_| {});
    probe.sampling = false;
    let mut samples = std::mem::take(&mut probe.samples);
    let results = std::mem::take(&mut probe.results);
    // In random order, so the cap per depth below takes an even spread.
    for i in (1..samples.len()).rev() {
        samples.swap(i, rng.below(i + 1));
    }
    let mut by_hash: HashMap<u64, Vec<crate::search::NodeResult>> = HashMap::new();
    for s in &samples {
        by_hash.entry(s.board.hash).or_default();
    }
    for r in results {
        if let Some(v) = by_hash.get_mut(&r.hash) {
            v.push(r);
        }
    }
    // Does a result say whether the node ends above alpha? (None: it cannot tell.)
    let above = |r: &crate::search::NodeResult, alpha: i32| match r.bound {
        Bound::Exact => Some(r.score > alpha),
        Bound::Lower if r.score > alpha => Some(true),
        Bound::Upper if r.score <= alpha => Some(false),
        _ => None,
    };
    // The one answer the results at depth `d` give, if they give one.
    let at = |v: &[crate::search::NodeResult], d: i32, alpha: i32| {
        let mut answer = None;
        for r in v.iter().filter(|r| r.depth as i32 == d) {
            match (answer, above(r, alpha)) {
                (_, None) => {}
                (None, a) => answer = a,
                (Some(x), Some(y)) if x != y => return Err(()),
                _ => {}
            }
        }
        Ok(answer)
    };
    let mut seen = std::collections::HashSet::new();
    let mut per_depth = [0usize; 64];
    let mut out = Vec::new();
    // Why samples are left out (STARDUST_HARVEST_STATS=1 prints it): capped or
    // repeated, decided, normal unknown, reduced unknown, deeper unknown, kept.
    let mut why = [0usize; 6];
    for s in &samples {
        // Shallow nodes far outnumber deep ones: at most this many of each depth.
        if per_depth[s.depth as usize] >= PER_DEPTH || !seen.insert((s.board.hash, s.depth)) {
            why[0] += 1;
            continue;
        }
        // Long decided positions teach little.
        if s.margin.abs() > 2000 && rng.below(8) != 0 {
            why[1] += 1;
            continue;
        }
        let v = &by_hash[&s.board.hash];
        let d = s.depth;
        let Ok(Some(normal)) = at(v, d, s.alpha) else {
            why[2] += 1;
            continue;
        };
        let reduced_depth = d - 1 - (d >= 6) as i32;
        let Ok(Some(reduced)) = at(v, reduced_depth, s.alpha) else {
            why[3] += 1;
            continue;
        };
        // The deepest depth at least 3 beyond that settles it.
        let mut deeper = None;
        for e in (d + 3..=crate::search::RESULT_MAX_DEPTH).rev() {
            match at(v, e, s.alpha) {
                Ok(Some(x)) => {
                    deeper = Some(x);
                    break;
                }
                Ok(None) => {}
                Err(()) => break,
            }
        }
        let Some(deeper) = deeper else {
            why[4] += 1;
            continue;
        };
        why[5] += 1;
        let safe = reduced == deeper;
        let worthy = deeper && !normal;
        let Some(mut rec) = record(&s.board, 0, 0.5) else { continue };
        rec[26..28].copy_from_slice(&(s.margin.clamp(-3000, 3000) as i16).to_le_bytes());
        rec[28] = safe as u8 | (worthy as u8) << 1 | (deeper as u8) << 2;
        rec[29..31].copy_from_slice(&(s.uncertainty.clamp(0, 3000) as i16).to_le_bytes());
        // 0xC0: a decision label harvested from a search tree.
        rec[31] = 0xC0 | d as u8;
        per_depth[d as usize] += 1;
        out.push(rec);
    }
    if std::env::var_os("STARDUST_HARVEST_STATS").is_some() {
        eprintln!(
            "harvest: {} asked; capped or repeated {}, decided {}, unknown at depth {}, \
             unknown shallower {}, unknown deeper {}, kept {}",
            samples.len(),
            why[0],
            why[1],
            why[2],
            why[3],
            why[4],
            why[5]
        );
    }
    out
}
