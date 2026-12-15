//! Reads Stockfish-format `.binpack` files and prints one `fen|score|result|move`
//! line per kept position, for `stardust convert -`:
//!
//!     binpack-text --keep 4 --scale 304 a.binpack b.binpack | stardust convert - out.bin
//!
//! Score and result are written from White's point of view, the score in
//! centipawns (`raw * 100 / scale`). `stardust convert` then drops positions in
//! check and those whose move is a capture or promotion.
//!
//! Dropped here: search-tree samples (ply 9999, no real game result), positions
//! without a score (32002), early plies (`--min-ply`), scores beyond
//! `--max-score` raw units, and all but one in `--keep` of the rest, at random.

use sfbinpack::CompressedTrainingDataEntryReader;
use std::io::{BufWriter, Write};

const NO_SCORE: i16 = 32002;
const TREE_SAMPLE_PLY: u16 = 9999;

fn main() {
    let mut files = Vec::new();
    let (mut keep, mut scale, mut min_ply, mut max_score, mut seed) = (1u64, 304.0f64, 16u16, 10000i32, 1u64);
    let mut limit = u64::MAX;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage(&format!("{a} needs a value")));
        match a.as_str() {
            "--keep" => keep = value().parse().unwrap_or_else(|_| usage("--keep")),
            "--scale" => scale = value().parse().unwrap_or_else(|_| usage("--scale")),
            "--min-ply" => min_ply = value().parse().unwrap_or_else(|_| usage("--min-ply")),
            "--max-score" => max_score = value().parse().unwrap_or_else(|_| usage("--max-score")),
            "--seed" => seed = value().parse().unwrap_or_else(|_| usage("--seed")),
            "--limit" => limit = value().parse().unwrap_or_else(|_| usage("--limit")),
            "-h" | "--help" => usage(""),
            _ => files.push(a),
        }
    }
    if files.is_empty() || keep == 0 || scale <= 0.0 {
        usage("give at least one .binpack file");
    }
    let mut rng = seed.max(1);
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let out = std::io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, out.lock());
    let (mut read, mut written) = (0u64, 0u64);
    'files: for path in &files {
        let file = std::fs::File::open(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
        let mut reader = CompressedTrainingDataEntryReader::new(file)
            .unwrap_or_else(|e| fail(&format!("{path}: {e:?}")));
        while reader.has_next() {
            let e = reader.next();
            read += 1;
            if e.ply == TREE_SAMPLE_PLY
                || e.score == NO_SCORE
                || e.ply < min_ply
                || (e.score as i32).abs() > max_score
                || (keep > 1 && next() % keep != 0)
            {
                continue;
            }
            let Ok(fen) = e.pos.fen() else { continue };
            let white = fen.split(' ').nth(1) != Some("b");
            let cp = (e.score as f64 * 100.0 / scale).round() as i32;
            let result = (e.result as f32 + 1.0) / 2.0; // side to move: -1, 0, 1
            let (cp, result) = if white { (cp, result) } else { (-cp, 1.0 - result) };
            if writeln!(out, "{fen}|{cp}|{result}|{}", e.mv.as_uci()).is_err() {
                break 'files; // reader closed the pipe
            }
            written += 1;
            if written >= limit {
                break 'files;
            }
        }
    }
    let _ = out.flush();
    eprintln!("{read} positions read, {written} written");
}

fn usage(problem: &str) -> ! {
    eprintln!("{problem}\nusage: binpack-text [--keep N] [--scale UNITS_PER_PAWN] [--min-ply P] [--max-score RAW] [--seed S] [--limit N] FILE.binpack...");
    std::process::exit(2)
}

fn fail(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1)
}
