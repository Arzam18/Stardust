Stardust VERSION
================

A UCI chess engine written from scratch in Rust, with a built-in NNUE
evaluator. Open source, MIT license (see LICENSE).

Homepage: https://github.com/farilyaz/Stardust
Play it online: https://stardustchess.online

Which file to use
-----------------
  stardust-VERSION-windows-x86-64-avx2.exe   any CPU with AVX2 (Intel Haswell / AMD Zen or newer): use this one
  stardust-VERSION-windows-x86-64.exe        older x86-64 CPUs (needs SSE4.2 and POPCNT)
  stardust-VERSION-linux-x86-64-avx2         Linux, AVX2
  stardust-VERSION-linux-x86-64              Linux, older CPUs

Each file is a single executable with the network built in: no other files
are needed. Load it in any UCI GUI (Arena, Cute Chess, Banksia, Fritz, ...).

UCI options
-----------
  Hash          transposition table in MB, default 256 (1 to 65536)
  Threads       search threads, default 1 (up to 256)
  Ponder        think on the opponent's time, default off
  SyzygyPath    folder(s) with Syzygy tablebases, off by default
  UCI_Chess960  Fischer random chess
  EvalFile      another network file (optional; the built-in one is the default)

No opening book is built in. All time controls are supported: sudden death,
increments and repeating controls (moves to go).

Training data
-------------
Every training position was scored by Stardust's own search, from self-play
and from Lichess human games. No other engine's evaluations were used.
