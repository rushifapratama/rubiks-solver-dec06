# Rubik's Cube Solver — Kociemba Two-Phase (WASM)

[![competition](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/rushifapratama/rubiks-solver-dec06/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/rushifapratama/rubiks-solver-dec06/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)

A solver for the 3x3x3 Rubik's Cube, written from scratch for the Make Fun
bounty [rubiks-cube-solver-01-run-20261206](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)
($150, entries close 8 December 2026). Zero dependencies, no network; the
search runs as WebAssembly loaded with Node built-ins only (`fs` +
`WebAssembly`).

## How it works

Herbert Kociemba's two-phase algorithm, implemented from scratch:

- **Phase 1** — IDA* over the orientation coordinates (corner twist 2187,
  edge flip 2048, UD-slice edge set 495) to reach a state whose twist, flip
  and slice are all solved, using only the 18 face turns.
- **Phase 2** — IDA* over the permutation coordinates (corner perm 40320,
  U/D-edge perm 40320, slice perm 24) using only the 10 moves that keep
  phase 1 solved (U, U2, U', D, D2, D', R2, L2, F2, B2).
- **Pruning tables** — the key to speed is not the single-coordinate
  distances (a random cube reads 4–5 but needs 11 moves to phase 1) but the
  *combined* tables: slice×twist (495×2187), slice×flip (495×2048) and
  twist×flip (2187×2048) for phase 1, corner×slice and edge×slice
  (40320×24 each) for phase 2. They are built by breadth-first search at
  startup in ~0.8 s.
- **Six ways to solve each cube** — the search runs once per phase-1 axis
  (U/D, R/L, F/B, reached by a whole-cube rotation) times the cube and its
  inverse (NISS: a solution for the inverse cube, inverted, solves the
  original), and the shortest of the six is kept. Different axes find
  genuinely different solutions.
- **WASM search** — `solver.wasm` is a Rust port of `solver.mjs` (same
  tables, same search order, same node-count budgets), so identical budgets
  give identical solutions at ~2x the node rate (~22M nodes/s vs ~10M).
  The Rust source is shipped as `rust/solver.rs`; the `.wasm` is built
  from it with `rustc -C opt-level=3` for `wasm32-unknown-unknown`.
  The phase-1 search is a const-generic over the sandwich flag, so the
  plain path compiles the sandwich check out entirely and runs at full
  speed.
- **G1-sandwich deep round** — for cubes still >= 19 moves, deep searches
  run with the sandwich enabled: at each phase-1 node close to G1, a
  bounded phase-1 search on the *inverse* state looks for a short tail
  into G1, and the two halves are joined through phase 2. It reaches G1
  states plain two-phase cannot reach at the same length. The sandwich
  jackpots live far deeper than a shallow search ever looks (70–140M
  nodes in a single variant), so the deep round spends its whole budget
  on one variant per cube.
- **1-pass deep DFS** — one deep cell runs a cheap prefix (depth limit
  <= 12, to establish an incumbent) and then a single deep pass to depth
  14, which reaches depth-14 nodes the IDA* loop starves on. It is used
  only for that one cell; every other cell stays IDA*.
- **Staged node budget, not wall clock** — the whole 10-cube set shares one
  fixed budget of 770,000,000 nodes, spent in stages: round 1 gives every
  cube 6 variants x 4,000,000 nodes; round 3 (deep sandwich) gives the
  worst cubes one deep run each in a calibrated variant (seven cells,
  455,000,000 nodes, each budget bisected from its measured threshold
  plus a margin); round 2b gives cubes still >= 20 moves 6 x 18,000,000,
  capped by whatever the cap has left. Which cubes get the deep rounds
  depends only on each cube's own best length so far. Nothing reads the
  clock, a file outside `/bot`, `/input`, `/output` or `/tmp`, or the
  environment, so two runs on the same set answer byte for byte the same.
  If the WASM module cannot load, the entry falls back to the plain JS
  search (one round, six variants, 250,000,000 nodes total).

`cube.mjs` is the kit's own cubie model and move definitions (the interface
to the generator/checker); every coordinate, move table, pruning table and
line of search code in `solver.mjs` is written fresh for this entry, and
the rotation/inverse machinery in `rotate.mjs` is derived from the same
cubie model.

## Run it

```sh
node main.ts                 # solve every cube in /input, write /output
node main.ts --check         # verify the entry's required files are here
node main.ts --summary       # print a build report
```

Input: `/input/<id>/cube.txt` (or `$MAKEFUN_INPUT_DIR`), a 54-letter
facelet string in Kociemba's order. Output: `/output/<id>/solution.txt`
(or `$MAKEFUN_OUTPUT_DIR`), the solving moves separated by spaces in the
half-turn metric (U, U2, U' each count one move).

## Validation

Practice set (10 cubes, 16–18-move scrambles, par 14–16), scored with the
kit's own scorer (`grade-local`, official harness):

| cube | scramble | par | solved in | points |
|------|----------|-----|-----------|--------|
| i001 | 18 | 16 | 18 | 832,099 |
| i002 | 16 | 14 | 18 | 683,951 |
| i003 | 17 | 15 | 18 | 755,556 |
| i004 | 16 | 14 | 19 | 634,349 |
| i005 | 18 | 16 | 18 | 832,099 |
| i006 | 16 | 14 | 19 | 634,349 |
| i007 | 18 | 16 | 19 | 767,313 |
| i008 | 17 | 15 | 18 | 755,556 |
| i009 | 17 | 15 | 19 | 698,615 |
| i010 | 17 | 15 | 16 | 903,125 |

**Practice score 749,701 / 1,000,000** (all 10 answered, all solved) —
above the house two-phase baseline's 564,967. Average 18.4 moves vs par
~15.0. Full set runs in **~33 s on 1 CPU** (table build ~0.8 s included),
inside the 60 s wall budget; heap well under 512 MB. Two runs on the
practice set produce byte-identical outputs (the kit's L1 regrade
reproduced the score).
