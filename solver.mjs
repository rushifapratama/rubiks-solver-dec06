// Rubik's Cube solver: Herbert Kociemba's two-phase algorithm, written from
// scratch for rubiks-cube-solver-01-run-20261206.
//
// A scrambled cube is a cubie state (corner permutation/orientation cp/co,
// edge permutation/orientation ep/eo). Phase 1 walks the 18 face turns until
// corners and edges are oriented and the four middle-layer edges sit in the
// middle layer (the G1 subgroup). Phase 2 then solves the cube with only the
// 10 moves that preserve those properties (U/D quarter turns, R/L/F/B half
// turns). Both phases are IDA* over pruning tables, and every search is
// budgeted by NODE COUNT, never by the wall clock, so two runs on the same
// set answer byte for byte the same.
//
// Coordinates:
//   tw   0..2186   corner twist  (3^7, base-3 of co[0..6])
//   fl   0..2047   edge flip     (2^11, bits of eo[0..10])
//   sl   0..494    slice: which 4 of the 12 edge slots hold the UD-slice
//                   edges (colex rank over reversed positions; solved = 0)
//   cp   0..40319  corner permutation (factoradic rank)
//   ep   0..40319  permutation of the 8 U/D edges (factoradic rank)
//   sp   0..23     permutation of the 4 slice edges (factoradic rank)
//
// The single-coordinate distances badly underestimate the true depth (a
// random cube reads 4-5 but needs ~11 moves to G1), so the search uses
// COMBINED pair tables: slice x twist, slice x flip and twist x flip for
// phase 1; corner x slice and edge x slice for phase 2. Each pair table is
// the exact BFS distance to solve both coordinates at once, and the
// heuristic is the max over the pairs. The tables are built once at startup
// (~0.8 s) and shared by every solve in the run.
//
// Only the kit's cube.mjs is reused (its BASIC face turns and its facelet
// parser); every coordinate, move table, pruning table and search line here
// is written for this entry.

import { BASIC, Cube } from './cube.mjs';

const FACTORIAL = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

// Phase-2 moves: U, U2, U', D, D2, D', R2, L2, F2, B2 (move numbers).
export const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const PHASE2_FACE = PHASE2_MOVES.map((m) => (m / 3) | 0);

const DEEPEST_P1 = 14; // deepest phase 1 searched
const LONGEST_KEPT = 22; // longest total solution kept
const P2_CALL_CAP = 20000; // nodes one phase-2 call may spend

function choose(n, k) {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}

// Factoradic rank of a permutation p of 0..n-1.
function rankPerm(p) {
  const n = p.length;
  let rank = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) smaller++;
    rank += smaller * FACTORIAL[n - 1 - i];
  }
  return rank;
}

// Inverse of rankPerm: writes the permutation of 0..n-1 with the given
// rank into out.
function unrankPerm(rank, n, out) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACTORIAL[n - 1 - i];
    const idx = (rank / f) | 0;
    rank -= idx * f;
    out[i] = avail.splice(idx, 1)[0];
  }
}

// Colexicographic rank of a sorted 4-subset of {0..11}; rank 0 is {0,1,2,3}.
function rankSubset4(sorted) {
  return choose(sorted[0], 1) + choose(sorted[1], 2) + choose(sorted[2], 3) + choose(sorted[3], 4);
}

// Inverse of rankSubset4: writes the sorted 4-subset of the given rank.
function unrankSubset4(rank, out) {
  let r = rank;
  let max = 12;
  for (let k = 4; k >= 1; k--) {
    let x = max - 1;
    while (choose(x, k) > r) x--;
    out[k - 1] = x;
    r -= choose(x, k);
    max = x;
  }
}

// Compose two cubie transforms, A then B: the piece now at slot `to` came
// from B's slot, then from A's slot.
function composeTransforms(a, b) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let to = 0; to < 8; to++) {
    cp[to] = a.cp[b.cp[to]];
    co[to] = (a.co[b.cp[to]] + b.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    ep[to] = a.ep[b.ep[to]];
    eo[to] = (a.eo[b.ep[to]] + b.eo[to]) % 2;
  }
  return { cp, co, ep, eo };
}

export class TwoPhaseSolver {
  constructor() {
    this.tablesReady = false;
    // Phase-1 path and phase-2 path on the current search stack.
    this.path1 = new Int8Array(16);
    this.path2 = new Int8Array(24);
    // Per-depth scratch for move ordering (one row per recursion depth).
    this.order1 = [];
    this.score1 = [];
    this.order2 = [];
    this.score2 = [];
    for (let d = 0; d < 16; d++) {
      this.order1.push(new Int8Array(18));
      this.score1.push(new Int8Array(18));
    }
    for (let d = 0; d < 24; d++) {
      this.order2.push(new Int8Array(10));
      this.score2.push(new Int8Array(10));
    }
    // Ping-pong buffers for replaying a phase-1 path into cp/ep at a
    // solved state (only cp/ep are needed there; the descent itself never
    // tracks them, which is far cheaper than updating them on every edge).
    this.replayCp = [new Int8Array(8), new Int8Array(8)];
    this.replayEp = [new Int8Array(12), new Int8Array(12)];
    this.replaySide = 0;
    this.startCp = new Int8Array(8);
    this.startEp = new Int8Array(12);
    this.resetSearchState();
  }

  resetSearchState() {
    this.nodes = 0;
    this.budget = 0;
    this.cutOff = false;
    this.best = null; // best solution found (array of move numbers)
    this.bestLen = Infinity;
    this.spentTotal = 0;
    this.shift1 = 0;
    this.shift2 = 0;
    this.len1 = 0; // depth of the phase-1 state phase 2 is solving from
    this.nodes2 = 0; // nodes spent in the current phase-2 call
  }

  // -- coordinate encode / decode -------------------------------------------

  twistOf(co) {
    let t = 0;
    for (let i = 0; i < 7; i++) t = t * 3 + co[i];
    return t;
  }

  untwist(t, co) {
    let sum = 0;
    for (let i = 6; i >= 0; i--) {
      co[i] = t % 3;
      sum += co[i];
      t = (t / 3) | 0;
    }
    co[7] = (3 - (sum % 3)) % 3;
  }

  flipOf(eo) {
    let f = 0;
    for (let i = 0; i < 11; i++) f = f * 2 + eo[i];
    return f;
  }

  unflip(f, eo) {
    let sum = 0;
    for (let i = 10; i >= 0; i--) {
      eo[i] = f & 1;
      sum += eo[i];
      f >>= 1;
    }
    eo[11] = sum % 2;
  }

  // Slice coordinate: WHICH four of the twelve edge slots hold the UD-slice
  // edges (FR, FL, BL, BR) — the set only, not their order. Ranked over the
  // reversed positions, so the solved slice {8,9,10,11} ranks 0.
  sliceOf(ep) {
    const pos = [];
    for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
    return rankSubset4([11 - pos[3], 11 - pos[2], 11 - pos[1], 11 - pos[0]]);
  }

  unslice(s, ep) {
    const rev = [0, 0, 0, 0];
    unrankSubset4(s, rev);
    const pos = [11 - rev[3], 11 - rev[2], 11 - rev[1], 11 - rev[0]];
    // Canonical representative: slice edges in home order at the positions,
    // non-slice edges elsewhere in increasing order. The slice coordinate
    // never depends on the representative's permutation.
    let next = 0;
    let k = 0;
    for (let i = 0; i < 12; i++) {
      if (k < 4 && i === pos[k]) {
        ep[i] = 8 + k;
        k++;
      } else {
        ep[i] = next++;
      }
    }
  }

  // -- table construction ----------------------------------------------------

  init() {
    if (this.tablesReady) return;
    // The effective transform of each of the 18 moves.
    const eff = [];
    for (let face = 0; face < 6; face++) {
      let cur = BASIC[face];
      for (let power = 0; power < 3; power++) {
        eff.push(cur);
        cur = composeTransforms(cur, BASIC[face]);
      }
    }
    this.eff = eff;

    const co = new Array(8);
    const nco = new Array(8);
    const eo = new Array(12);
    const neo = new Array(12);
    const ep = new Array(12);
    const nep = new Array(12);
    const cp = new Array(8);
    const ncp = new Array(8);
    const ep8 = new Array(8);
    const nep8 = new Array(8);
    const sp = new Array(4);
    const nsp = new Array(4);

    this.twistMove = new Uint16Array(2187 * 18);
    this.flipMove = new Uint16Array(2048 * 18);
    this.sliceMove = new Uint16Array(495 * 18);
    for (let t = 0; t < 2187; t++) {
      this.untwist(t, co);
      for (let m = 0; m < 18; m++) {
        const mv = eff[m];
        for (let to = 0; to < 8; to++) nco[to] = (co[mv.cp[to]] + mv.co[to]) % 3;
        this.twistMove[t * 18 + m] = this.twistOf(nco);
      }
    }
    for (let f = 0; f < 2048; f++) {
      this.unflip(f, eo);
      for (let m = 0; m < 18; m++) {
        const mv = eff[m];
        for (let to = 0; to < 12; to++) neo[to] = (eo[mv.ep[to]] + mv.eo[to]) % 2;
        this.flipMove[f * 18 + m] = this.flipOf(neo);
      }
    }
    for (let s = 0; s < 495; s++) {
      this.unslice(s, ep);
      for (let m = 0; m < 18; m++) {
        const mv = eff[m];
        for (let to = 0; to < 12; to++) nep[to] = ep[mv.ep[to]];
        this.sliceMove[s * 18 + m] = this.sliceOf(nep);
      }
    }
    this.cornerMove = new Uint16Array(40320 * 10);
    this.edgeMove = new Uint16Array(40320 * 10);
    this.sliceMove2 = new Uint8Array(24 * 10);
    for (let c = 0; c < 40320; c++) {
      unrankPerm(c, 8, cp);
      for (let j = 0; j < 10; j++) {
        const mv = eff[PHASE2_MOVES[j]];
        for (let to = 0; to < 8; to++) ncp[to] = cp[mv.cp[to]];
        this.cornerMove[c * 10 + j] = rankPerm(ncp);
      }
    }
    for (let e = 0; e < 40320; e++) {
      unrankPerm(e, 8, ep8);
      for (let j = 0; j < 10; j++) {
        const mv = eff[PHASE2_MOVES[j]];
        for (let to = 0; to < 8; to++) nep8[to] = ep8[mv.ep[to]];
        this.edgeMove[e * 10 + j] = rankPerm(nep8);
      }
    }
    for (let s = 0; s < 24; s++) {
      unrankPerm(s, 4, sp);
      for (let j = 0; j < 10; j++) {
        const mv = eff[PHASE2_MOVES[j]];
        for (let to = 0; to < 4; to++) nsp[to] = sp[mv.ep[8 + to] - 8];
        this.sliceMove2[s * 10 + j] = rankPerm(nsp);
      }
    }

    // Pair tables: exact BFS distance to solve two coordinates at once.
    this.sliceTwist = this.bfsPair(495, 2187, 18, this.sliceMove, this.twistMove);
    this.sliceFlip = this.bfsPair(495, 2048, 18, this.sliceMove, this.flipMove);
    this.twistFlip = this.bfsPair(2187, 2048, 18, this.twistMove, this.flipMove);
    this.cornerSlice = this.bfsPair(40320, 24, 10, this.cornerMove, this.sliceMove2);
    this.edgeSlice = this.bfsPair(40320, 24, 10, this.edgeMove, this.sliceMove2);
    this.tablesReady = true;
  }

  // Breadth-first distance table over a PAIR of coordinates (a, b), index
  // a * sizeB + b, using the two coordinates' move tables.
  bfsPair(sizeA, sizeB, moves, moveA, moveB) {
    const size = sizeA * sizeB;
    const dist = new Int8Array(size).fill(-1);
    dist[0] = 0;
    const queue = new Int32Array(size);
    let head = 0;
    let tail = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const a = (cur / sizeB) | 0;
      const b = cur % sizeB;
      const d = dist[cur];
      const baseA = a * moves;
      const baseB = b * moves;
      for (let m = 0; m < moves; m++) {
        const nxt = moveA[baseA + m] * sizeB + moveB[baseB + m];
        if (dist[nxt] === -1) {
          dist[nxt] = d + 1;
          queue[tail++] = nxt;
        }
      }
    }
    return dist;
  }

  // Phase-1 heuristic: distance to solve (slice, twist), (slice, flip) and
  // (twist, flip) at once. This dominates the single-coordinate distances.
  heuristic1(t, f, s) {
    const a = this.sliceTwist[s * 2187 + t];
    const b = this.sliceFlip[s * 2048 + f];
    const c = this.twistFlip[t * 2048 + f];
    let m = a > b ? a : b;
    return c > m ? c : m;
  }

  // Phase-2 heuristic: distance to solve (corner perm, slice perm) and
  // (edge perm, slice perm) at once.
  heuristic2(cp, ep, sp) {
    const a = this.cornerSlice[cp * 24 + sp];
    const b = this.edgeSlice[ep * 24 + sp];
    return a > b ? a : b;
  }

  // -- search ---------------------------------------------------------------

  applyToReplay(m) {
    const mv = this.eff[m];
    const srcCp = this.replayCp[this.replaySide];
    const srcEp = this.replayEp[this.replaySide];
    const dstCp = this.replayCp[1 - this.replaySide];
    const dstEp = this.replayEp[1 - this.replaySide];
    for (let to = 0; to < 8; to++) dstCp[to] = srcCp[mv.cp[to]];
    for (let to = 0; to < 12; to++) dstEp[to] = srcEp[mv.ep[to]];
    this.replaySide = 1 - this.replaySide;
  }

  // Replay the current phase-1 path from the original cube into the replay
  // buffers, so the solved state's permutations are available for phase 2.
  replayPath(depth) {
    this.replayCp[0].set(this.startCp);
    this.replayEp[0].set(this.startEp);
    this.replaySide = 0;
    for (let i = 0; i < depth; i++) this.applyToReplay(this.path1[i]);
  }

  static opposite(face) {
    return (face + 3) % 6;
  }

  // Order candidate moves by child heuristic with a stable insertion sort.
  // `order`/`score` are the caller's per-depth scratch rows; candidates are
  // the admissible moves already collected in them (count n).
  static sortByScore(order, score, n) {
    for (let i = 1; i < n; i++) {
      const key = order[i];
      const kh = score[i];
      let k = i - 1;
      while (k >= 0 && score[k] > kh) {
        order[k + 1] = order[k];
        score[k + 1] = score[k];
        k--;
      }
      order[k + 1] = key;
      score[k + 1] = kh;
    }
  }

  // Phase 2: one depth-limited DFS, returning true when it found (and
  // recorded) a solution. The caller only accepts totals shorter than the
  // best so far, so repeated calls with a tightening limit hunt shorter.
  searchP2(depth, cp, ep, sp, limit) {
    if (this.cutOff) return true;
    this.nodes++;
    this.nodes2++;
    if (this.nodes >= this.budget || this.nodes2 >= P2_CALL_CAP) {
      if (this.nodes >= this.budget) this.cutOff = true;
      return false;
    }
    const h = this.heuristic2(cp, ep, sp);
    if (h === 0) {
      const total = this.len1 + depth;
      if (total < this.bestLen) {
        this.bestLen = total;
        this.best = [];
        for (let i = 0; i < this.len1; i++) this.best.push(this.path1[i]);
        for (let i = 0; i < depth; i++) this.best.push(PHASE2_MOVES[this.path2[i]]);
      }
      return true;
    }
    if (depth + h > limit) return false;
    const prevFace = depth > 0 ? PHASE2_FACE[this.path2[depth - 1]] : -1;
    // Score only the moves the face rules actually allow.
    const order = this.order2[depth];
    const score = this.score2[depth];
    let n = 0;
    for (let ji = 0; ji < 10; ji++) {
      const j = (ji + this.shift2) % 10;
      const face = PHASE2_FACE[j];
      if (face === prevFace) continue;
      if (prevFace !== -1 && face === TwoPhaseSolver.opposite(prevFace) && prevFace < face) continue;
      score[n] = this.heuristic2(
        this.cornerMove[cp * 10 + j],
        this.edgeMove[ep * 10 + j],
        this.sliceMove2[sp * 10 + j],
      );
      order[n] = j;
      n++;
    }
    TwoPhaseSolver.sortByScore(order, score, n);
    for (let oi = 0; oi < n; oi++) {
      const j = order[oi];
      this.path2[depth] = j;
      if (
        this.searchP2(
          depth + 1,
          this.cornerMove[cp * 10 + j],
          this.edgeMove[ep * 10 + j],
          this.sliceMove2[sp * 10 + j],
          limit,
        )
      ) {
        return true;
      }
      if (this.cutOff) return true;
    }
    return false;
  }

  // Phase 2 driver: iterative deepening on the phase-2 length, from the
  // heuristic up to `limit`. The node cap bounds the whole call (all
  // limits together), so one bad state cannot eat the cube's budget.
  solveP2(cp, ep, sp, limit) {
    const h0 = this.heuristic2(cp, ep, sp);
    if (h0 > limit) return false;
    this.nodes2 = 0;
    for (let lim = h0; lim <= limit; lim++) {
      if (this.searchP2(0, cp, ep, sp, lim)) return true;
      if (this.cutOff || this.nodes2 >= P2_CALL_CAP) return false;
    }
    return false;
  }

  // Phase 1: DFS to depth d1lim. Whenever the state is phase-1 solved, try
  // phase 2 with the remaining length. A solved state needs no deeper
  // phase-1 walk: any continuation from it is a phase-2 move, which phase
  // 2 explores.
  searchP1(depth, t, f, s, d1lim) {
    if (this.cutOff) return;
    this.nodes++;
    if (this.nodes >= this.budget) {
      this.cutOff = true;
      return;
    }
    if (t === 0 && f === 0 && s === 0) {
      this.replayPath(depth);
      const cp = rankPerm(this.replayCp[this.replaySide]);
      const ep = rankPerm(Array.from(this.replayEp[this.replaySide].slice(0, 8)));
      const sp = rankPerm(Array.from(this.replayEp[this.replaySide].slice(8)).map((v) => v - 8));
      this.len1 = depth;
      const room = Math.min(this.bestLen - 1, LONGEST_KEPT) - depth;
      if (room >= 0) this.solveP2(cp, ep, sp, room);
      return;
    }
    if (depth >= d1lim) return;
    const h = this.heuristic1(t, f, s);
    if (depth + h > d1lim) return;
    const prevFace = depth > 0 ? (this.path1[depth - 1] / 3) | 0 : -1;
    // Score only the moves the face rules actually allow (same-face and
    // redundant opposite-face moves are never tried, so scoring them is
    // wasted work).
    const order = this.order1[depth];
    const score = this.score1[depth];
    let n = 0;
    for (let mi = 0; mi < 18; mi++) {
      const m = (mi + this.shift1) % 18;
      const face = (m / 3) | 0;
      if (face === prevFace) continue;
      if (prevFace !== -1 && face === TwoPhaseSolver.opposite(prevFace) && prevFace < face) continue;
      score[n] = this.heuristic1(
        this.twistMove[t * 18 + m],
        this.flipMove[f * 18 + m],
        this.sliceMove[s * 18 + m],
      );
      order[n] = m;
      n++;
    }
    // Stable insertion sort by score; the rotated candidate order breaks
    // ties, so different restarts explore different tree prefixes.
    TwoPhaseSolver.sortByScore(order, score, n);
    for (let oi = 0; oi < n; oi++) {
      const m = order[oi];
      this.path1[depth] = m;
      this.searchP1(
        depth + 1,
        this.twistMove[t * 18 + m],
        this.flipMove[f * 18 + m],
        this.sliceMove[s * 18 + m],
        d1lim,
      );
      if (this.cutOff) return;
    }
  }

  // Solve one cube. The budget is split evenly over `restarts` passes, each
  // with a different move-order rotation, and only the shortest solution
  // found is kept. All budgets are fixed node counts, never the clock, so
  // the result is deterministic. Returns { moves, nodes }.
  solveCube(cube, budget, restarts = 1) {
    this.init();
    this.best = null;
    this.bestLen = Infinity;
    this.spentTotal = 0;
    this.startCp.set(cube.cp);
    this.startEp.set(cube.ep);
    const t0 = this.twistOf(cube.co);
    const f0 = this.flipOf(cube.eo);
    const s0 = this.sliceOf(cube.ep);
    const h0 = this.heuristic1(t0, f0, s0);
    const perRestart = Math.floor(budget / restarts);
    for (let r = 0; r < restarts; r++) {
      this.shift1 = (r * 7) % 18;
      this.shift2 = (r * 3) % 10;
      this.nodes = 0;
      this.budget = perRestart;
      this.cutOff = false;
      for (let d1lim = h0; d1lim <= DEEPEST_P1; d1lim++) {
        if (this.cutOff) break;
        this.len1 = 0;
        this.searchP1(0, t0, f0, s0, d1lim);
        // A solution needs phase 1 strictly shorter than its total length.
        if (this.best !== null && d1lim + 1 >= this.bestLen) break;
      }
      this.spentTotal += this.nodes;
    }
    if (this.best === null) return { moves: [], nodes: this.spentTotal };
    return { moves: this.best, nodes: this.spentTotal };
  }
}

// Parse a facelet string into a Cube (null when invalid).
export function cubeFromFacelets(s) {
  return Cube.fromFacelets(s);
}
