// Rubik's Cube solver — Kociemba two-phase search, Rust port to WebAssembly.
//
// Written fresh in December 2026 for the rubiks-cube-solver-01 run-20261206
// bounty. No dependencies, no heap churn in the hot loop, deterministic:
// every budget is a fixed node count, never the wall clock, so the same
// call always returns the same moves.
//
// The search in one paragraph: a cube is tracked in cubie form. Phase 1
// drives the three orientation/slice coordinates (twist, flip, slice) to
// zero with an IDA* search over all 18 moves, guided by the max of three
// pairwise pruning tables. At a phase-1-solved state the path is replayed
// to recover the corner/edge permutations, and phase 2 (an IDA* over the
// 10 moves that preserve the G1 subgroup) finishes the cube. Two extras
// ride on top: the G1-sandwich, which also searches a short tail from the
// inverse cube at promising phase-1 nodes, and a 1-pass mode that skips
// the shallow IDA* levels and goes straight to a deep pass.
//
// The C ABI at the bottom is the whole public surface: Node loads the
// module with fs + WebAssembly only.

#![allow(dead_code)]

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Tunables (measured on the earlier runs of this bounty series; the search
// saturates logarithmically, so these are the values that buy the most
// score per node).
// ---------------------------------------------------------------------------

/// Deepest phase-1 depth the IDA* loop ever tries.
const MAX_P1_DEPTH: i32 = 14;
/// Longest total solution we will ever record.
const MAX_TOTAL_LEN: i32 = 22;
/// Node cap on any single phase-2 call. This is load-bearing as budget
/// protection: phase 2 is already optimal per G1 state, so a bigger cap
/// only lets phase-2 calls starve phase 1 of nodes.
const P2_NODE_CAP: u64 = 20_000;
/// Sandwich tail length (how far the inverse-side search may walk).
const SANDWICH_TAIL: i32 = 4;
/// Node cap on one sandwich inner search.
const SANDWICH_INNER_CAP: u64 = 5_000;
/// Phase-1 heuristic at or below which the sandwich probe is attempted.
const SANDWICH_TRIGGER_H: i32 = 4;

// ---------------------------------------------------------------------------
// Small combinatorics
// ---------------------------------------------------------------------------

const FACTORIAL: [u32; 9] = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

/// Binomial coefficient, small arguments only.
fn choose(n: i32, k: i32) -> i32 {
    if k < 0 || k > n {
        return 0;
    }
    if k == 0 || k == n {
        return 1;
    }
    let mut acc = 1i32;
    for i in 0..k {
        acc = (acc * (n - i)) / (i + 1);
    }
    acc
}

/// Lehmer-code rank of a permutation of 0..n-1.
fn perm_index(p: &[u8]) -> u32 {
    let n = p.len();
    let mut rank = 0u32;
    for i in 0..n {
        let mut smaller = 0u32;
        for j in (i + 1)..n {
            if p[j] < p[i] {
                smaller += 1;
            }
        }
        rank += smaller * FACTORIAL[n - 1 - i];
    }
    rank
}

/// Inverse of `perm_index`: rebuild the permutation of 0..n-1 with rank `r`.
fn perm_from_index(mut r: u32, n: usize, out: &mut [u8]) {
    let mut free: Vec<u8> = (0..n as u8).collect();
    for i in 0..n {
        let f = FACTORIAL[n - 1 - i];
        let idx = (r / f) as usize;
        r -= idx as u32 * f;
        out[i] = free.remove(idx);
    }
}

/// Rank of a sorted 4-subset of {0..12} in colex order:
/// C(a0,1) + C(a1,2) + C(a2,3) + C(a3,4).
fn combo4_index(sorted: &[i32; 4]) -> i32 {
    choose(sorted[0], 1) + choose(sorted[1], 2) + choose(sorted[2], 3) + choose(sorted[3], 4)
}

/// Inverse of `combo4_index`.
fn combo4_from_index(mut r: i32, out: &mut [i32; 4]) {
    let mut ceiling = 12i32;
    for k in (1..=4).rev() {
        let mut x = ceiling - 1;
        while choose(x, k) > r {
            x -= 1;
        }
        out[(k - 1) as usize] = x;
        r -= choose(x, k);
        ceiling = x;
    }
}

// ---------------------------------------------------------------------------
// Cubie model
// ---------------------------------------------------------------------------

/// One face turn (or a composite of several): where each cubie goes, and
/// how its orientation changes. `cp[to]` is the corner that ends up in
/// position `to`; `co[to]` is the twist added there (and likewise edges).
#[derive(Clone, Copy)]
struct Turn {
    cp: [u8; 8],
    co: [u8; 8],
    ep: [u8; 12],
    eo: [u8; 12],
}

/// A full cube state in cubie form.
#[derive(Clone, Copy, Default)]
struct Cubie {
    cp: [u8; 8],
    co: [u8; 8],
    ep: [u8; 12],
    eo: [u8; 12],
}

impl Cubie {
    fn solved() -> Cubie {
        Cubie {
            cp: [0, 1, 2, 3, 4, 5, 6, 7],
            co: [0; 8],
            ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            eo: [0; 12],
        }
    }

    fn is_solved(&self) -> bool {
        self.cp == [0, 1, 2, 3, 4, 5, 6, 7]
            && self.co == [0; 8]
            && self.ep == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            && self.eo == [0; 12]
    }

    /// Apply `mv` in place (this cube, then the move).
    fn apply(&mut self, mv: &Turn) {
        let old_cp = self.cp;
        let old_co = self.co;
        let old_ep = self.ep;
        let old_eo = self.eo;
        for to in 0..8 {
            self.cp[to] = old_cp[mv.cp[to] as usize];
            self.co[to] = (old_co[mv.cp[to] as usize] + mv.co[to]) % 3;
        }
        for to in 0..12 {
            self.ep[to] = old_ep[mv.ep[to] as usize];
            self.eo[to] = (old_eo[mv.ep[to] as usize] + mv.eo[to]) % 2;
        }
    }

    /// The inverse cube: undoing this state. Corner orientation flips
    /// sign; edge orientation is its own inverse.
    fn inverted(&self) -> Cubie {
        let mut inv = Cubie::default();
        for i in 0..8 {
            inv.cp[self.cp[i] as usize] = i as u8;
            inv.co[self.cp[i] as usize] = ((3 - self.co[i]) % 3) as u8;
        }
        for i in 0..12 {
            inv.ep[self.ep[i] as usize] = i as u8;
            inv.eo[self.ep[i] as usize] = self.eo[i];
        }
        inv
    }
}

/// The six quarter turns, in U R F D L B order, transcribed from the
/// kit's cube model (baselines/two-phase/cube.mjs). Corner order is
/// URF UFL ULB UBR DFR DLF DBL DRB; edge order is UR UF UL UB DR DF DL
/// DB FR FL BL BR.
const QUARTER_TURNS: [Turn; 6] = [
    Turn { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
    Turn { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
    Turn { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
    Turn { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
    Turn { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
    Turn { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

/// Compose two turns: first `a`, then `b` (same convention as
/// Cubie::apply, so `compose(a, b)` is the turn that does a then b).
fn compose_turns(a: &Turn, b: &Turn) -> Turn {
    let mut cp = [0u8; 8];
    let mut co = [0u8; 8];
    let mut ep = [0u8; 12];
    let mut eo = [0u8; 12];
    for to in 0..8 {
        cp[to] = a.cp[b.cp[to] as usize];
        co[to] = (a.co[b.cp[to] as usize] + b.co[to]) % 3;
    }
    for to in 0..12 {
        ep[to] = a.ep[b.ep[to] as usize];
        eo[to] = (a.eo[b.ep[to] as usize] + b.eo[to]) % 2;
    }
    Turn { cp, co, ep, eo }
}

/// All 18 moves. Move number = face * 3 + power, where power 0 is a
/// quarter turn, 1 a half turn, 2 a counter-quarter turn.
fn all_moves() -> [Turn; 18] {
    let mut out = [QUARTER_TURNS[0]; 18];
    for face in 0..6 {
        let mut cur = QUARTER_TURNS[face];
        for power in 0..3 {
            out[face * 3 + power] = cur;
            cur = compose_turns(&cur, &QUARTER_TURNS[face]);
        }
    }
    out
}

/// The inverse of a move number: quarter <-> counter-quarter, half stays.
fn invert_move(m: usize) -> usize {
    let p = m % 3;
    (m / 3) * 3 + if p == 1 { 1 } else { 2 - p }
}

/// Face opposite `face` (U<->D, R<->L, F<->B).
fn opposite_face(face: i32) -> i32 {
    (face + 3) % 6
}

// ---------------------------------------------------------------------------
// Phase-1 coordinates: twist, flip, slice
// ---------------------------------------------------------------------------

/// Corner orientation as a base-3 number over the first 7 corners
/// (the 8th is forced by the orientation sum). Range 0..2186.
fn twist_index(co: &[u8; 8]) -> u32 {
    let mut t = 0u32;
    for i in 0..7 {
        t = t * 3 + co[i] as u32;
    }
    t
}

fn co_from_twist(mut t: u32, co: &mut [u8; 8]) {
    let mut sum = 0u32;
    for i in (0..7).rev() {
        co[i] = (t % 3) as u8;
        sum += co[i] as u32;
        t /= 3;
    }
    co[7] = ((3 - (sum % 3)) % 3) as u8;
}

/// Edge orientation as a base-2 number over the first 11 edges.
/// Range 0..2047.
fn flip_index(eo: &[u8; 12]) -> u32 {
    let mut f = 0u32;
    for i in 0..11 {
        f = f * 2 + eo[i] as u32;
    }
    f
}

fn eo_from_flip(mut f: u32, eo: &mut [u8; 12]) {
    let mut sum = 0u32;
    for i in (0..11).rev() {
        eo[i] = (f & 1) as u8;
        sum += eo[i] as u32;
        f >>= 1;
    }
    eo[11] = (sum % 2) as u8;
}

/// Which 4 of the 12 edge slots hold the UD-slice edges (edge cubies
/// 8..11), ranked in colex order over the reversed positions so the
/// solved cube reads 0. Range 0..494.
fn slice_index(ep: &[u8; 12]) -> u32 {
    let mut pos = [0i32; 4];
    let mut k = 0;
    for i in 0..12 {
        if ep[i] >= 8 {
            pos[k] = i as i32;
            k += 1;
        }
    }
    let rev = [11 - pos[3], 11 - pos[2], 11 - pos[1], 11 - pos[0]];
    combo4_index(&rev) as u32
}

fn ep_from_slice(s: u32, ep: &mut [u8; 12]) {
    let mut rev = [0i32; 4];
    combo4_from_index(s as i32, &mut rev);
    let pos = [11 - rev[3], 11 - rev[2], 11 - rev[1], 11 - rev[0]];
    let mut next = 0u8;
    let mut k = 0usize;
    for i in 0..12 {
        if k < 4 && i as i32 == pos[k] {
            ep[i] = 8 + k as u8;
            k += 1;
        } else {
            ep[i] = next;
            next += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Tables: move tables + BFS pruning tables
// ---------------------------------------------------------------------------

/// Unchecked reads. Every index below is in-bounds by construction:
/// coordinates always stay inside their ranges and move numbers are
/// < 18 (phase 1) or < 10 (phase 2). The bounds checks on the ~80
/// lookups per search node cost roughly a third of the node rate, so
/// they are skipped deliberately and documented here.
#[inline(always)]
unsafe fn rd16(v: &[u16], i: usize) -> u16 {
    *v.get_unchecked(i)
}
#[inline(always)]
unsafe fn rd8(v: &[u8], i: usize) -> u8 {
    *v.get_unchecked(i)
}
#[inline(always)]
unsafe fn rd_prune(v: &[i8], i: usize) -> i8 {
    *v.get_unchecked(i)
}

/// BFS over one coordinate's move table. Returns the exact distance to
/// the solved coordinate for every value.
fn bfs_single(size: usize, n_moves: usize, next: &[u16]) -> Vec<i8> {
    let mut dist = vec![-1i8; size];
    dist[0] = 0;
    let mut queue = vec![0u32; size];
    let mut head = 0usize;
    let mut tail = 0usize;
    queue[tail] = 0;
    tail += 1;
    while head < tail {
        let cur = queue[head] as usize;
        head += 1;
        let d = dist[cur];
        let base = cur * n_moves;
        for m in 0..n_moves {
            let nxt = next[base + m] as usize;
            if dist[nxt] == -1 {
                dist[nxt] = d + 1;
                queue[tail] = nxt as u32;
                tail += 1;
            }
        }
    }
    dist
}

/// BFS over a pair of coordinates (joint table, size_a * size_b).
/// Both move tables are u16 here.
fn bfs_pair(size_a: usize, size_b: usize, n_moves: usize, next_a: &[u16], next_b: &[u16]) -> Vec<i8> {
    let size = size_a * size_b;
    let mut dist = vec![-1i8; size];
    dist[0] = 0;
    let mut queue = vec![0u32; size];
    let mut head = 0usize;
    let mut tail = 0usize;
    queue[tail] = 0;
    tail += 1;
    while head < tail {
        let cur = queue[head] as usize;
        head += 1;
        let a = cur / size_b;
        let b = cur % size_b;
        let d = dist[cur];
        let base_a = a * n_moves;
        let base_b = b * n_moves;
        for m in 0..n_moves {
            let nxt = next_a[base_a + m] as usize * size_b + next_b[base_b + m] as usize;
            if dist[nxt] == -1 {
                dist[nxt] = d + 1;
                queue[tail] = nxt as u32;
                tail += 1;
            }
        }
    }
    dist
}

/// Same as `bfs_pair`, but the second coordinate's move table is u8
/// (the phase-2 slice permutation, 0..23).
fn bfs_pair_mixed(size_a: usize, size_b: usize, n_moves: usize, next_a: &[u16], next_b: &[u8]) -> Vec<i8> {
    let size = size_a * size_b;
    let mut dist = vec![-1i8; size];
    dist[0] = 0;
    let mut queue = vec![0u32; size];
    let mut head = 0usize;
    let mut tail = 0usize;
    queue[tail] = 0;
    tail += 1;
    while head < tail {
        let cur = queue[head] as usize;
        head += 1;
        let a = cur / size_b;
        let b = cur % size_b;
        let d = dist[cur];
        let base_a = a * n_moves;
        let base_b = b * n_moves;
        for m in 0..n_moves {
            let nxt = next_a[base_a + m] as usize * size_b + next_b[base_b + m] as usize;
            if dist[nxt] == -1 {
                dist[nxt] = d + 1;
                queue[tail] = nxt as u32;
                tail += 1;
            }
        }
    }
    dist
}

/// The phase-2 move set (moves that keep a G1 cube inside G1) and the
/// face each one turns. Move numbers are the same 0..17 numbering.
const P2_MOVES: [usize; 10] = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const P2_FACES: [usize; 10] = [0, 0, 0, 3, 3, 3, 1, 4, 2, 5];

pub struct Engine {
    twist_next: Vec<u16>, // [2187][18]
    flip_next: Vec<u16>,  // [2048][18]
    slice_next: Vec<u16>, // [495][18]
    corner_next: Vec<u16>, // [40320][10] (phase-2 moves)
    edge_next: Vec<u16>,  // [40320][10]
    slice2_next: Vec<u8>, // [24][10]
    // Pair pruning tables (exact joint distances, phase 1).
    slice_twist: Vec<i8>, // [495][2187]
    slice_flip: Vec<i8>,  // [495][2048]
    twist_flip: Vec<i8>,  // [2187][2048]
    // Pair pruning tables (phase 2).
    corner_slice: Vec<i8>, // [40320][24]
    edge_slice: Vec<i8>,   // [40320][24]
}

impl Engine {
    fn build() -> Engine {
        let moves = all_moves();

        // --- Twist move table: apply each move to every twist value. ---
        let mut twist_next = vec![0u16; 2187 * 18];
        let mut co = [0u8; 8];
        let mut nco = [0u8; 8];
        for t in 0..2187u32 {
            co_from_twist(t, &mut co);
            for m in 0..18 {
                let mv = &moves[m];
                for to in 0..8 {
                    nco[to] = (co[mv.cp[to] as usize] + mv.co[to]) % 3;
                }
                twist_next[t as usize * 18 + m] = twist_index(&nco) as u16;
            }
        }

        // --- Flip move table. ---
        let mut flip_next = vec![0u16; 2048 * 18];
        let mut eo = [0u8; 12];
        let mut neo = [0u8; 12];
        for f in 0..2048u32 {
            eo_from_flip(f, &mut eo);
            for m in 0..18 {
                let mv = &moves[m];
                for to in 0..12 {
                    neo[to] = (eo[mv.ep[to] as usize] + mv.eo[to]) % 2;
                }
                flip_next[f as usize * 18 + m] = flip_index(&neo) as u16;
            }
        }

        // --- Slice move table. ---
        let mut slice_next = vec![0u16; 495 * 18];
        let mut ep = [0u8; 12];
        let mut nep = [0u8; 12];
        for s in 0..495u32 {
            ep_from_slice(s, &mut ep);
            for m in 0..18 {
                let mv = &moves[m];
                for to in 0..12 {
                    nep[to] = ep[mv.ep[to] as usize];
                }
                slice_next[s as usize * 18 + m] = slice_index(&nep) as u16;
            }
        }

        // --- Phase-2 corner / edge permutation tables (U/D edges only). ---
        let mut corner_next = vec![0u16; 40320 * 10];
        let mut edge_next = vec![0u16; 40320 * 10];
        let mut cp = [0u8; 8];
        let mut ncp = [0u8; 8];
        let mut ep8 = [0u8; 8];
        let mut nep8 = [0u8; 8];
        for c in 0..40320u32 {
            perm_from_index(c, 8, &mut cp);
            for j in 0..10 {
                let mv = &moves[P2_MOVES[j]];
                for to in 0..8 {
                    ncp[to] = cp[mv.cp[to] as usize];
                }
                corner_next[c as usize * 10 + j] = perm_index(&ncp) as u16;
            }
        }
        for e in 0..40320u32 {
            perm_from_index(e, 8, &mut ep8);
            for j in 0..10 {
                let mv = &moves[P2_MOVES[j]];
                for to in 0..8 {
                    nep8[to] = ep8[mv.ep[to] as usize];
                }
                edge_next[e as usize * 10 + j] = perm_index(&nep8) as u16;
            }
        }

        // --- Phase-2 slice permutation table (the 4 slice edges). ---
        let mut slice2_next = vec![0u8; 24 * 10];
        let mut sp = [0u8; 4];
        let mut nsp = [0u8; 4];
        for s in 0..24u32 {
            perm_from_index(s, 4, &mut sp);
            for j in 0..10 {
                let mv = &moves[P2_MOVES[j]];
                for to in 0..4 {
                    // Slice edge in slot 8+to moves to the slot the move
                    // sends it to; subtract 8 to stay in 0..3.
                    nsp[to] = sp[mv.ep[8 + to] as usize - 8];
                }
                slice2_next[s as usize * 10 + j] = perm_index(&nsp) as u8;
            }
        }

        // --- Pruning tables: exact joint distances, built by BFS. ---
        let slice_twist = bfs_pair(495, 2187, 18, &slice_next, &twist_next);
        let slice_flip = bfs_pair(495, 2048, 18, &slice_next, &flip_next);
        let twist_flip = bfs_pair(2187, 2048, 18, &twist_next, &flip_next);
        let corner_slice = bfs_pair_mixed(40320, 24, 10, &corner_next, &slice2_next);
        let edge_slice = bfs_pair_mixed(40320, 24, 10, &edge_next, &slice2_next);

        Engine {
            twist_next,
            flip_next,
            slice_next,
            corner_next,
            edge_next,
            slice2_next,
            slice_twist,
            slice_flip,
            twist_flip,
            corner_slice,
            edge_slice,
        }
    }

    /// Phase-1 lower bound: the max of the three pair tables. Each pair
    /// table is an exact distance in its two coordinates, so the max is
    /// admissible (never overestimates the true phase-1 distance).
    #[inline]
    fn h1(&self, t: u32, f: u32, s: u32) -> i32 {
        let a = unsafe { rd_prune(&self.slice_twist, s as usize * 2187 + t as usize) } as i32;
        let b = unsafe { rd_prune(&self.slice_flip, s as usize * 2048 + f as usize) } as i32;
        let c = unsafe { rd_prune(&self.twist_flip, t as usize * 2048 + f as usize) } as i32;
        let m = if a > b { a } else { b };
        if c > m { c } else { m }
    }

    /// Phase-2 lower bound: max of the corner/slice and edge/slice pair
    /// tables. Admissible for the same reason as h1.
    #[inline]
    fn h2(&self, cp: u32, ep: u32, sp: u32) -> i32 {
        let a = unsafe { rd_prune(&self.corner_slice, cp as usize * 24 + sp as usize) } as i32;
        let b = unsafe { rd_prune(&self.edge_slice, ep as usize * 24 + sp as usize) } as i32;
        if a > b { a } else { b }
    }
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

/// Working state of one sandwich probe (reused across triggers so the
/// inner search never allocates).
#[derive(Default)]
struct SandwichState {
    cube: Cubie,        // the inverse cube at the trigger node
    path: [u8; 8],      // inverse-side path A (<= TAIL moves)
    p2_path: [u8; 24],  // phase-2 path R for the current G1 state
    p2_spent: u64,      // nodes spent by the current phase-2 call
    inner_spent: u64,   // nodes spent by the current inner search
    inner_cap: u64,     // node cap for the current inner search
}

pub struct Probe<'e> {
    eng: &'e Engine,
    moves: [Turn; 18],
    spent: u64,       // nodes spent in this restart
    cap: u64,         // node budget for this restart
    aborted: bool,    // node budget exhausted
    best: Vec<u8>,    // best full solution so far (move numbers)
    best_len: i32,    // best.len() as i32 (i32::MAX/2 while empty)
    total_spent: u64, // nodes spent across all restarts
    shift1: usize,    // phase-1 move-order rotation for this restart
    shift2: usize,    // phase-2 move-order rotation for this restart
    ordering: u32,    // 0 = full-h1 child ordering, 1 = slice-twist only
    path1: [u8; 16],  // current phase-1 path
    path2: [u8; 24],  // current phase-2 path (indices into P2_MOVES)
    len1: i32,        // length of the phase-1 prefix of `best`
    p2_spent: u64,    // nodes spent by the current phase-2 call
    start_cp: [u8; 8],
    start_ep: [u8; 12],
    start_co: [u8; 8],
    start_eo: [u8; 12],
    use_sandwich: bool,
    sw: SandwichState,
}

impl<'e> Probe<'e> {
    fn new(eng: &'e Engine) -> Probe<'e> {
        Probe {
            eng,
            moves: all_moves(),
            spent: 0,
            cap: 0,
            aborted: false,
            best: Vec::new(),
            best_len: i32::MAX / 2,
            total_spent: 0,
            shift1: 0,
            shift2: 0,
            ordering: 0,
            path1: [0; 16],
            path2: [0; 24],
            len1: 0,
            p2_spent: 0,
            start_cp: [0; 8],
            start_ep: [0; 12],
            start_co: [0; 8],
            start_eo: [0; 12],
            use_sandwich: false,
            sw: SandwichState::default(),
        }
    }

    // --- helpers -----------------------------------------------------------

    /// Replay the phase-1 path so far from the original cube and read off
    /// the phase-2 coordinates (corner perm, U/D-edge perm, slice perm).
    fn replay_phase2_coords(&self, depth: usize) -> (u32, u32, u32) {
        let mut cp = self.start_cp;
        let mut ep = self.start_ep;
        for i in 0..depth {
            let mv = self.moves[self.path1[i] as usize];
            let old_cp = cp;
            let old_ep = ep;
            for to in 0..8 {
                cp[to] = old_cp[mv.cp[to] as usize];
            }
            for to in 0..12 {
                ep[to] = old_ep[mv.ep[to] as usize];
            }
        }
        let cp_rank = perm_index(&cp);
        let mut ep8 = [0u8; 8];
        ep8.copy_from_slice(&ep[0..8]);
        let ep_rank = perm_index(&ep8);
        let mut sp4 = [0u8; 4];
        for i in 0..4 {
            sp4[i] = ep[8 + i] - 8;
        }
        (cp_rank, ep_rank, perm_index(&sp4))
    }

    /// Record a phase-2 completion: the full solution is path1 ++ the
    /// phase-2 moves just walked. Only kept when strictly shorter.
    fn record_p2_finish(&mut self, depth: i32) {
        let total = self.len1 + depth;
        if total < self.best_len {
            self.best_len = total;
            self.best.clear();
            for i in 0..self.len1 as usize {
                self.best.push(self.path1[i]);
            }
            for i in 0..depth as usize {
                self.best.push(P2_MOVES[self.path2[i] as usize] as u8);
            }
        }
    }

    // --- phase 2 (recording) ----------------------------------------------

    /// One depth-limited phase-2 DFS. Returns true when a solution was
    /// recorded (or the search aborted) so the caller can unwind.
    fn phase2_dfs(&mut self, depth: i32, cp: u32, ep: u32, sp: u32, limit: i32) -> bool {
        if self.aborted {
            return true;
        }
        self.spent += 1;
        self.p2_spent += 1;
        if self.spent >= self.cap || self.p2_spent >= P2_NODE_CAP {
            if self.spent >= self.cap {
                self.aborted = true;
            }
            return false;
        }
        let h = self.eng.h2(cp, ep, sp);
        if h == 0 {
            self.record_p2_finish(depth);
            return true;
        }
        if depth + h > limit {
            return false;
        }
        let prev_face: i32 = if depth > 0 {
            P2_FACES[self.path2[(depth - 1) as usize] as usize] as i32
        } else {
            -1
        };
        // Admissible moves only, cheapest child heuristic first.
        let mut order = [0u8; 10];
        let mut child_h = [0i8; 10];
        let mut n_cand = 0usize;
        for ji in 0..10 {
            let j = (ji + self.shift2) % 10;
            let face = P2_FACES[j] as i32;
            if face == prev_face {
                continue;
            }
            if prev_face != -1 && face == opposite_face(prev_face) && prev_face < face {
                continue;
            }
            child_h[n_cand] = unsafe {
                self.eng.h2(
                    rd16(&self.eng.corner_next, cp as usize * 10 + j) as u32,
                    rd16(&self.eng.edge_next, ep as usize * 10 + j) as u32,
                    rd8(&self.eng.slice2_next, sp as usize * 10 + j) as u32,
                )
            } as i8;
            order[n_cand] = j as u8;
            n_cand += 1;
        }
        // Stable insertion sort by child heuristic.
        for i in 1..n_cand {
            let key = order[i];
            let kh = child_h[i];
            let mut k = i as i32 - 1;
            while k >= 0 && child_h[k as usize] > kh {
                order[(k + 1) as usize] = order[k as usize];
                child_h[(k + 1) as usize] = child_h[k as usize];
                k -= 1;
            }
            order[(k + 1) as usize] = key;
            child_h[(k + 1) as usize] = kh;
        }
        for oi in 0..n_cand {
            let j = order[oi] as usize;
            self.path2[depth as usize] = j as u8;
            if self.phase2_dfs(
                depth + 1,
                unsafe { rd16(&self.eng.corner_next, cp as usize * 10 + j) } as u32,
                unsafe { rd16(&self.eng.edge_next, ep as usize * 10 + j) } as u32,
                unsafe { rd8(&self.eng.slice2_next, sp as usize * 10 + j) } as u32,
                limit,
            ) {
                return true;
            }
            if self.aborted {
                return true;
            }
        }
        false
    }

    /// Phase-2 IDA*: deepen from h2 up to `limit`. Returns true when a
    /// solution was recorded.
    fn phase2(&mut self, cp: u32, ep: u32, sp: u32, limit: i32) -> bool {
        let h0 = self.eng.h2(cp, ep, sp);
        if h0 > limit {
            return false;
        }
        self.p2_spent = 0;
        let mut lim = h0;
        while lim <= limit {
            if self.phase2_dfs(0, cp, ep, sp, lim) {
                return true;
            }
            if self.aborted || self.p2_spent >= P2_NODE_CAP {
                return false;
            }
            lim += 1;
        }
        false
    }

    // --- phase 2 (move-list version, for the sandwich) ---------------------

    /// Same search as `phase2_dfs`, but it writes the path into the
    /// sandwich state's buffer instead of recording a best solution.
    fn phase2_list_dfs(&mut self, depth: i32, cp: u32, ep: u32, sp: u32, limit: i32) -> bool {
        if self.aborted {
            return true;
        }
        self.spent += 1;
        self.sw.p2_spent += 1;
        if self.spent >= self.cap || self.sw.p2_spent >= P2_NODE_CAP {
            if self.spent >= self.cap {
                self.aborted = true;
            }
            return false;
        }
        let h = self.eng.h2(cp, ep, sp);
        if h == 0 {
            return true;
        }
        if depth + h > limit {
            return false;
        }
        let prev_face: i32 = if depth > 0 {
            P2_FACES[self.sw.p2_path[(depth - 1) as usize] as usize] as i32
        } else {
            -1
        };
        let mut order = [0u8; 10];
        let mut child_h = [0i8; 10];
        let mut n_cand = 0usize;
        for j in 0..10 {
            let face = P2_FACES[j] as i32;
            if face == prev_face {
                continue;
            }
            if prev_face != -1 && face == opposite_face(prev_face) && prev_face < face {
                continue;
            }
            child_h[n_cand] = unsafe {
                self.eng.h2(
                    rd16(&self.eng.corner_next, cp as usize * 10 + j) as u32,
                    rd16(&self.eng.edge_next, ep as usize * 10 + j) as u32,
                    rd8(&self.eng.slice2_next, sp as usize * 10 + j) as u32,
                )
            } as i8;
            order[n_cand] = j as u8;
            n_cand += 1;
        }
        for i in 1..n_cand {
            let key = order[i];
            let kh = child_h[i];
            let mut k = i as i32 - 1;
            while k >= 0 && child_h[k as usize] > kh {
                order[(k + 1) as usize] = order[k as usize];
                child_h[(k + 1) as usize] = child_h[k as usize];
                k -= 1;
            }
            order[(k + 1) as usize] = key;
            child_h[(k + 1) as usize] = kh;
        }
        for oi in 0..n_cand {
            let j = order[oi] as usize;
            self.sw.p2_path[depth as usize] = j as u8;
            if self.phase2_list_dfs(
                depth + 1,
                unsafe { rd16(&self.eng.corner_next, cp as usize * 10 + j) } as u32,
                unsafe { rd16(&self.eng.edge_next, ep as usize * 10 + j) } as u32,
                unsafe { rd8(&self.eng.slice2_next, sp as usize * 10 + j) } as u32,
                limit,
            ) {
                return true;
            }
            if self.aborted {
                return true;
            }
        }
        false
    }

    /// Phase-2 IDA* returning the move list (move numbers), or None.
    /// The found path is exactly `lim` long: any shorter solution would
    /// have been found at an earlier (exhaustive) limit, and a node-cap
    /// hit aborts the whole call instead of deepening.
    fn phase2_list(&mut self, cp: u32, ep: u32, sp: u32, limit: i32) -> Option<Vec<u8>> {
        let h0 = self.eng.h2(cp, ep, sp);
        if h0 > limit {
            return None;
        }
        self.sw.p2_spent = 0;
        let mut lim = h0;
        while lim <= limit {
            if self.phase2_list_dfs(0, cp, ep, sp, lim) {
                if self.aborted {
                    return None;
                }
                let mut out = Vec::new();
                for i in 0..lim as usize {
                    out.push(P2_MOVES[self.sw.p2_path[i] as usize] as u8);
                }
                return Some(out);
            }
            if self.aborted || self.sw.p2_spent >= P2_NODE_CAP {
                return None;
            }
            lim += 1;
        }
        None
    }

    // --- G1-sandwich --------------------------------------------------------

    /// Check a candidate full solution against the original cube.
    /// Every sandwich candidate must pass this before acceptance.
    fn verify_candidate(&self, moves: &[u8]) -> bool {
        let mut cube = Cubie {
            cp: self.start_cp,
            co: self.start_co,
            ep: self.start_ep,
            eo: self.start_eo,
        };
        for &m in moves {
            let mv = self.moves[m as usize];
            cube.apply(&mv);
        }
        cube.is_solved()
    }

    /// Bounded phase-1 search on the inverse cube (held in `self.sw`).
    /// On reaching G1, phase 2 gives R and the full candidate is
    /// M = P ++ invert(R) ++ invert(A), where P is the outer path and A
    /// the inverse-side path walked here.
    fn inverse_dfs(&mut self, q: i32, t: u32, f: u32, s: u32, outer_depth: i32, tail: i32) {
        if self.aborted {
            return;
        }
        self.spent += 1;
        self.sw.inner_spent += 1;
        if self.spent >= self.cap || self.sw.inner_spent >= self.sw.inner_cap {
            if self.spent >= self.cap {
                self.aborted = true;
            }
            return;
        }
        if t == 0 && f == 0 && s == 0 {
            let cp = perm_index(&self.sw.cube.cp);
            let mut ep8 = [0u8; 8];
            ep8.copy_from_slice(&self.sw.cube.ep[0..8]);
            let ep = perm_index(&ep8);
            let mut sp4 = [0u8; 4];
            for i in 0..4 {
                sp4[i] = self.sw.cube.ep[8 + i] - 8;
            }
            let sp = perm_index(&sp4);
            let room = std::cmp::min(self.best_len - 1, MAX_TOTAL_LEN) - (outer_depth + q);
            if room >= 0 {
                if let Some(r) = self.phase2_list(cp, ep, sp, room) {
                    let mut m: Vec<u8> = Vec::new();
                    for i in 0..outer_depth as usize {
                        m.push(self.path1[i]);
                    }
                    for i in (0..r.len()).rev() {
                        m.push(invert_move(r[i] as usize) as u8);
                    }
                    for i in (0..q as usize).rev() {
                        m.push(invert_move(self.sw.path[i] as usize) as u8);
                    }
                    if (m.len() as i32) < self.best_len && self.verify_candidate(&m) {
                        self.best_len = m.len() as i32;
                        self.best = m;
                    }
                }
            }
            return;
        }
        if q >= tail {
            return;
        }
        let h = self.eng.h1(t, f, s);
        if q + h > tail {
            return;
        }
        if outer_depth + q + h >= self.best_len {
            return;
        }
        let prev_face: i32 = if q > 0 {
            (self.sw.path[(q - 1) as usize] / 3) as i32
        } else {
            -1
        };
        let mut order = [0u8; 18];
        let mut child_h = [0i8; 18];
        let mut n_cand = 0usize;
        for m in 0..18 {
            let face = (m / 3) as i32;
            if face == prev_face {
                continue;
            }
            if prev_face != -1 && face == opposite_face(prev_face) && prev_face < face {
                continue;
            }
            child_h[n_cand] = unsafe {
                self.eng.h1(
                    rd16(&self.eng.twist_next, t as usize * 18 + m) as u32,
                    rd16(&self.eng.flip_next, f as usize * 18 + m) as u32,
                    rd16(&self.eng.slice_next, s as usize * 18 + m) as u32,
                )
            } as i8;
            order[n_cand] = m as u8;
            n_cand += 1;
        }
        for i in 1..n_cand {
            let key = order[i];
            let kh = child_h[i];
            let mut k = i as i32 - 1;
            while k >= 0 && child_h[k as usize] > kh {
                order[(k + 1) as usize] = order[k as usize];
                child_h[(k + 1) as usize] = child_h[k as usize];
                k -= 1;
            }
            order[(k + 1) as usize] = key;
            child_h[(k + 1) as usize] = kh;
        }
        for oi in 0..n_cand {
            let m = order[oi] as usize;
            self.sw.path[q as usize] = m as u8;
            let mv = self.moves[m];
            self.sw.cube.apply(&mv);
            self.inverse_dfs(
                q + 1,
                unsafe { rd16(&self.eng.twist_next, t as usize * 18 + m) } as u32,
                unsafe { rd16(&self.eng.flip_next, f as usize * 18 + m) } as u32,
                unsafe { rd16(&self.eng.slice_next, s as usize * 18 + m) } as u32,
                outer_depth,
                tail,
            );
            // Undo the move by applying its inverse.
            let mv_inv = self.moves[invert_move(m)];
            self.sw.cube.apply(&mv_inv);
            if self.aborted {
                return;
            }
        }
    }

    /// Sandwich probe at a phase-1 node of depth `depth`: replay the
    /// outer path P from the original cube, invert it, and if the
    /// inverse state is within TAIL of G1, run the bounded inverse
    /// search. The forward heuristic is only a cheap proxy — the true
    /// inverse heuristic decides.
    fn probe_sandwich(&mut self, depth: i32) {
        let mut cube = Cubie {
            cp: self.start_cp,
            co: self.start_co,
            ep: self.start_ep,
            eo: self.start_eo,
        };
        for i in 0..depth as usize {
            let mv = self.moves[self.path1[i] as usize];
            cube.apply(&mv);
        }
        let inv = cube.inverted();
        let it = twist_index(&inv.co);
        let i_f = flip_index(&inv.eo);
        let i_s = slice_index(&inv.ep);
        let h_inv = self.eng.h1(it, i_f, i_s);
        if h_inv > SANDWICH_TRIGGER_H || depth + h_inv >= self.best_len {
            return;
        }
        self.sw.cube = inv;
        self.sw.inner_spent = 0;
        self.sw.inner_cap = SANDWICH_INNER_CAP;
        self.inverse_dfs(0, it, i_f, i_s, depth, SANDWICH_TAIL);
    }

    // --- phase 1 ------------------------------------------------------------

    /// Phase-1 IDA* DFS. `h_in` is the heuristic of this node, already
    /// computed by the parent while ordering its children (-1 at the
    /// root, where it is computed here). `SAND` is a const generic so
    /// the sandwich check compiles out entirely when it is off.
    fn phase1<const SAND: bool>(&mut self, depth: i32, t: u32, f: u32, s: u32, d1lim: i32, h_in: i32) {
        if self.aborted {
            return;
        }
        self.spent += 1;
        if self.spent >= self.cap {
            self.aborted = true;
            return;
        }
        if t == 0 && f == 0 && s == 0 {
            let (cp, ep, sp) = self.replay_phase2_coords(depth as usize);
            self.len1 = depth;
            let room = std::cmp::min(self.best_len - 1, MAX_TOTAL_LEN) - depth;
            if room >= 0 {
                self.phase2(cp, ep, sp, room);
            }
            return;
        }
        if depth >= d1lim {
            return;
        }
        let h = if h_in >= 0 { h_in } else { self.eng.h1(t, f, s) };
        if depth + h > d1lim {
            return;
        }
        // G1-sandwich: when the forward state is close to G1, the inverse
        // state may be within a short tail of G1 too. The proxy h <= 4
        // keeps the replay cost low (h <= 5 was measured to cost time
        // for no gain: the wins need h1 of the inverse <= 4, and the two
        // heuristics stay within ~1 of each other).
        if SAND && h <= SANDWICH_TRIGGER_H && depth + h < self.best_len {
            self.probe_sandwich(depth);
            if self.aborted {
                return;
            }
        }
        let prev_face: i32 = if depth > 0 {
            (self.path1[(depth - 1) as usize] / 3) as i32
        } else {
            -1
        };
        // Score the admissible moves, cheapest child heuristic first.
        // Canonical form: never the same face twice in a row, and for
        // opposite faces only the lower-numbered face may come first.
        let mut order = [0u8; 18];
        let mut child_h = [0i8; 18];
        let mut n_cand = 0usize;
        for mi in 0..18 {
            let m = (mi + self.shift1) % 18;
            let face = (m / 3) as i32;
            if face == prev_face {
                continue;
            }
            if prev_face != -1 && face == opposite_face(prev_face) && prev_face < face {
                continue;
            }
            if self.ordering == 1 {
                // Cheap ordering: slice-twist pair distance only (2 move
                // lookups + 1 pruning lookup instead of 3 + 3). Ordering
                // need not be admissible; pruning still uses full h1.
                let ct = unsafe { rd16(&self.eng.twist_next, t as usize * 18 + m) };
                let cs = unsafe { rd16(&self.eng.slice_next, s as usize * 18 + m) };
                child_h[n_cand] =
                    unsafe { rd_prune(&self.eng.slice_twist, cs as usize * 2187 + ct as usize) };
            } else {
                child_h[n_cand] = unsafe {
                    self.eng.h1(
                        rd16(&self.eng.twist_next, t as usize * 18 + m) as u32,
                        rd16(&self.eng.flip_next, f as usize * 18 + m) as u32,
                        rd16(&self.eng.slice_next, s as usize * 18 + m) as u32,
                    )
                } as i8;
            }
            order[n_cand] = m as u8;
            n_cand += 1;
        }
        // Stable counting sort by child heuristic. Heuristic values are
        // small (0..~12), so a few dozen buckets cover them; clamping
        // keeps the sort correct even for a value above the bucket range
        // (clamped values stay in the last bucket, in stable order).
        const N_BUCKETS: usize = 32;
        let mut count = [0usize; N_BUCKETS];
        for i in 0..n_cand {
            count[(child_h[i] as usize).min(N_BUCKETS - 1)] += 1;
        }
        let mut pos = [0usize; N_BUCKETS];
        let mut acc = 0usize;
        for b in 0..N_BUCKETS {
            pos[b] = acc;
            acc += count[b];
        }
        let mut sorted_order = [0u8; 18];
        let mut sorted_h = [0i8; 18];
        for i in 0..n_cand {
            let b = (child_h[i] as usize).min(N_BUCKETS - 1);
            let p = pos[b];
            sorted_order[p] = order[i];
            sorted_h[p] = child_h[i];
            pos[b] = p + 1;
        }
        order = sorted_order;
        child_h = sorted_h;
        for oi in 0..n_cand {
            let m = order[oi] as usize;
            self.path1[depth as usize] = m as u8;
            // The child's heuristic was already computed while ordering,
            // so the recursive call does not recompute it.
            self.phase1::<SAND>(
                depth + 1,
                unsafe { rd16(&self.eng.twist_next, t as usize * 18 + m) } as u32,
                unsafe { rd16(&self.eng.flip_next, f as usize * 18 + m) } as u32,
                unsafe { rd16(&self.eng.slice_next, s as usize * 18 + m) } as u32,
                d1lim,
                child_h[oi] as i32,
            );
            if self.aborted {
                return;
            }
        }
    }

    // --- top level ----------------------------------------------------------

    fn run(
        &mut self,
        t0: u32,
        f0: u32,
        s0: u32,
        orig_cp: &[u8; 8],
        orig_ep: &[u8; 12],
        budget: u64,
        restarts: u32,
    ) -> (Vec<u8>, u64) {
        self.ordering = ORDER_MODE.load(Ordering::Relaxed);
        self.best.clear();
        self.best_len = i32::MAX / 2;
        self.total_spent = 0;
        self.start_cp = *orig_cp;
        self.start_ep = *orig_ep;
        // The sandwich needs the original cube's full state; co/eo are
        // determined by the phase-1 coordinates, so decode them here.
        // Only when the sandwich is on, so the plain path pays nothing.
        self.use_sandwich = SANDWICH_MODE.load(Ordering::Relaxed) != 0;
        if self.use_sandwich {
            co_from_twist(t0, &mut self.start_co);
            eo_from_flip(f0, &mut self.start_eo);
        }
        let h0 = self.eng.h1(t0, f0, s0);
        let per_restart = budget / restarts.max(1) as u64;
        for r in 0..restarts.max(1) {
            self.shift1 = (r as usize * 7) % 18;
            self.shift2 = (r as usize * 3) % 10;
            self.spent = 0;
            self.cap = per_restart;
            self.aborted = false;
            // 1-pass mode: a cheap prefix (d1lim <= 12) establishes an
            // incumbent, then ONE deep pass goes straight to MAX_P1_DEPTH
            // with the remaining budget. The phase-1 tree is never pruned
            // by best_len, so the deep pass visits the depth-14 nodes
            // that IDA* starves on by re-walking the shallow levels.
            let onepass = ONEPASS_MODE.load(Ordering::Relaxed) != 0;
            let top = if onepass { 12 } else { MAX_P1_DEPTH };
            let mut d1lim = h0;
            while d1lim <= top {
                if self.aborted {
                    break;
                }
                self.len1 = 0;
                // Dispatch once per depth limit: the plain path runs the
                // SAND=false specialization with the sandwich compiled out.
                if self.use_sandwich {
                    self.phase1::<true>(0, t0, f0, s0, d1lim, -1);
                } else {
                    self.phase1::<false>(0, t0, f0, s0, d1lim, -1);
                }
                if !self.best.is_empty() && d1lim + 1 >= self.best_len {
                    break;
                }
                d1lim += 1;
            }
            if onepass && !self.aborted {
                self.len1 = 0;
                if self.use_sandwich {
                    self.phase1::<true>(0, t0, f0, s0, MAX_P1_DEPTH, -1);
                } else {
                    self.phase1::<false>(0, t0, f0, s0, MAX_P1_DEPTH, -1);
                }
            }
            self.total_spent += self.spent;
        }
        (std::mem::take(&mut self.best), self.total_spent)
    }
}

// ---------------------------------------------------------------------------
// C ABI for Node (fs + WebAssembly only)
// ---------------------------------------------------------------------------

static ENGINE: OnceLock<Engine> = OnceLock::new();
static ORDER_MODE: AtomicU32 = AtomicU32::new(0); // 0 = full-h1 ordering, 1 = slice-twist-only ordering
static SANDWICH_MODE: AtomicU32 = AtomicU32::new(0); // 0 = plain two-phase, 1 = G1-sandwich enabled
static ONEPASS_MODE: AtomicU32 = AtomicU32::new(0); // 0 = IDA* phase-1 loop, 1 = 1-pass deep DFS
static mut OUT_BUF: [u8; 32] = [0; 32];
static mut OUT_LEN: u32 = 0;

/// Scratch buffer for cp/ep inputs (8 + 12 bytes), owned by the module so
/// it can never overlap the caller's data or the tables.
static mut SCRATCH: [u8; 64] = [0; 64];

#[no_mangle]
pub extern "C" fn init_tables() {
    let _ = ENGINE.set(Engine::build());
}

#[no_mangle]
pub extern "C" fn set_order_mode(m: u32) {
    ORDER_MODE.store(m, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn set_sandwich(m: u32) {
    SANDWICH_MODE.store(m, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn set_onepass(m: u32) {
    ONEPASS_MODE.store(m, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn scratch_ptr() -> *mut u8 {
    unsafe { SCRATCH.as_mut_ptr() }
}

#[no_mangle]
pub extern "C" fn out_ptr() -> *mut u8 {
    unsafe { OUT_BUF.as_mut_ptr() }
}

#[no_mangle]
pub extern "C" fn out_len() -> u32 {
    unsafe { OUT_LEN }
}

/// Solve one cube. t0/f0/s0 are the phase-1 coordinates; cp/ep point at
/// the original cube's 8 corner / 12 edge permutation bytes. Returns nodes
/// spent (as f64, exact); the solution moves are written to
/// out_ptr()/out_len(). An empty result (no solution within budget) is
/// legal and reports length 0.
#[no_mangle]
pub extern "C" fn solve(
    t0: u32,
    f0: u32,
    s0: u32,
    cp_ptr: *const u8,
    ep_ptr: *const u8,
    budget: f64,
    restarts: u32,
) -> f64 {
    let eng = ENGINE.get().expect("init_tables not called");
    let mut orig_cp = [0u8; 8];
    let mut orig_ep = [0u8; 12];
    unsafe {
        std::ptr::copy_nonoverlapping(cp_ptr, orig_cp.as_mut_ptr(), 8);
        std::ptr::copy_nonoverlapping(ep_ptr, orig_ep.as_mut_ptr(), 12);
    }
    let mut probe = Probe::new(eng);
    let (moves, nodes) = probe.run(t0, f0, s0, &orig_cp, &orig_ep, budget as u64, restarts);
    unsafe {
        OUT_LEN = moves.len() as u32;
        OUT_BUF[..moves.len()].copy_from_slice(&moves);
    }
    nodes as f64
}
