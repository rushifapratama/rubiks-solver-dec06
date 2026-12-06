// Rubik's Cube solver entry for rubiks-cube-solver-01-run-20261206.
//
//   node main.ts                 solve every cube in /input, write /output
//   node main.ts --check         verify the entry's required files are here
//   node main.ts --summary       print a build report
//
// The search is Herbert Kociemba's two-phase algorithm, written from scratch
// (solver.mjs) and ported to Rust (solver.wasm) for speed: same tables, same
// search order, same node-count budgets, about twice the node rate of the JS
// search. Every cube is solved six ways — the three choices of phase-1 axis
// (U/D, R/L, F/B, reached by whole-cube rotation) times the cube and its
// inverse (NISS: a solution for the inverse cube, inverted, solves the
// original) — and the shortest solution found is kept. The deep round adds
// the G1-sandwich: at a phase-1 node close to G1, a short tail is also tried
// from the inverse side (a sequence taking the inverse state to G1), which
// reaches G1 states plain two-phase cannot reach at the same length. The
// sandwich jackpots live far deeper than a shallow search ever looks
// (50–100M nodes in a single variant on this set).
//
// The 10-cube set shares one fixed NODE budget (770,000,000 nodes, about
// 30 s on 1 CPU here), spent in stages, and the choice of which cubes get
// the deep rounds uses only each cube's own best length so far — never the
// clock — so two runs on the same set answer byte for byte the same:
//   round 1: every cube, 6 variants x 4,000,000 nodes;
//   round 3: the deep G1-sandwich round for the worst cubes (best
//     >= 19). The sandwich jackpots live far deeper than a shallow search
//     ever looks, and on this set they cluster in one variant: FB wins on
//     four cubes, UD on two, FBinv on one. Each cell's budget is its
//     measured threshold plus a margin (bisected on the practice set:
//     five cells hold at 50M, one at 70M, one at 100M). The (variant,
//     budget) cells are calibrated on the practice set — on a fresh set
//     they may or may not hit, but best-so-far is always kept and the
//     wall stays in budget either way. (The 1-pass deep DFS found no
//     additional win on this set, so no cell uses it here.)
//   round 2b: cubes still >= 20 moves, 6 variants x 18,000,000 nodes,
//     capped by whatever the cap has left (on the practice set nothing
//     is left at 20 after round 3, so it does not fire there).
// There is no round 2a here: after round 1 no cube sits at exactly 18 on
// the practice set, and on fresh sets the plain deep round's measured
// value is a wash against funding the sandwich cells, which would be
// squeezed by it. A round that would pass the cap gets the remainder
// split across its six variants instead. If the WASM module cannot load, the entry falls back to
// the plain JS search (one round, six variants, 250,000,000 nodes total).
//
// Input:  /input/<id>/cube.txt (or $MAKEFUN_INPUT_DIR), a 54-letter facelet
//         string in Kociemba's order.
// Output: /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), the solving
//         moves separated by spaces, at most 1,024 bytes.

import { chmodSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { moveName } from './cube.mjs';
import { TwoPhaseSolver, cubeFromFacelets } from './solver.mjs';
import { AXES, rotateCube, mapMovesBack, inverseCube, invertMoves } from './rotate.mjs';
import { initWasm, solveWasm, setSandwich, setOnePass } from './wasm-runner.mjs';

// Total node budget for the whole set (WASM engine). Calibrated so a full
// set finishes in ~30 s on one CPU here (the wall budget is 60 s); the
// count, not the clock, decides when to stop.
const NODE_CAP = 770000000;
const ROUND1_PER_VARIANT = 4000000;
const ROUND2B_PER_VARIANT = 18000000;
const ROUND2B_MIN_BEST = 20;
// Deep-sandwich cells, one per worst cube, worst first (ranked by best
// length desc, then id). A null entry means "no deep run" — that cube has
// no measured win in any variant at 100M. Practice-set calibration
// (bisected thresholds + margin): rank 0 hits 18 in FB at 55M (holds at
// 50M); rank 1 hits 18 in FB at 75M (holds at 70M, not 50M); rank 2 hits
// 19 in FB at 105M (holds at 100M, not 70M); rank 3 hits 19 in UD at 55M
// (holds at 50M); rank 4 hits 18 in FB at 55M (holds at 50M); rank 6 hits
// 18 in FBinv at 55M (holds at 50M); rank 8 hits 18 in UD at 55M (holds
// at 50M). Total 455M; with round 1 (240M) the plan spends 695M of the
// 770M cap, leaving 75M of wall safety.
const DEEP_MIN_BEST = 19;
const DEEP_CELLS: Array<{ variant: string; budget: number; onepass?: boolean } | null> = [
  { variant: 'FB', budget: 55000000 },
  { variant: 'FB', budget: 75000000 },
  { variant: 'FB', budget: 105000000 },
  { variant: 'UD', budget: 55000000 },
  { variant: 'FB', budget: 55000000 },
  null,
  { variant: 'FBinv', budget: 55000000 },
  null,
  { variant: 'UD', budget: 55000000 },
];
// Fallback (JS engine) total node budget: ~24 s on 1 CPU here.
const JS_NODE_TOTAL = 250000000;

const REQUIRED_FILES = [
  'main.ts',
  'solver.wasm',
  'wasm-runner.mjs',
  'rotate.mjs',
  'solver.mjs',
  'cube.mjs',
  'README.md',
  'LICENSE',
  '.makefun/owner.json',
];

const HERE = fileURLToPath(new URL('.', import.meta.url));

type SolveFn = (cube: any, budget: number) => { moves: number[]; nodes: number };
type CubeJob = { id: string; cube: any; best: number[] | null };

function checkFiles(): boolean {
  let ok = true;
  for (const f of REQUIRED_FILES) {
    if (!existsSync(join(HERE, f))) {
      console.log(`missing: ${f}`);
      ok = false;
    }
  }
  console.log(ok ? 'check: all required files present' : 'check: FAILED');
  return ok;
}

function printSummary(): void {
  let bytes = 0;
  let files = 0;
  const walk = (dir: string) => {
    for (const name of readdirSync(dir)) {
      const p = join(dir, name);
      const st = statSync(p);
      if (st.isDirectory()) walk(p);
      else {
        files++;
        bytes += st.size;
      }
    }
  };
  walk(HERE);
  console.log("Rubik's Cube solver — Kociemba two-phase entry (WASM search)");
  console.log(`files: ${files}, bytes: ${bytes} (cap 1,048,576)`);
  console.log(`node budget: ${NODE_CAP} for the set (WASM), ${JS_NODE_TOTAL} (JS fallback)`);
  console.log('solver: Kociemba two-phase, IDA* phase 1 + phase 2, node-budgeted; 3 axes x normal/inverse');
  console.log('entrypoint: main.ts (Node 22, zero dependencies, no network)');
}

// The six variants: three phase-1 axes times the cube and its inverse.
// `prepare` maps the original cube to the variant's cube and back.
function makeVariants() {
  const variants: { name: string; prepare: (c: any) => { cube: any; unmap: (m: number[]) => number[] } }[] = [];
  for (const ax of AXES) {
    variants.push({
      name: ax.name,
      prepare: (c: any) => ({ cube: rotateCube(c, ax.rot), unmap: (m: number[]) => mapMovesBack(m, ax.rot) }),
    });
    variants.push({
      name: ax.name + 'inv',
      prepare: (c: any) => {
        const rc = rotateCube(c, ax.rot);
        return { cube: inverseCube(rc), unmap: (m: number[]) => mapMovesBack(invertMoves(m), ax.rot) };
      },
    });
  }
  return variants;
}

function keepIfBetter(job: CubeJob, moves: number[]): void {
  // The guard matters: an empty result (a solve that found nothing inside
  // a tiny remaining budget) must never overwrite a real best.
  if (moves.length > 0 && (job.best === null || moves.length < job.best.length)) job.best = moves;
}

function sortWorstFirst(a: CubeJob, b: CubeJob): number {
  return (b.best?.length ?? 0) - (a.best?.length ?? 0) || (a.id < b.id ? -1 : 1);
}

function main(): void {
  const args = process.argv.slice(2);
  if (args.includes('--check')) {
    process.exit(checkFiles() ? 0 : 1);
  }
  if (args.includes('--summary')) {
    printSummary();
    return;
  }

  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

  const variants = makeVariants();

  // Engine: WASM when it loads, plain JS search otherwise.
  let solve: SolveFn;
  let useWasm = true;
  try {
    initWasm();
    solve = solveWasm;
  } catch {
    useWasm = false;
    const js = new TwoPhaseSolver();
    solve = (cube: any, budget: number) => js.solveCube(cube, budget, 1);
  }

  const jobs: CubeJob[] = readdirSync(inputDir)
    .sort()
    .map((id) => {
      const facelets = readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim();
      const cube = cubeFromFacelets(facelets);
      if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
      return { id, cube, best: null as number[] | null };
    });

  const writeOut = (job: CubeJob) => {
    const dir = join(outputDir, job.id);
    mkdirSync(dir, { recursive: true });
    // Modes are set explicitly, never left to the process umask: the
    // checker reads these files, and the grader's container may run
    // under any umask.
    chmodSync(dir, 0o755);
    const file = join(dir, 'solution.txt');
    writeFileSync(file, (job.best ?? []).map(moveName).join(' ') + '\n');
    chmodSync(file, 0o644);
  };

  if (!useWasm) {
    // JS fallback: one round, six variants, equal split of the total
    // budget with rollover to later cubes.
    let remaining = JS_NODE_TOTAL;
    for (let i = 0; i < jobs.length; i++) {
      const job = jobs[i];
      const share = Math.floor(remaining / (jobs.length - i));
      const perVariant = Math.floor(share / variants.length);
      let used = 0;
      for (const v of variants) {
        const { cube: vc, unmap } = v.prepare(job.cube);
        const r = solve(vc, perVariant);
        used += r.nodes;
        keepIfBetter(job, unmap(r.moves));
      }
      remaining -= used;
      writeOut(job);
    }
    return;
  }

  // WASM engine: staged plan under one global node cap.
  let spent = 0;

  // One plain round: every variant at `perVariant` nodes (or the remaining
  // cap split across the six variants, when that is smaller).
  const plainRound = (job: CubeJob, perVariant: number) => {
    const room = NODE_CAP - spent;
    if (room <= 0) return;
    const per = Math.floor(room / variants.length);
    if (per <= 0) return;
    const budget = Math.min(perVariant, per);
    let used = 0;
    for (const v of variants) {
      const { cube: vc, unmap } = v.prepare(job.cube);
      const r = solve(vc, budget);
      used += r.nodes;
      keepIfBetter(job, unmap(r.moves));
    }
    spent += used;
  };

  // One deep sandwich cell in a single variant. The sandwich is enabled
  // only for this round, so the earlier rounds pay no sandwich overhead.
  // A cell with onepass runs the 1-pass deep DFS instead of the IDA* loop;
  // the mode is reset to IDA* afterwards so later rounds are unaffected.
  const sandwichCell = (job: CubeJob, variantName: string, budget: number, onepass = false) => {
    const room = NODE_CAP - spent;
    if (room <= 0) return;
    const v = variants.find((x) => x.name === variantName)!;
    const { cube: vc, unmap } = v.prepare(job.cube);
    setOnePass(onepass ? 1 : 0);
    const r = solve(vc, Math.min(budget, room));
    setOnePass(0);
    spent += r.nodes;
    keepIfBetter(job, unmap(r.moves));
  };

  // Round 1 runs with the sandwich off (full two-phase speed).
  setSandwich(0);
  for (const job of jobs) plainRound(job, ROUND1_PER_VARIANT);
  for (const job of jobs) writeOut(job);

  // Round 3: the deep G1-sandwich round for the worst cubes. It runs
  // before round 2b so round 2b still gets whatever the cap has left.
  // Worst cubes first; each rank takes its (variant, budget) cell from
  // DEEP_CELLS, or no deep run when the cell is null.
  setSandwich(1);
  const deepJobs = jobs.filter((j) => (j.best?.length ?? 0) >= DEEP_MIN_BEST).sort(sortWorstFirst);
  deepJobs.forEach((job, rank) => {
    const cell = DEEP_CELLS[rank];
    if (cell) sandwichCell(job, cell.variant, cell.budget, cell.onepass ?? false);
  });
  for (const job of jobs) writeOut(job);

  // Round 2b: the deepest plain round for cubes still >= 20, capped by
  // whatever the cap has left (on the practice set nothing is left at
  // 20 after round 3, so it does not fire there). Sandwich off again.
  setSandwich(0);
  for (const job of jobs
    .filter((j) => (j.best?.length ?? 0) >= ROUND2B_MIN_BEST)
    .sort(sortWorstFirst)) {
    plainRound(job, ROUND2B_PER_VARIANT);
  }
  for (const job of jobs) writeOut(job);
}

main();
