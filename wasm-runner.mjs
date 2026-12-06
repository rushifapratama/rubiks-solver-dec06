// WASM runner for the Rubik's Cube solver.
//
// Loads solver.wasm (the Rust port of the two-phase search: same tables,
// same search order, same node-count budgets, so identical budgets give
// identical solutions at roughly twice the node rate of the JS search)
// with Node built-ins only (fs + WebAssembly, zero dependencies, no
// network) and exposes one solve call per cube. All budgets are fixed node
// counts, never the wall clock, so two runs on the same set answer byte
// for byte the same.

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const HERE = fileURLToPath(new URL('.', import.meta.url));

let api = null;
let memory = null;
let scratchAt = 0;

export function initWasm() {
  const bytes = readFileSync(HERE + 'solver.wasm');
  const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), {});
  api = instance.exports;
  memory = api.memory;
  scratchAt = api.scratch_ptr();
  api.init_tables();
}

// Enable/disable the G1-sandwich search in the WASM solver.
export function setSandwich(on) {
  api.set_sandwich(on ? 1 : 0);
}

// Enable/disable the 1-pass deep DFS in the WASM solver.
export function setOnePass(on) {
  api.set_onepass(on ? 1 : 0);
}

function twistOf(co) {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + co[i];
  return t;
}

function flipOf(eo) {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + eo[i];
  return f;
}

function choose(n, k) {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}

function sliceOf(ep) {
  const pos = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  const rev = [11 - pos[3], 11 - pos[2], 11 - pos[1], 11 - pos[0]];
  return choose(rev[0], 1) + choose(rev[1], 2) + choose(rev[2], 3) + choose(rev[3], 4);
}

// Solve one cube with a fixed node budget. Returns { moves, nodes }.
export function solveWasm(cube, budget) {
  const cpView = new Uint8Array(memory.buffer, scratchAt, 8);
  const epView = new Uint8Array(memory.buffer, scratchAt + 8, 12);
  cpView.set(cube.cp);
  epView.set(cube.ep);
  const nodes = api.solve(
    twistOf(cube.co),
    flipOf(cube.eo),
    sliceOf(cube.ep),
    scratchAt,
    scratchAt + 8,
    budget,
    1,
  );
  const len = api.out_len();
  const moves = Array.from(new Uint8Array(memory.buffer, api.out_ptr(), len));
  return { moves, nodes };
}
