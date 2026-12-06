// Whole-cube rotation and NISS (inverse-cube) utilities for the solver.
//
// A whole-cube rotation is an automorphism of the cube group: it moves every
// facelet's position by a 3D rotation rho and renames its colour by the same
// rotation (so the centres land back on their own faces). A solution found
// for the rotated cube maps back by applying the inverse colour renaming to
// its faces. NISS: solve the inverse cube; the inverse of that solution
// solves the original cube.
//
// Facelet geometry, derived from the net in cube.mjs (faces U, R, F, D, L,
// B; a facelet is read row by row as the face is seen from outside, U up
// for R, F, L and B, F at the bottom of U and at the top of D). Each face is
// described by its outward normal N and the two in-plane directions D (row
// increases) and R (column increases); a facelet at row r, column c sits at
// position N + D*(r-1) + R*(c-1) with outward normal N.

import { Cube } from './cube.mjs';

export const FACES = 'URFDLB';

// [normal, row-direction, column-direction] per face, x:+R, y:+U, z:+F.
const FACE_VECTORS = [
  { n: [0, 1, 0], d: [0, 0, 1], r: [1, 0, 0] }, // U: row0 = B, col0 = L
  { n: [1, 0, 0], d: [0, -1, 0], r: [0, 0, -1] }, // R: row0 = U, col0 = F
  { n: [0, 0, 1], d: [0, -1, 0], r: [1, 0, 0] }, // F: row0 = U, col0 = L
  { n: [0, -1, 0], d: [0, 0, -1], r: [1, 0, 0] }, // D: row0 = F, col0 = L
  { n: [-1, 0, 0], d: [0, -1, 0], r: [0, 0, 1] }, // L: row0 = U, col0 = B
  { n: [0, 0, -1], d: [0, -1, 0], r: [-1, 0, 0] }, // B: row0 = U, col0 = R
];

function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Facelet index -> [position, normal] as 3D vectors.
function faceletVectors(i) {
  const face = (i / 9) | 0;
  const r = ((i % 9) / 3) | 0;
  const c = i % 3;
  const v = FACE_VECTORS[face];
  const p = [
    v.n[0] + v.d[0] * (r - 1) + v.r[0] * (c - 1),
    v.n[1] + v.d[1] * (r - 1) + v.r[1] * (c - 1),
    v.n[2] + v.d[2] * (r - 1) + v.r[2] * (c - 1),
  ];
  return [p, v.n];
}

// [position, normal] -> facelet index.
function vectorsToFacelet(p, n) {
  let face = -1;
  for (let i = 0; i < 6; i++) {
    if (FACE_VECTORS[i].n[0] === n[0] && FACE_VECTORS[i].n[1] === n[1] && FACE_VECTORS[i].n[2] === n[2]) {
      face = i;
      break;
    }
  }
  const v = FACE_VECTORS[face];
  const rel = [p[0] - v.n[0], p[1] - v.n[1], p[2] - v.n[2]];
  const r = dot(rel, v.d) + 1;
  const c = dot(rel, v.r) + 1;
  return face * 9 + r * 3 + c;
}

function keyOf(vec) {
  return vec[0] + ',' + vec[1] + ',' + vec[2];
}

// A 3D rotation is a 3x3 matrix given by its three rows.
function applyMatrix(mat, v) {
  return [
    mat[0] * v[0] + mat[1] * v[1] + mat[2] * v[2],
    mat[3] * v[0] + mat[4] * v[1] + mat[5] * v[2],
    mat[6] * v[0] + mat[7] * v[1] + mat[8] * v[2],
  ];
}

// Build a rotation from its matrix: the facelet permutation and the colour
// renaming (face direction d -> rho(d)).
function makeRotation(mat) {
  const posMap = new Array(54);
  for (let i = 0; i < 54; i++) {
    const [p, n] = faceletVectors(i);
    posMap[i] = vectorsToFacelet(applyMatrix(mat, p), applyMatrix(mat, n));
  }
  const psi = {};
  for (let f = 0; f < 6; f++) {
    const turned = applyMatrix(mat, FACE_VECTORS[f].n);
    let to = -1;
    for (let g = 0; g < 6; g++) {
      if (keyOf(FACE_VECTORS[g].n) === keyOf(turned)) to = g;
    }
    psi[FACES[f]] = FACES[to];
  }
  const psiInv = {};
  for (const [a, b] of Object.entries(psi)) psiInv[b] = a;
  return { posMap, psi, psiInv };
}

// ROT_RL: old R(+x) becomes new U(+y); a quarter turn about the F/B axis.
// ROT_FB: old F(+z) becomes new U(+y); a quarter turn about the R/L axis.
export const ROT_RL = makeRotation([0, -1, 0, 1, 0, 0, 0, 0, 1]);
export const ROT_FB = makeRotation([1, 0, 0, 0, 0, 1, 0, -1, 0]);
export const ROT_UD = makeRotation([1, 0, 0, 0, 1, 0, 0, 0, 1]);

export const AXES = [
  { name: 'UD', rot: ROT_UD },
  { name: 'RL', rot: ROT_RL },
  { name: 'FB', rot: ROT_FB },
];

// Rotate a facelet string; returns a parseable facelet string.
export function rotateFacelets(s, rot) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[rot.posMap[i]] = rot.psi[s[i]];
  return out.join('');
}

// Rotate a Cube object (via its facelets).
export function rotateCube(cube, rot) {
  const s = rotateFacelets(cube.toFacelets(), rot);
  const c = Cube.fromFacelets(s);
  if (c === null) throw new Error('rotated facelets do not parse: ' + s);
  return c;
}

// Map a solution (move numbers) from the rotated frame back to the original.
export function mapMovesBack(moves, rot) {
  return moves.map((m) => {
    const face = (m / 3) | 0;
    const newFace = FACES.indexOf(rot.psiInv[FACES[face]]);
    return newFace * 3 + (m % 3);
  });
}

// Inverse cube: C^-1. cp'[cp[i]] = i, co'[cp[i]] = -co[i] (mod 3); same for
// edges (eo is its own inverse).
export function inverseCube(cube) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[cube.cp[i]] = i;
    co[cube.cp[i]] = (3 - cube.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[cube.ep[i]] = i;
    eo[cube.ep[i]] = cube.eo[i];
  }
  return new Cube({ cp, co, ep, eo });
}

// Inverse of a move list: reverse order, invert each move (quarter turns
// swap direction, half turns stay).
export function invertMoves(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    const p = m % 3;
    out.push(((m / 3) | 0) * 3 + (p === 1 ? 1 : 2 - p));
  }
  return out;
}
