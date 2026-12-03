// Nonogram solver, written from scratch.
// Deterministic: no clock, no randomness. Work is bounded by counted search nodes.
// Line reasoning uses a deterministic automaton for a clue: gaps between blocks,
// runs of filled cells of exactly the block lengths, then a final gap. Forward and
// backward reachable states over that automaton give, for every cell, whether a
// completion of the line can place a filled or an empty cell there.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const UNKNOWN = 0, FILLED = 1, EMPTY = -1;

// Build the automaton for one clue. Returns { trans, accept, start, count }
// trans[state] = [nextOnEmpty, nextOnFilled], -1 when impossible.
function buildAutomaton(clue) {
  const k = clue.length;
  const gapId = [];
  let next = 0;
  for (let j = 0; j <= k; j++) gapId.push(next++);
  const runId = []; // runId[j][r] for r = 1..clue[j]
  for (let j = 0; j < k; j++) {
    const row = [ -1 ];
    for (let r = 1; r <= clue[j]; r++) row.push(next++);
    runId.push(row);
  }
  const count = next;
  const trans = Array.from({ length: count }, () => [-1, -1]);
  const accept = new Array(count).fill(false);
  for (let j = 0; j <= k; j++) {
    const g = gapId[j];
    if (j < k) {
      trans[g][0] = g;
      trans[g][1] = runId[j][1];
    } else {
      trans[g][0] = g;
      trans[g][1] = -1;
      accept[g] = true;
    }
  }
  if (k === 0) accept[gapId[0]] = true;
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j]; r++) {
      const s = runId[j][r];
      if (r < clue[j]) {
        trans[s][1] = runId[j][r + 1];
        trans[s][0] = -1;
      } else {
        trans[s][0] = gapId[j + 1];
        trans[s][1] = -1;
        if (j === k - 1) accept[s] = true;
      }
    }
  }
  return { trans, accept, start: gapId[0], count };
}

// Shared counted work budget across the whole set: line deductions are the
// unit of work, so the total run is bounded by count, never by the clock.
const WORK = { lines: 0, limit: 110000 };
// Scratch state sets for lineDeductions, reused to avoid per-line allocation.
let scratchF = new Uint8Array(8192), scratchB = new Uint8Array(8192);

// For one line (array of UNKNOWN/FILLED/EMPTY and its automaton), compute forced
// cells. Returns null on contradiction, otherwise an Int8Array of deductions
// (UNKNOWN where either value is still possible).
function lineDeductions(cells, auto) {
  WORK.lines++;
  const n = cells.length;
  const S = auto.count;
  const stride = S;
  if ((n + 1) * stride > scratchF.length) {
    scratchF = new Uint8Array((n + 1) * stride * 2);
    scratchB = new Uint8Array((n + 1) * stride * 2);
  }
  const fwd = scratchF, bwd = scratchB;
  fwd.fill(0, 0, (n + 1) * stride);
  bwd.fill(0, 0, (n + 1) * stride);
  fwd[auto.start] = 1;
  for (let i = 0; i < n; i++) {
    const off = i * stride, noff = (i + 1) * stride;
    const v = cells[i];
    for (let s = 0; s < S; s++) if (fwd[off + s]) {
      if (v !== FILLED) { const t = auto.trans[s][0]; if (t >= 0) fwd[noff + t] = 1; }
      if (v !== EMPTY) { const t = auto.trans[s][1]; if (t >= 0) fwd[noff + t] = 1; }
    }
  }
  let anyAccept = false;
  for (let s = 0; s < S; s++) if (fwd[n * stride + s] && auto.accept[s]) anyAccept = true;
  if (!anyAccept) return null;
  for (let s = 0; s < S; s++) bwd[n * stride + s] = auto.accept[s] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const off = i * stride, noff = (i + 1) * stride;
    const v = cells[i];
    for (let s = 0; s < S; s++) {
      if (v !== FILLED) { const t = auto.trans[s][0]; if (t >= 0 && bwd[noff + t]) bwd[off + s] = 1; }
      if (v !== EMPTY) { const t = auto.trans[s][1]; if (t >= 0 && bwd[noff + t]) bwd[off + s] = 1; }
    }
  }
  if (!bwd[auto.start]) return null;
  const out = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    let canEmpty = false, canFilled = false;
    const v = cells[i];
    for (let s = 0; s < S; s++) {
      if (!fwd[i * stride + s] || !bwd[i * stride + s]) continue;
      if (v !== FILLED) { const t = auto.trans[s][0]; if (t >= 0 && bwd[(i + 1) * stride + t]) canEmpty = true; }
      if (v !== EMPTY) { const t = auto.trans[s][1]; if (t >= 0 && bwd[(i + 1) * stride + t]) canFilled = true; }
    }
    if (!canEmpty && !canFilled) return null;
    if (canFilled && !canEmpty) out[i] = FILLED;
    else if (canEmpty && !canFilled) out[i] = EMPTY;
  }
  return out;
}

class Puzzle {
  constructor(width, height, rowClues, colClues) {
    this.w = width; this.h = height;
    this.rowClues = rowClues; this.colClues = colClues;
    this.rowAuto = rowClues.map(buildAutomaton);
    this.colAuto = colClues.map(buildAutomaton);
  }
  // Propagate in place on grid (Int8Array h*w). Returns false on contradiction.
  propagate(grid) {
    const { w, h } = this;
    const inRow = new Array(h).fill(true);
    const inCol = new Array(w).fill(true);
    const rowQ = []; for (let r = h - 1; r >= 0; r--) rowQ.push(r);
    const colQ = []; for (let c = w - 1; c >= 0; c--) colQ.push(c);
    const line = new Int8Array(Math.max(w, h));
    while (rowQ.length || colQ.length) {
      while (rowQ.length) {
        const r = rowQ.pop(); inRow[r] = false;
        for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
        const ded = lineDeductions(line.subarray(0, w), this.rowAuto[r]);
        if (!ded) return false;
        for (let c = 0; c < w; c++) {
          if (ded[c] !== UNKNOWN && grid[r * w + c] === UNKNOWN) {
            grid[r * w + c] = ded[c];
            if (!inCol[c]) { inCol[c] = true; colQ.push(c); }
          }
        }
      }
      while (colQ.length) {
        const c = colQ.pop(); inCol[c] = false;
        for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
        const ded = lineDeductions(line.subarray(0, h), this.colAuto[c]);
        if (!ded) return false;
        for (let r = 0; r < h; r++) {
          if (ded[r] !== UNKNOWN && grid[r * w + c] === UNKNOWN) {
            grid[r * w + c] = ded[r];
            if (!inRow[r]) { inRow[r] = true; rowQ.push(r); }
          }
        }
      }
    }
    return true;
  }
}

// Generate up to `cap` completions of one line consistent with its cells and
// clue, using the automaton's backward-reachable states to prune every step.
function generatePlacements(cells, auto, cap) {
  const n = cells.length, S = auto.count, stride = S;
  const bwd = new Uint8Array((n + 1) * stride);
  for (let s = 0; s < S; s++) bwd[n * stride + s] = auto.accept[s] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const v = cells[i];
    for (let s = 0; s < S; s++) {
      if (v !== FILLED) { const t = auto.trans[s][0]; if (t >= 0 && bwd[(i + 1) * stride + t]) bwd[i * stride + s] = 1; }
      if (v !== EMPTY) { const t = auto.trans[s][1]; if (t >= 0 && bwd[(i + 1) * stride + t]) bwd[i * stride + s] = 1; }
    }
  }
  if (!bwd[auto.start]) return [];
  const out = [];
  const cur = new Int8Array(n);
  const walk = (i, s) => {
    if (out.length >= cap) return;
    if (i === n) { if (auto.accept[s]) out.push(Int8Array.from(cur)); return; }
    const v = cells[i];
    if (v !== FILLED) {
      const t = auto.trans[s][0];
      if (t >= 0 && bwd[(i + 1) * stride + t]) { cur[i] = EMPTY; walk(i + 1, t); }
    }
    if (out.length >= cap) return;
    if (v !== EMPTY) {
      const t = auto.trans[s][1];
      if (t >= 0 && bwd[(i + 1) * stride + t]) { cur[i] = FILLED; walk(i + 1, t); }
    }
  };
  walk(0, auto.start);
  return out;
}

// Counted depth-first search. budget = { nodes, limit }
function search(puzzle, grid, budget) {
  if (budget.nodes >= budget.limit || WORK.lines >= WORK.limit) return null;
  budget.nodes++;
  const g = Int8Array.from(grid);
  if (!puzzle.propagate(g)) return null;
  // Pick the unknown cell in the line with the fewest unknowns (most constrained).
  let bestIdx = -1, bestScore = Infinity;
  const { w, h } = puzzle;
  // Row scan for a good branching cell.
  for (let r = 0; r < h; r++) {
    let unknowns = 0, first = -1;
    for (let c = 0; c < w; c++) {
      if (g[r * w + c] === UNKNOWN) { unknowns++; if (first < 0) first = r * w + c; }
    }
    if (unknowns > 0 && unknowns < bestScore) { bestScore = unknowns; bestIdx = first; }
  }
  for (let c = 0; c < w; c++) {
    let unknowns = 0, first = -1;
    for (let r = 0; r < h; r++) {
      if (g[r * w + c] === UNKNOWN) { unknowns++; if (first < 0) first = r * w + c; }
    }
    if (unknowns > 0 && unknowns < bestScore) { bestScore = unknowns; bestIdx = first; }
  }
  if (bestIdx < 0) return g; // fully decided and consistent
  // Placement branching (revision 3): find a row or column with the fewest
  // valid completions (2..8) and branch over whole lines instead of one cell.
  {
    let bestLine = null; // { isRow, index, placements }
    const lineCells = new Int8Array(Math.max(w, h));
    for (let r = 0; r < h && (!bestLine || bestLine.placements.length > 2); r++) {
      let unk = 0;
      for (let c = 0; c < w; c++) { lineCells[c] = g[r * w + c]; if (lineCells[c] === UNKNOWN) unk++; }
      if (!unk) continue;
      const pl = generatePlacements(lineCells.subarray(0, w), puzzle.rowAuto[r], 21);
      if (pl.length >= 2 && pl.length <= 20 && (!bestLine || pl.length < bestLine.placements.length)) {
        bestLine = { isRow: true, index: r, placements: pl };
      }
    }
    for (let c = 0; c < w && (!bestLine || bestLine.placements.length > 2); c++) {
      let unk = 0;
      for (let r = 0; r < h; r++) { lineCells[r] = g[r * w + c]; if (lineCells[r] === UNKNOWN) unk++; }
      if (!unk) continue;
      const pl = generatePlacements(lineCells.subarray(0, h), puzzle.colAuto[c], 21);
      if (pl.length >= 2 && pl.length <= 20 && (!bestLine || pl.length < bestLine.placements.length)) {
        bestLine = { isRow: false, index: c, placements: pl };
      }
    }
    if (bestLine) {
      for (const pl of bestLine.placements) {
        const g2 = Int8Array.from(g);
        if (bestLine.isRow) {
          for (let c = 0; c < w; c++) g2[bestLine.index * w + c] = pl[c];
        } else {
          for (let r = 0; r < h; r++) g2[r * w + bestLine.index] = pl[r];
        }
        const solved = search(puzzle, g2, budget);
        if (solved) return solved;
        if (budget.nodes >= budget.limit || WORK.lines >= WORK.limit) return null;
      }
      return null;
    }
  }
  for (const value of [FILLED, EMPTY]) {
    g[bestIdx] = value;
    const solved = search(puzzle, g, budget);
    if (solved) return solved;
    if (budget.nodes >= budget.limit) return null;
  }
  return null;
}

function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const clues = [];
  for (let i = 1; i < lines.length && clues.length < height + width; i++) {
    const toks = lines[i].split(/\s+/).map(Number).filter((x) => Number.isFinite(x));
    if (toks.length === 1 && toks[0] === 0) clues.push([]);
    else clues.push(toks);
  }
  while (clues.length < height + width) clues.push([]);
  return new Puzzle(width, height, clues.slice(0, height), clues.slice(height, height + width));
}

// Completable table for an automaton: comp[s * (maxRem + 1) + k] is 1 when a
// string of exactly k further cells can take state s to an accepting state.
function buildCompletable(auto, maxRem) {
  const S = auto.count, stride = maxRem + 1;
  const comp = new Uint8Array(S * stride);
  for (let s = 0; s < S; s++) comp[s * stride] = auto.accept[s] ? 1 : 0;
  for (let k = 1; k <= maxRem; k++) {
    for (let s = 0; s < S; s++) {
      const t0 = auto.trans[s][0], t1 = auto.trans[s][1];
      if ((t0 >= 0 && comp[t0 * stride + k - 1]) || (t1 >= 0 && comp[t1 * stride + k - 1])) {
        comp[s * stride + k] = 1;
      }
    }
  }
  return comp;
}

// Revision 5: row-major automaton search. Walk the cells top-left to
// bottom-right carrying the current row's automaton state and every column's
// automaton state. A value is only ever placed when both automata can still
// complete in the cells that remain, so contradictions surface immediately
// instead of after a whole line is guessed. Iterative, counted, deterministic.
function solveRowMajor(puzzle, nodeLimit) {
  const { w, h } = puzzle;
  const N = w * h;
  const rowComp = puzzle.rowAuto.map((a) => buildCompletable(a, w));
  const colComp = puzzle.colAuto.map((a) => buildCompletable(a, h));
  const rowStride = w + 1, colStride = h + 1;
  const grid = new Int8Array(N);
  const colState = new Int32Array(w);
  for (let c = 0; c < w; c++) colState[c] = puzzle.colAuto[c].start;
  let rowState = puzzle.rowAuto[0].start;
  const init = new Uint8Array(N);
  const mask = new Uint8Array(N); // bit 1 = filled untried, bit 2 = empty untried
  const snapRow = new Int32Array(N);
  const snapCol = new Int32Array(N);
  let nodes = 0;
  let idx = 0;
  while (true) {
    if (idx === N) return grid;
    if (idx < 0) return null;
    const r = (idx / w) | 0, c = idx % w;
    if (!init[idx]) {
      init[idx] = 1;
      snapRow[idx] = rowState;
      snapCol[idx] = colState[c];
      let m = 0;
      const ra = puzzle.rowAuto[r], ca = puzzle.colAuto[c];
      const rt1 = ra.trans[rowState][1];
      if (rt1 >= 0 && rowComp[r][rt1 * rowStride + (w - c - 1)]) {
        const ct1 = ca.trans[colState[c]][1];
        if (ct1 >= 0 && colComp[c][ct1 * colStride + (h - r - 1)]) m |= 1;
      }
      const rt0 = ra.trans[rowState][0];
      if (rt0 >= 0 && rowComp[r][rt0 * rowStride + (w - c - 1)]) {
        const ct0 = ca.trans[colState[c]][0];
        if (ct0 >= 0 && colComp[c][ct0 * colStride + (h - r - 1)]) m |= 2;
      }
      mask[idx] = m;
    }
    if (mask[idx] === 0) {
      init[idx] = 0;
      idx--;
      if (idx >= 0) {
        const rr = (idx / w) | 0, cc = idx % w;
        rowState = snapRow[idx];
        colState[cc] = snapCol[idx];
        void rr;
      }
      continue;
    }
    if (++nodes > nodeLimit) return null;
    const ra = puzzle.rowAuto[r], ca = puzzle.colAuto[c];
    let v, vi;
    if (mask[idx] & 1) { mask[idx] &= ~1; v = FILLED; vi = 1; }
    else { mask[idx] &= ~2; v = EMPTY; vi = 0; }
    grid[idx] = v;
    rowState = ra.trans[snapRow[idx]][vi];
    colState[c] = ca.trans[snapCol[idx]][vi];
    idx++;
    if (idx < N && idx % w === 0) rowState = puzzle.rowAuto[(idx / w) | 0].start;
  }
}

function solvePuzzle(puzzle) {
  const area = puzzle.w * puzzle.h;
  // Counted node budget scaled by area, tightened in revision 2: each node
  // costs a full propagation, so large puzzles get a few hundred nodes, not
  // tens of thousands. The shared WORK line budget bounds the whole set.
  const limit = area <= 600 ? 1500 : area <= 2500 ? 600 : 300;
  const budget = { nodes: 0, limit };
  // Row-major automaton search first (revision 5): counted assignments, and
  // far stronger on the large puzzles than line guessing. The line search
  // below remains as the fallback when its budget is exhausted.
  const rm = solveRowMajor(puzzle, area <= 2500 ? 4000000 : 600000);
  if (rm) return rm;
  const empty = new Int8Array(area);
  const solved = search(puzzle, empty, budget);
  if (solved) return solved;
  // Fallback: propagate only and fill unknowns as empty, so the instance is
  // always answered in the stated format even when the budget is exhausted.
  const g = new Int8Array(area);
  puzzle.propagate(g);
  for (let i = 0; i < area; i++) if (g[i] === UNKNOWN) g[i] = EMPTY;
  return g;
}

function main() {
  let ids = [];
  try { ids = readdirSync(INPUT).sort(); } catch { ids = []; }
  const entries = [];
  for (const id of ids) {
    let text;
    try { text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'); } catch { continue; }
    entries.push({ id, puzzle: parsePuzzle(text) });
  }
  // Revision 4: solve in increasing area order, so the shared counted work
  // budget is spent on the puzzles most likely to finish first and a single
  // hard puzzle cannot starve easier ones later in id order.
  entries.sort((a, b) => (a.puzzle.w * a.puzzle.h) - (b.puzzle.w * b.puzzle.h));
  for (const { id, puzzle } of entries) {
    const grid = solvePuzzle(puzzle);
    const rows = [];
    for (let r = 0; r < puzzle.h; r++) {
      let row = '';
      for (let c = 0; c < puzzle.w; c++) row += grid[r * puzzle.w + c] === FILLED ? '#' : '.';
      rows.push(row);
    }
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}
main();
