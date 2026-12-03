// Nonogram solver for make.fun's nonogram-solver-01.
// One program answers 10 puzzles in a single run (60 s wall for the whole set).
// Each puzzle is all-or-nothing (1000 points or 0), so every puzzle must be
// solved completely. Strategy, per puzzle:
//   1. Exact line solving (forward/backward DP per line) to a fixed point.
//   2. Full probing: every unknown cell tried both ways; a value that
//      contradicts is ruled out, and cells both trials agree on are set.
//      On medium puzzles this collapses the puzzle to a handful of cells.
//   3. Depth-first search: branch on the most-constrained line (fewest
//      consistent placements). When a line has few placements, branch on
//      every placement of the line; otherwise branch on one cell of that
//      line (binary, complete). Work is budgeted in line solves, never the
//      clock, so two runs write the same bytes.
// Determinism: no clock, no randomness; every choice is a pure function of
// the puzzle and a fixed work budget.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (line solves). Total is kept well under what 60 s allows, so a
// slower sandbox still finishes; a puzzle that cannot be solved in its budget
// is answered with its best partial grid (valid format, 0 points) rather than
// timing the whole run out.
const BUDGET_SMALL = 20000;
const BUDGET_MEDIUM = 120000;
const BUDGET_LARGE = 60000;
const BUDGET_TOTAL = 500000;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solving: forward/backward dynamic programming over one line.
// solveLine(line, clue, out): writes into out the cells every placement of
// the blocks consistent with `line` agrees on (UNKNOWN where placements
// disagree), and answers false when no placement fits (contradiction).
// ---------------------------------------------------------------------------
interface Dp {
  L: number;
  k: number;
  fwd: Uint8Array;
  bwd: Uint8Array;
  W1: number;
  W2: number;
  noEmpty: (a: number, b: number) => boolean;
  noFilled: (a: number, b: number) => boolean;
}

function dpTables(line: Int8Array, clue: number[]): Dp {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) {
    // No placement fits; still return tables so callers can see the failure.
    return { L, k, fwd, bwd: new Uint8Array((k + 1) * (L + 2)), W1, W2: L + 2, noEmpty, noFilled };
  }
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  return { L, k, fwd, bwd, W1, W2, noEmpty, noFilled };
}

function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const { L, k, fwd, bwd, W1, W2, noEmpty } = dpTables(line, clue);
  if (fwd[k * W1 + L] !== 1) return false;
  const canEmpty = new Uint8Array(L);
  const fillMark = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Number of consistent placements of a line, capped at cap + 1 (returns
// cap + 1 when there are more). Used to pick the most-constrained line.
function countPlacements(line: Int8Array, clue: number[], cap: number): number {
  const { L, k, fwd, W1, noEmpty, noFilled } = dpTables(line, clue);
  if (fwd[k * W1 + L] !== 1) return 0;
  const CAP = cap + 1;
  const cnt = new Float64Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? cnt[j * W1 + i - 1]! : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let add = 0;
        if (j === 1) add = cnt[s]!;
        else if (s >= 1 && line[s - 1] !== FILLED) add = cnt[(j - 1) * W1 + s - 1]!;
        v += add;
      }
      cnt[j * W1 + i] = v > CAP ? CAP : v;
    }
  }
  return Math.min(cnt[k * W1 + L]!, CAP);
}

// Every consistent placement of a line (each a full line array), up to cap.
function enumPlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] {
  const { L, k, fwd, bwd, W1, W2, noEmpty, noFilled } = dpTables(line, clue);
  const out: Int8Array[] = [];
  if (fwd[k * W1 + L] !== 1) return out;
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j: number, minS: number): void => {
    if (out.length >= cap) return;
    if (j === k) {
      if (minS >= L || noFilled(minS, L)) out.push(Int8Array.from(cur));
      return;
    }
    const len = clue[j]!;
    for (let s = minS; s + len <= L; s++) {
      if (out.length >= cap) return;
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      for (let i = s; i < e; i++) cur[i] = FILLED;
      rec(j + 1, e + 1);
      for (let i = s; i < e; i++) cur[i] = EMPTY;
      if (line[s] === FILLED) break;
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point (dirty lines only), on `grid` in place.
// Returns {status, work}: 'solved' | 'stuck' | 'contradiction'.
// ---------------------------------------------------------------------------
type Status = 'solved' | 'stuck' | 'contradiction';

function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  const lineClue = (cells: ArrayLike<number>): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells as unknown as Iterable<number>) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!same(lineClue(col), cols[x]!)) return false;
  }
  return true;
}

function propagate(puzzle: Puzzle, grid: Int8Array, budget: number, dirtyRows?: Uint8Array, dirtyCols?: Uint8Array): { status: Status; work: number } {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y]!, rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x]!, colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

// ---------------------------------------------------------------------------
// Probing: line solving, then each unknown cell tried filled and empty; a
// value that contradicts is ruled out, and cells both trials agree on are
// set. Repeats until a full pass moves nothing.
// ---------------------------------------------------------------------------
function probe(puzzle: Puzzle, grid: Int8Array, budget: number): { status: Status; work: number } {
  const { width: W, height: H } = puzzle;
  let work = 0;
  let r = propagate(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      // Trial A: cell filled.
      const ga = grid.slice();
      ga[cell] = FILLED;
      const dra = new Uint8Array(H);
      const dca = new Uint8Array(W);
      dra[(cell / W) | 0] = 1;
      dca[cell % W] = 1;
      const ra = propagate(puzzle, ga, budget - work, dra, dca);
      work += ra.work;
      if (ra.status === 'solved') {
        grid.set(ga);
        return { status: 'solved', work };
      }
      // Trial B: cell empty.
      const gb = grid.slice();
      gb[cell] = EMPTY;
      const drb = new Uint8Array(H);
      const dcb = new Uint8Array(W);
      drb[(cell / W) | 0] = 1;
      dcb[cell % W] = 1;
      const rb = propagate(puzzle, gb, budget - work, drb, dcb);
      work += rb.work;
      if (work > budget) return { status: 'stuck', work };
      if (rb.status === 'solved' && ra.status === 'contradiction') {
        grid.set(gb);
        return { status: 'solved', work };
      }
      if (ra.status === 'contradiction' && rb.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (ra.status === 'contradiction') {
        grid.set(gb);
        changed = true;
      } else if (rb.status === 'contradiction') {
        grid.set(ga);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && ga[i] !== UNKNOWN && ga[i] === gb[i]) {
            grid[i] = ga[i]!;
            changed = true;
          }
        }
        if (changed) {
          const rr = propagate(puzzle, grid, budget - work);
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// ---------------------------------------------------------------------------
// Depth-first search over propagation + probing, branching on the
// most-constrained line (fewest consistent placements).
// ---------------------------------------------------------------------------
const LINE_BRANCH_MAX = 32; // branch on a line's placements only when it has this few or fewer

interface Branch {
  isRow: boolean;
  idx: number;
  count: number;
  placements: Int8Array[];
}

function pickBranchLine(puzzle: Puzzle, grid: Int8Array): Branch | null {
  const { width: W, height: H, rows, cols } = puzzle;
  const lineBuf = new Int8Array(Math.max(W, H));
  let best: { isRow: boolean; idx: number; count: number } | null = null;
  const consider = (isRow: boolean, idx: number, clue: number[]): void => {
    const n = isRow ? W : H;
    for (let i = 0; i < n; i++) lineBuf[i] = isRow ? grid[idx * W + i]! : grid[i * W + idx]!;
    let unk = 0;
    for (let i = 0; i < n; i++) if (lineBuf[i] === UNKNOWN) unk++;
    if (unk === 0) return;
    const c = countPlacements(lineBuf.subarray(0, n), clue, LINE_BRANCH_MAX);
    if (c <= 1) return;
    if (!best || c < best.count) best = { isRow, idx, count: c };
  };
  for (let y = 0; y < H; y++) consider(true, y, rows[y]!);
  for (let x = 0; x < W; x++) consider(false, x, cols[x]!);
  if (!best) return null;
  const n = best.isRow ? W : H;
  for (let i = 0; i < n; i++) lineBuf[i] = best.isRow ? grid[best.idx * W + i]! : grid[i * W + best.idx]!;
  const placements = enumPlacements(lineBuf.subarray(0, n), best.isRow ? rows[best.idx]! : cols[best.idx]!, LINE_BRANCH_MAX);
  return { ...best, placements };
}

function solvePuzzle(puzzle: Puzzle, budget: number): { grid: Int8Array; solved: boolean; work: number } {
  const { width: W, height: H } = puzzle;
  let work = 0;
  let out = false;
  const grid0 = new Int8Array(W * H);
  const visit = (grid: Int8Array): Int8Array | null => {
    if (out) return null;
    const r = propagate(puzzle, grid, budget - work);
    work += r.work;
    if (work > budget) {
      out = true;
      return null;
    }
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return grid;
    const pr = probe(puzzle, grid, budget - work);
    work += pr.work;
    if (work > budget) {
      out = true;
      return null;
    }
    if (pr.status === 'contradiction') return null;
    if (pr.status === 'solved') return grid;
    const br = pickBranchLine(puzzle, grid);
    if (!br) return null;
    if (br.count <= LINE_BRANCH_MAX) {
      for (const p of br.placements) {
        const g = grid.slice();
        if (br.isRow) for (let x = 0; x < W; x++) g[br.idx * W + x] = p[x]!;
        else for (let y = 0; y < H; y++) g[y * W + br.idx] = p[y]!;
        const res = visit(g);
        if (res) return res;
        if (out) return null;
      }
      return null;
    }
    // Every line has many placements: branch on one cell of the
    // most-constrained line (binary, complete).
    let cell = -1;
    if (br.isRow) {
      for (let x = 0; x < W; x++) if (grid[br.idx * W + x] === UNKNOWN) { cell = br.idx * W + x; break; }
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + br.idx] === UNKNOWN) { cell = y * W + br.idx; break; }
    }
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const res = visit(g);
      if (res) return res;
      if (out) return null;
    }
    return null;
  };
  const sol = visit(grid0);
  if (sol) return { grid: sol, solved: true, work };
  // Unsolved within budget: answer with the best partial grid we reached
  // (unknown cells written empty). Valid format, earns 0 for this puzzle,
  // but keeps the run inside the wall budget.
  const partial = new Int8Array(W * H);
  const pr = propagate(puzzle, partial, budget);
  work += pr.work;
  return { grid: partial, solved: false, work };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function budgetFor(puzzle: Puzzle): number {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 900) return BUDGET_SMALL;
  if (cells <= 2500) return BUDGET_MEDIUM;
  return BUDGET_LARGE;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let totalWork = 0;
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const budget = Math.min(budgetFor(puzzle), BUDGET_TOTAL - totalWork);
  const { grid, work } = budget > 0 ? solvePuzzle(puzzle, budget) : { grid: new Int8Array(puzzle.width * puzzle.height), work: 0 };
  totalWork += work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
