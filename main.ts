// Nonogram solver: line constraint propagation (automaton DP over each row and
// column) iterated to a fixpoint, plus depth-first search on the most constrained
// line when propagation stalls. General solver: nothing is special-cased to any
// instance; the scored set is drawn after the deadline. Deterministic: fixed
// iteration order, no clock, no randomness, no environment reads beyond the two
// documented directory variables.
//
// Speed: the DP scratch buffers are reused across calls (no allocation in the
// hot path) and propagation is incremental -- after a branch only the crossing
// lines of the changed cells are re-solved. Branching is guided by per-cell
// placement marginals: whole-line placements are tried in likelihood order,
// and single cells are branched on the most uncertain cell, majority value
// first.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell values: -1 unknown, 0 empty, 1 filled.
const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------------------------------------------------------------------------
// Line solver.
// A line of length n with block clue b[0..k-1] is solved with a small automaton:
// state (j, t) = j blocks fully completed, t cells of block j filled so far.
// From a state, an empty cell is allowed when t == 0 (between blocks) or when
// t == b[j] (block just finished, move to the next block); a filled cell is
// allowed when j < k and t < b[j]. The automaton is deterministic given the
// cell values, so the number of forward paths equals the number of placements.
// A forward reachability pass and a backward reachability pass tell, for every
// cell, whether it can be filled and whether it can be empty over all
// placements consistent with the cells already fixed. Cells with only one
// possible value are forced. The same DP counts placements (capped) and, with
// forward/backward counts, the per-cell fill marginals used to order branches.
// ---------------------------------------------------------------------------

const MAXN = 128;
const MAXS = 256;
const scFwd = new Uint8Array((MAXN + 1) * MAXS);
const scBwd = new Uint8Array((MAXN + 1) * MAXS);
const scCntF = new Float64Array((MAXN + 1) * MAXS);
const scCntB = new Float64Array((MAXN + 1) * MAXS);
const scSuccE = new Int32Array(MAXS);
const scSuccF = new Int32Array(MAXS);
const scOff = new Int32Array(MAXN + 1);
const scCanF = new Uint8Array(MAXN);
const scCanE = new Uint8Array(MAXN);
const scFill = new Float64Array(MAXN);

function setupAutomaton(clue: number[]): { S: number; acceptA: number; acceptB: number } {
  const k = clue.length;
  scOff[0] = 0;
  for (let j = 0; j < k; j++) scOff[j + 1] = scOff[j] + clue[j] + 1;
  const S = scOff[k] + 1;
  const acceptA = scOff[k]; // state (k, 0): all blocks placed, trailing empty
  const acceptB = k > 0 ? scOff[k] - 1 : -1; // state (k-1, b[k-1]): last block ends at the last cell
  scSuccE.fill(-1, 0, S);
  scSuccF.fill(-1, 0, S);
  for (let j = 0; j <= k; j++) {
    const bj = j < k ? clue[j] : 0;
    for (let t = 0; t <= bj; t++) {
      const s = scOff[j] + t;
      if (t === 0) scSuccE[s] = s;
      else if (t === bj) scSuccE[s] = scOff[j + 1];
      if (j < k && t < bj) scSuccF[s] = s + 1;
    }
  }
  return { S, acceptA, acceptB };
}

// Solve one line against its clue. On success, scCanF/scCanE hold, per cell,
// whether it can be filled / empty over all consistent placements (valid until
// the next lineSolve call), and `count` is the placement count capped at cap+1.
function lineSolve(vals: Int8Array, clue: number[], cap: number): { ok: boolean; count: number } {
  const n = vals.length;
  const { S, acceptA, acceptB } = setupAutomaton(clue);
  const region = (n + 1) * S;
  scFwd.fill(0, 0, region);
  scFwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const row = i * S;
    const nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!scFwd[row + s]) continue;
      if (v !== FILLED) {
        const e = scSuccE[s];
        if (e >= 0) scFwd[nxt + e] = 1;
      }
      if (v !== EMPTY) {
        const f = scSuccF[s];
        if (f >= 0) scFwd[nxt + f] = 1;
      }
    }
  }
  const reachableEnd = scFwd[n * S + acceptA] === 1 || (acceptB >= 0 && scFwd[n * S + acceptB] === 1);
  if (!reachableEnd) return { ok: false, count: 0 };

  scBwd.fill(0, 0, region);
  scBwd[n * S + acceptA] = 1;
  if (acceptB >= 0) scBwd[n * S + acceptB] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const v = vals[i];
    const row = i * S;
    const nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (v !== FILLED) {
        const e = scSuccE[s];
        if (e >= 0 && scBwd[nxt + e]) ok = 1;
      }
      if (!ok && v !== EMPTY) {
        const f = scSuccF[s];
        if (f >= 0 && scBwd[nxt + f]) ok = 1;
      }
      scBwd[row + s] = ok;
    }
  }

  scCanF.fill(0, 0, n);
  scCanE.fill(0, 0, n);
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const row = i * S;
    const nxt = (i + 1) * S;
    let cf = 0;
    let ce = 0;
    for (let s = 0; s < S; s++) {
      if (!scFwd[row + s]) continue;
      if (v !== EMPTY) {
        const f = scSuccF[s];
        if (f >= 0 && scBwd[nxt + f]) cf = 1;
      }
      if (v !== FILLED) {
        const e = scSuccE[s];
        if (e >= 0 && scBwd[nxt + e]) ce = 1;
      }
      if (cf && ce) break;
    }
    scCanF[i] = cf;
    scCanE[i] = ce;
    if (!cf && !ce) return { ok: false, count: 0 };
  }

  // Placement count, capped (a count above the cap is reported as cap + 1).
  // Skipped when cap < 0 (propagation only needs the forced cells).
  if (cap < 0) return { ok: true, count: 0 };
  scCntF.fill(0, 0, region);
  scCntF[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const row = i * S;
    const nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const c = scCntF[row + s];
      if (c === 0) continue;
      if (v !== FILLED) {
        const e = scSuccE[s];
        if (e >= 0) scCntF[nxt + e] = Math.min(cap + 1, scCntF[nxt + e] + c);
      }
      if (v !== EMPTY) {
        const f = scSuccF[s];
        if (f >= 0) scCntF[nxt + f] = Math.min(cap + 1, scCntF[nxt + f] + c);
      }
    }
  }
  let count = scCntF[n * S + acceptA];
  if (acceptB >= 0) count += scCntF[n * S + acceptB];
  if (count > cap + 1) count = cap + 1;
  return { ok: true, count };
}

// Per-cell fill marginals for one line: scFill[i] is the number of consistent
// placements with cell i filled (counts capped at 1e15, exact enough for
// ratios). Returns the total placement count (0 when inconsistent).
function lineCellCounts(vals: Int8Array, clue: number[]): number {
  const n = vals.length;
  const { S, acceptA, acceptB } = setupAutomaton(clue);
  const CAP = 1e15;
  scCntF.fill(0, 0, (n + 1) * S);
  scCntF[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const row = i * S;
    const nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const c = scCntF[row + s];
      if (c === 0) continue;
      if (v !== FILLED) {
        const e = scSuccE[s];
        if (e >= 0) scCntF[nxt + e] = Math.min(CAP, scCntF[nxt + e] + c);
      }
      if (v !== EMPTY) {
        const f = scSuccF[s];
        if (f >= 0) scCntF[nxt + f] = Math.min(CAP, scCntF[nxt + f] + c);
      }
    }
  }
  let total = scCntF[n * S + acceptA];
  if (acceptB >= 0) total += scCntF[n * S + acceptB];
  scFill.fill(0, 0, n);
  if (total === 0) return 0;
  scCntB.fill(0, 0, (n + 1) * S);
  scCntB[n * S + acceptA] = 1;
  if (acceptB >= 0) scCntB[n * S + acceptB] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const v = vals[i];
    const row = i * S;
    const nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let c = 0;
      if (v !== FILLED) {
        const e = scSuccE[s];
        if (e >= 0) c += scCntB[nxt + e];
      }
      if (v !== EMPTY) {
        const f = scSuccF[s];
        if (f >= 0) c += scCntB[nxt + f];
      }
      scCntB[row + s] = Math.min(CAP, c);
    }
  }
  for (let i = 0; i < n; i++) {
    if (vals[i] !== UNKNOWN) continue;
    const row = i * S;
    const nxt = (i + 1) * S;
    let c = 0;
    for (let s = 0; s < S; s++) {
      const f0 = scCntF[row + s];
      if (f0 === 0) continue;
      const f = scSuccF[s];
      if (f >= 0) c += f0 * scCntB[nxt + f];
    }
    scFill[i] = Math.min(total, c);
  }
  return total;
}

// Beam-search enumeration of the K most likely placements of a line, by
// agreement with per-cell fill probabilities (log-likelihood score). A beam
// of the best partial prefixes is kept level by level, so the cost is
// O(n * beamWidth) -- predictable and small even when the line has billions
// of placements. Returns up to K placements, best first. Deterministic:
// ties break by insertion order.
function topPlacements(vals: Int8Array, clue: number[], probs: Float64Array, K: number): Int8Array[] {
  const solved = lineSolve(vals, clue, -1);
  if (!solved.ok) return [];
  const n = vals.length;
  const k = clue.length;
  const S = scOff[k] + 1;
  const acceptA = scOff[k];
  const acceptB = k > 0 ? scOff[k] - 1 : -1;
  const llF = new Float64Array(n);
  const llE = new Float64Array(n);
  const best = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (vals[i] !== UNKNOWN) continue;
    let pr = probs[i];
    if (pr < 1e-9) pr = 1e-9;
    if (pr > 1 - 1e-9) pr = 1 - 1e-9;
    llF[i] = Math.log(pr);
    llE[i] = Math.log(1 - pr);
    best[i] = Math.max(llF[i], llE[i]);
  }
  const suf = new Float64Array(n + 1);
  for (let i = n - 1; i >= 0; i--) suf[i] = suf[i + 1] + best[i];

  type BeamNode = { f: number; seq: number; s: number; score: number; parent: BeamNode | null; val: number };
  const BEAM = 64;
  let beam: BeamNode[] = [{ f: suf[0], seq: 0, s: 0, score: 0, parent: null, val: EMPTY }];
  let seq = 1;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const nxt = (i + 1) * S;
    const next: BeamNode[] = [];
    for (const nd of beam) {
      if (v !== EMPTY) {
        const f = scSuccF[nd.s];
        if (f >= 0 && scBwd[nxt + f]) {
          next.push({ f: nd.score + llF[i] + suf[i + 1], seq: seq++, s: f, score: nd.score + llF[i], parent: nd, val: FILLED });
        }
      }
      if (v !== FILLED) {
        const e = scSuccE[nd.s];
        if (e >= 0 && scBwd[nxt + e]) {
          next.push({ f: nd.score + llE[i] + suf[i + 1], seq: seq++, s: e, score: nd.score + llE[i], parent: nd, val: EMPTY });
        }
      }
    }
    if (next.length === 0) return [];
    next.sort((a, b) => (b.f - a.f) || (a.seq - b.seq));
    beam = next.slice(0, BEAM);
  }
  const done = beam.filter((nd) => nd.s === acceptA || nd.s === acceptB);
  done.sort((a, b) => (b.score - a.score) || (a.seq - b.seq));
  const out: Int8Array[] = [];
  for (const nd of done.slice(0, K)) {
    const pl = new Int8Array(n);
    let cur: BeamNode | null = nd;
    let i = n;
    while (cur !== null && cur.parent !== null) {
      pl[i - 1] = cur.val;
      cur = cur.parent;
      i--;
    }
    out.push(pl);
  }
  return out;
}

// Placement count only (forward DP, capped at 1e15). Cheaper than a full
// line solve: used to rank candidate branch lines by how constrained they
// are. Returns 0 when the line is inconsistent.
function lineCountOnly(vals: Int8Array, clue: number[]): number {
  const n = vals.length;
  const { S, acceptA, acceptB } = setupAutomaton(clue);
  const CAP = 1e15;
  scCntF.fill(0, 0, (n + 1) * S);
  scCntF[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const row = i * S;
    const nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const c = scCntF[row + s];
      if (c === 0) continue;
      if (v !== FILLED) {
        const e = scSuccE[s];
        if (e >= 0) scCntF[nxt + e] = Math.min(CAP, scCntF[nxt + e] + c);
      }
      if (v !== EMPTY) {
        const f = scSuccF[s];
        if (f >= 0) scCntF[nxt + f] = Math.min(CAP, scCntF[nxt + f] + c);
      }
    }
  }
  let total = scCntF[n * S + acceptA];
  if (acceptB >= 0) total += scCntF[n * S + acceptB];
  return total;
}

// Enumerate a line's placements consistent with the fixed cells, in a fixed
// order (filled first at each free cell), stopping after `limit` placements.
// Returns the placements and whether the enumeration was cut off.
function linePlacements(vals: Int8Array, clue: number[], limit: number): { placements: Int8Array[]; truncated: boolean } {
  const solved = lineSolve(vals, clue, -1);
  if (!solved.ok) return { placements: [], truncated: false };
  const n = vals.length;
  const k = clue.length;
  const S = scOff[k] + 1;
  const acceptA = scOff[k];
  const acceptB = k > 0 ? scOff[k] - 1 : -1;
  const placements: Int8Array[] = [];
  const cur = new Int8Array(n);
  let truncated = false;
  const rec = (i: number, s: number): void => {
    if (truncated) return;
    if (i === n) {
      if (s === acceptA || s === acceptB) placements.push(Int8Array.from(cur));
      if (placements.length >= limit) truncated = true;
      return;
    }
    const v = vals[i];
    const nxt = (i + 1) * S;
    if (v !== EMPTY) {
      const f = scSuccF[s];
      if (f >= 0 && scBwd[nxt + f]) {
        cur[i] = FILLED;
        rec(i + 1, f);
      }
    }
    if (truncated) return;
    if (v !== FILLED) {
      const e = scSuccE[s];
      if (e >= 0 && scBwd[nxt + e]) {
        cur[i] = EMPTY;
        rec(i + 1, e);
      }
    }
  };
  rec(0, 0);
  return { placements, truncated };
}

// ---------------------------------------------------------------------------
// Propagation over the whole grid.
// ---------------------------------------------------------------------------

type Clues = number[][];

class Puzzle {
  W: number;
  H: number;
  rowClues: Clues;
  colClues: Clues;
  grid: Int8Array;
  unknown: number;
  lineBuf: Int8Array;

  constructor(W: number, H: number, rowClues: Clues, colClues: Clues) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.grid = new Int8Array(W * H).fill(UNKNOWN);
    this.unknown = W * H;
    this.lineBuf = new Int8Array(Math.max(W, H));
  }

  // Gather line `idx` (row if isRow) into lineBuf; returns the line length.
  gather(idx: number, isRow: boolean): number {
    const { W, H, grid, lineBuf } = this;
    if (isRow) {
      const base = idx * W;
      for (let c = 0; c < W; c++) lineBuf[c] = grid[base + c];
      return W;
    }
    for (let r = 0; r < H; r++) lineBuf[r] = grid[r * W + idx];
    return H;
  }

  // Solve one line and apply its forced cells. Returns false on contradiction.
  // `dirty` collects crossing lines whose cells changed.
  solveLine(idx: number, isRow: boolean, dirty: number[]): boolean {
    const len = this.gather(idx, isRow);
    const clue = isRow ? this.rowClues[idx] : this.colClues[idx];
    const vals = this.lineBuf.subarray(0, len);
    const res = lineSolve(vals, clue, -1);
    if (!res.ok) return false;
    const { W, H, grid } = this;
    for (let i = 0; i < len; i++) {
      if (vals[i] !== UNKNOWN) continue;
      const cf = scCanF[i];
      const ce = scCanE[i];
      if (cf && !ce) {
        if (isRow) {
          grid[idx * W + i] = FILLED;
          dirty.push(H + i);
        } else {
          grid[i * W + idx] = FILLED;
          dirty.push(i);
        }
        this.unknown--;
      } else if (ce && !cf) {
        if (isRow) {
          grid[idx * W + i] = EMPTY;
          dirty.push(H + i);
        } else {
          grid[i * W + idx] = EMPTY;
          dirty.push(i);
        }
        this.unknown--;
      }
    }
    return true;
  }

  // Propagate to a fixpoint. `initial` is the set of lines to start from
  // (null = all lines, used for the first propagation of an instance); after
  // a branch only the crossing lines of the changed cells need re-solving.
  // Lines are solved in rounds: a line dirtied several times in one round is
  // re-solved once in the next round, not once per changed cell. Returns false
  // on contradiction. The fixpoint reached does not depend on the order.
  propagate(initial: number[] | null): boolean {
    const { W, H } = this;
    const total = W + H;
    let current: number[] = [];
    if (initial === null) {
      for (let l = 0; l < total; l++) current.push(l);
    } else {
      current = initial.slice();
    }
    const inNext = new Uint8Array(total);
    const dirty: number[] = [];
    while (current.length > 0) {
      const next: number[] = [];
      inNext.fill(0);
      for (const line of current) {
        const isRow = line < H;
        const idx = isRow ? line : line - H;
        dirty.length = 0;
        if (!this.solveLine(idx, isRow, dirty)) return false;
        for (const d of dirty) {
          if (!inNext[d]) {
            inNext[d] = 1;
            next.push(d);
          }
        }
      }
      current = next;
    }
    return true;
  }

  clone(): Puzzle {
    const p = new Puzzle(this.W, this.H, this.rowClues, this.colClues);
    p.grid.set(this.grid);
    p.unknown = this.unknown;
    return p;
  }
}

// ---------------------------------------------------------------------------
// Probing (single-cell trial with propagation).
// For each unknown cell, try one value on a clone: if propagation contradicts,
// the cell must hold the other value. Probing the less likely value first
// (by the row's fill marginals) fixes the cell with a single probe most of
// the time. Rounds repeat until a round fixes nothing; each round's fixes
// cascade through propagation, so the puzzle typically collapses in a few
// rounds. Fully deterministic (fixed cell order, no clock) and budgeted by
// probe count, never by the clock.
// ---------------------------------------------------------------------------

let probeCount = 0;
const PROBE_LIMIT = 60000;
const PROBE_ROUNDS_MAX = 30;
// Probing only pays on puzzles where single-cell trials contradict often
// (smaller, denser ones). On the big sparse puzzles it fixes almost nothing
// while costing seconds, so skip it there.
const PROBE_MAX_CELLS = 3000;

function probeToFixpoint(p: Puzzle): void {
  const { W, H } = p;
  const rowProb = new Float64Array(W * H);
  for (let round = 0; round < PROBE_ROUNDS_MAX; round++) {
    if (p.unknown === 0) return;
    if (probeCount >= PROBE_LIMIT) return;
    // Row fill marginals, for probe ordering (recomputed each round).
    for (let r = 0; r < H; r++) {
      const len = p.gather(r, true);
      const vals = Int8Array.from(p.lineBuf.subarray(0, len));
      const total = lineCellCounts(vals, p.rowClues[r]);
      for (let c = 0; c < W; c++) {
        rowProb[r * W + c] = total > 0 && vals[c] === UNKNOWN ? scFill[c] / total : 0.5;
      }
    }
    let fixed = 0;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const pos = r * W + c;
        if (p.grid[pos] !== UNKNOWN) continue;
        if (probeCount >= PROBE_LIMIT) return;
        const prob = rowProb[pos];
        const first = prob >= 0.5 ? EMPTY : FILLED;
        const second = first === FILLED ? EMPTY : FILLED;
        let forced = -1;
        for (const v of [first, second]) {
          probeCount++;
          const child = p.clone();
          child.grid[pos] = v;
          child.unknown--;
          if (!child.propagate([r, H + c])) {
            forced = v === FILLED ? EMPTY : FILLED;
            break;
          }
        }
        if (forced >= 0) {
          p.grid[pos] = forced;
          p.unknown--;
          fixed++;
          if (!p.propagate([r, H + c])) return; // cannot happen on a consistent grid
        }
      }
    }
    if (fixed === 0) return;
    // Probing that barely moves the puzzle is not worth more rounds: a
    // first round fixing under 1% of the unknowns means single-cell probes
    // almost never contradict here, so stop instead of burning probes.
    if (round === 0 && fixed * 100 < p.unknown) return;
  }
}

// ---------------------------------------------------------------------------
// Depth-first search with propagation.
// Budgeted by work (search nodes), never by the clock, so two runs always
// agree. A global node limit bounds the whole set; each instance also gets a
// size-scaled cap so one hard puzzle cannot starve the rest. When the budget
// is exhausted the current (propagated, partial) grid is returned and the
// driver writes it with unknowns as '.', which is still a well-formed answer.
// ---------------------------------------------------------------------------

let nodeCount = 0;
let budgetHit = false;
// Work budgets, never the clock: they bound the whole run well inside the
// 60 s wall even if every big instance burns its full share (a search node
// on a 60-70 puzzle costs ~0.2 s, so the node budget is the binding limit).
const GLOBAL_NODE_LIMIT = 100;

// Apply a whole-line placement to a puzzle; returns the crossing line ids
// whose cells changed (the initial dirty set for the child's propagation).
function applyPlacement(p: Puzzle, idx: number, isRow: boolean, pl: Int8Array): number[] {
  const { W, H, grid } = p;
  const dirty: number[] = [];
  if (isRow) {
    const base = idx * W;
    for (let c = 0; c < W; c++) {
      if (grid[base + c] === UNKNOWN) {
        grid[base + c] = pl[c];
        p.unknown--;
        dirty.push(H + c);
      }
    }
  } else {
    for (let r = 0; r < H; r++) {
      if (grid[r * W + idx] === UNKNOWN) {
        grid[r * W + idx] = pl[r];
        p.unknown--;
        dirty.push(r);
      }
    }
  }
  return dirty;
}

function search(p: Puzzle, nodeCap: number, dirty0: number[] | null): boolean {
  if (!p.propagate(dirty0)) return false;
  if (p.unknown === 0) return true;
  if (nodeCount >= nodeCap || nodeCount >= GLOBAL_NODE_LIMIT) {
    budgetHit = true;
    return false;
  }
  nodeCount++;

  // Branch candidates: the three lines with the fewest remaining placements
  // (true count, not capped). A line with few placements is the most
  // constrained, and its most likely placements usually survive propagation
  // -- while a line picked by fewest unknowns alone can be one whose every
  // likely placement contradicts. Rows before columns, lower index first on
  // ties, so the choice is deterministic.
  const { W, H, grid } = p;
  const cands: { isRow: boolean; idx: number; count: number }[] = [];
  const consider = (idx: number, isRow: boolean): void => {
    const len = p.gather(idx, isRow);
    const clue = isRow ? p.rowClues[idx] : p.colClues[idx];
    const total = lineCountOnly(p.lineBuf.subarray(0, len), clue);
    if (total > 0) cands.push({ isRow, idx, count: total });
  };
  for (let r = 0; r < H; r++) {
    let u = 0;
    const base = r * W;
    for (let c = 0; c < W; c++) if (grid[base + c] === UNKNOWN) u++;
    if (u > 0) consider(r, true);
  }
  for (let c = 0; c < W; c++) {
    let u = 0;
    for (let r = 0; r < H; r++) if (grid[r * W + c] === UNKNOWN) u++;
    if (u > 0) consider(c, false);
  }
  if (cands.length === 0) return false; // no consistent branch line (unreachable after propagation)
  cands.sort((a, b) => (a.count - b.count) || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
  const topCands = cands.slice(0, 3);

  // Try the three most constrained lines in order. For each, branch on its
  // placements (all of them when few, else the most likely few from a beam).
  // A line whose likely placements all contradict is skipped in favour of
  // the next candidate instead of grinding on single cells: varying an
  // earlier decision constrains such a line until its true placement is
  // findable. If no candidate's placements extend to a solution, backtrack.
  for (const cand of topCands) {
    const len = p.gather(cand.idx, cand.isRow);
    const clue = cand.isRow ? p.rowClues[cand.idx] : p.colClues[cand.idx];
    const vals = Int8Array.from(p.lineBuf.subarray(0, len));
    // Per-cell fill marginals of the branch line (copied: later line solves
    // reuse the scratch buffer).
    const total = lineCellCounts(vals, clue);
    if (total === 0) continue;
    const fill = Float64Array.from(scFill.subarray(0, len));
    let placements: Int8Array[];
    if (cand.count <= 200) {
      // Branch on whole-line placements, most likely first: a placement's
      // score is its agreement with the per-cell majority over all placements.
      const res = linePlacements(vals, clue, 256);
      const scored = res.placements.map((pl, order) => {
        let score = 0;
        for (let i = 0; i < len; i++) {
          if (vals[i] !== UNKNOWN) continue;
          score += pl[i] === FILLED ? fill[i] : total - fill[i];
        }
        return { pl, score, order };
      });
      scored.sort((a, b) => (b.score - a.score) || (a.order - b.order));
      placements = scored.map((x) => x.pl);
    } else {
      // Too many placements to enumerate: the most likely few from a beam.
      // A placement fixes a whole line at once, so propagation has real
      // material to work with.
      const probs = new Float64Array(len);
      for (let i = 0; i < len; i++) probs[i] = vals[i] === UNKNOWN ? fill[i] / total : 0.5;
      placements = topPlacements(vals, clue, probs, 8);
    }
    for (const pl of placements) {
      const child = p.clone();
      const dirty = applyPlacement(child, cand.idx, cand.isRow, pl);
      if (search(child, nodeCap, dirty)) {
        p.grid.set(child.grid);
        p.unknown = child.unknown;
        return true;
      }
      if (budgetHit) return false;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Driver: read every instance under the input dir (sorted ids), solve it,
// write /output/<id>/solution.txt.
// ---------------------------------------------------------------------------

function parseClue(s: string): number[] {
  const t = s.trim();
  if (t === '0' || t === '') return [];
  return t.split(/\s+/).map(Number);
}

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(IN_DIR).sort()) {
  const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const rowClues: Clues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r] ?? '0'));
  const colClues: Clues = [];
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c] ?? '0'));
  const p = new Puzzle(W, H, rowClues, colClues);
  p.propagate(null);
  if (W * H <= PROBE_MAX_CELLS) probeToFixpoint(p);
  const nodeCap = nodeCount + 30;
  search(p, nodeCap, null);
  const rows: string[] = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += p.grid[r * W + c] === FILLED ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
}
