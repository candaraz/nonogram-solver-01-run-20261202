# Nonogram Solver — make.fun nonogram-solver-01-run-20261202

A general nonogram solver in a single `main.ts` (Node 22, no dependencies).
It answers all 10 instances of a set in one run, writing
`/output/<id>/solution.txt` for each.

## Method

- **Line solving by automaton DP.** Each row/column is solved against its
  clue with a small automaton (state = blocks completed + cells of the
  current block filled). Forward/backward reachability gives, per cell,
  whether it can be filled or empty over all placements consistent with the
  cells already fixed; forced cells are fixed. The same DP counts
  placements (capped) and per-cell fill marginals.
- **Propagation to a fixpoint.** Rows and columns are re-solved
  incrementally (only lines crossing changed cells) until nothing changes.
- **Single-cell probing.** On smaller puzzles, trying each unknown cell
  both ways and propagating: a contradiction forces the other value.
  Rounds repeat until a round fixes nothing.
- **Depth-first search.** When propagation stalls, branch on the most
  constrained lines (fewest remaining placements), trying whole-line
  placements most-likely-first (all placements when few, else the most
  likely few from a beam over the line DP), with propagation after each
  choice and backtracking on contradiction.

Nothing is special-cased to any instance: the scored set is drawn after
the deadline, so the solver is fully general. Deterministic: fixed
iteration order, work-based budgets only, no clock, no randomness, no
network, no environment reads beyond `MAKEFUN_INPUT_DIR` /
`MAKEFUN_OUTPUT_DIR`.

## Practice result (kit scorer)

Score **600,000** — i001–i006 fully solved, i007–i010 answered in valid
format but unsolved (the 60–70 tier is extremely loose: propagation fixes
almost nothing there). Full practice run ~5 s, byte-identical across two
runs. House baseline (line-guess 1.0.0) scores 200,000 on the same set.
