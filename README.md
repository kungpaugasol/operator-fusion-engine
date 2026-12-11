# operator-fusion-engine

A reference implementation of why compiled and fused execution beats eager
execution, in under 200 lines of stdlib-only Python with reproducible benchmarks.

Instead of running each step of a pipeline eagerly and materializing a fresh
array between every stage, this engine builds a small graph of `filter` / `map` /
`reduce` nodes and then compiles that graph into a single fused pass over the
data. It ships two baselines to compare against: a hand-written row loop and an
obviously correct eager, allocate everything vectorized version.

I took direct inspiration from TinyGrad: operators are recorded lazily, then
fused into one kernel so intermediate results never hit memory. Seeing it spelled
out end to end makes the payoff and its limits concrete.

## What it does

```python
from array import array

from fusion.column import Col

data = array("d", [1.0, 2.0, 3.0, 4.0, 5.0])
result = Col.from_array(data).filter(lambda x: x > 2).map(lambda x: x * 10).sum()
# 120.0 — computed in one pass, no intermediate arrays
```

Every `Col` method only appends a node. Nothing executes until the terminal
`sum()`, which compiles the whole chain and runs it once.

## Benchmarks

`scripts/run_bench.py` compares four strategies on the same filter → map → sum
pipeline: a row-wise loop, an eager vectorized version that materializes
intermediate arrays, and the fused engine with either backend (interpreted walk
or generated code).

```sh
uv sync
uv run python scripts/run_bench.py
```

Full numbers, per-row throughput, and a chart live in
[`benchmarks/results.md`](benchmarks/results.md).

Sample run (best of 5, seconds — absolute values are machine-dependent; the
relative ordering is the point):

|       n |     row |     vec |    walk | codegen |
| ------: | ------: | ------: | ------: | ------: |
|    1000 |  0.0001 |  0.0002 |  0.0002 |  0.0002 |
|   10000 |  0.0009 |  0.0014 |  0.0020 |  0.0013 |
|  100000 |  0.0098 |  0.0154 |  0.0197 |  0.0123 |
| 1000000 |  0.0986 |  0.1708 |  0.2043 |  0.1441 |

Fusion beats the eager vectorized baseline because it never materializes the
mask, the filtered list, or the mapped list. When that stops paying off is the
subject of the next section.

## Trade-offs

Fusion is not free, and this implementation makes the costs easy to see:

- **Tiny inputs.** Compile time and call overhead dominate below roughly 10k
  rows; a plain loop is simpler and just as fast. Codegen compilation alone
  costs ~56 µs, which is ~29% of the fused end-to-end time at 1k rows — measured
  in `benchmarks/results.md`, not just asserted.
- **The row loop still wins raw throughput.** In CPython, per-element callable
  dispatch costs more than the memory fusion saves. At 1M rows the hand-written
  loop is ~1.46× faster than generated code. Fusion buys *allocation*, not
  interpreter speed.
- **The interpreted backend can lose outright.** The walk backend's per-element
  `(kind, fn)` dispatch makes it slower than eager vectorization at 1M rows
  (204 ms vs 171 ms) — the compile step has to earn its keep.
- **Straight-line chains only.** No joins, grouping, multi-column ops, dtypes, or
  parallelism here. Each adds compile-time complexity a toy engine doesn't model.
- **Amortization.** A fused kernel pays off only when it runs many times or over
  large data; compiling once for a one-shot tiny query is wasted work.
- **Real speedups need native kernels.** Push the fused loop into NumPy/Polars
  (SIMD, no Python callable per element) and the gap to a Python row loop flips
  decisively. That part is deliberately left out of this stdlib-only version.

## Design

- `fusion/ops.py` — the graph vocabulary. Pure data, zero logic.
- `fusion/column.py` — the lazy user-facing `Col`; every method builds a node.
- `fusion/compiler.py` — `compile_graph()`, the compile seam. Two backends:
  an interpreted walk (easy to debug) and generated Python source (`codegen.py`)
  that is `exec`'d once and then called with no per-element dispatch.
- `fusion/baseline.py` — two obviously-correct implementations used as oracles.
- `bench/` — data generation and the timing harness.

The graph must terminate in a `ReduceOp`; `ReduceOp` may only appear as the
terminal op.

## Tests

```sh
uv run pytest
```

The suite checks that the baseline, the eager vectorized, and the fused engine
all agree, plus edge cases (empty-after-filter, map-before-filter) and that the
walk and codegen backends produce identical results.
