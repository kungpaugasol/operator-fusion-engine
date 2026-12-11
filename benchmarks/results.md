# Benchmark results

Representative numbers for the `filter → map → sum` pipeline: a hand-written row
loop, an eager vectorized version that materializes intermediate arrays, and the
fused engine with both backends (interpreted walk and generated code).

These are illustrative of the *shape*, not a guarantee. Absolute times depend on
the machine and interpreter; rerun the harness to reproduce locally (commands at
the bottom). Each cell is the best of 5 wall-clock runs, in milliseconds.

Environment: CPython 3.12.8, stdlib only, `uv run`.

|       n | row loop | eager vec | fused walk | fused codegen |
| ------: | -------: | --------: | ---------: | ------------: |
|   1,000 |    0.100 |     0.200 |      0.200 |         0.200 |
|  10,000 |    0.900 |     1.400 |      2.000 |         1.300 |
| 100,000 |    9.800 |    15.400 |     19.700 |        12.300 |
| 1,000,000 | 98.600 |   170.800 |    204.300 |       144.100 |

![filter → map → sum at n = 1,000,000](results.svg)

## Throughput at n = 1,000,000

| strategy      |   time |  ns / row | millions rows / s |
| ------------- | -----: | --------: | ----------------: |
| row loop      | 98.6 ms |      98.6 |             10.14 |
| eager vec     | 170.8 ms |    170.8 |              5.86 |
| fused walk    | 204.3 ms |    204.3 |              4.90 |
| fused codegen | 144.1 ms |    144.1 |              6.94 |

## Reading the numbers

- **Fusion beats eager materialization.** Generated code is ~1.19× faster than
  the eager vectorized baseline at 1M rows, because it never allocates the mask,
  the filtered list, or the mapped list — the whole chain is one pass.
- **The honest caveat is the row loop.** In CPython the per-element callable
  dispatch in fusion costs more than the memory it saves, so a hand-written loop
  still wins outright (~1.46× over codegen). Fusion pays off on *allocation*; raw
  interpreter throughput is where it gives ground back.
- **Codegen > walk.** Compiling the chain to straight-line Python removes the
  per-element `(kind, fn)` dispatch, so codegen beats the interpreted walk at
  every size above the smallest.
- **Small inputs don't pay.** At 1k rows everything is in the noise; the compile
  step plus call overhead dominate. This is exactly why engines avoid compiling
  tiny workloads.

## Compile overhead

Compilation never touches the data, so its cost is flat in `n`. Measured alone
(best of 100):

| strategy | compile time |
| -------- | -----------: |
| walk     |        ~1 µs |
| codegen  |       ~56 µs |

The interpreted walk is nearly free to compile because it only builds a list of
steps. Codegen pays for `compile()` + `exec()` once per graph — negligible at
1M rows, but at `n=1,000` it is roughly **29% of the fused codegen end-to-end
time**. That is the quantified version of the "tiny inputs don't pay" caveat:
compilation is cheap in absolute terms, but not free relative to a tiny scan.

## Reproduce

```sh
uv sync
uv run python scripts/run_bench.py
```

The script prints the same table directly, plus the compile-overhead probe; the
sizes and repeat count live in `scripts/run_bench.py` and `bench/harness.py`.
