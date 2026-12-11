import time
from array import array
from fusion.column import Col
from fusion.baseline import row_wise, eager_vectorized
from .datagen import make_column

__all__ = ["time_it", "time_compile", "run"]


def time_it(fn, *args, repeats=5):
    best = float('inf')
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - start)
    return best


def time_compile(node, strategy, repeats=100):
    """Best-of-N cost of compiling a graph, independent of data size."""
    from fusion.compiler import compile_graph
    best = float('inf')
    for _ in range(repeats):
        start = time.perf_counter()
        compile_graph(node, strategy=strategy)
        best = min(best, time.perf_counter() - start)
    return best


def _add(a, b):
    return a + b


def _build_graph(data, predicate, mapfn):
    from fusion import ops
    src = ops.SourceOp(data)
    filt = ops.FilterOp(src, predicate)
    mapped = ops.MapOp(filt, mapfn)
    return ops.ReduceOp(mapped, _add, 0.0)


def run(sizes):
    predicate = lambda x: x > 500
    mapfn = lambda x: x * 2

    print(f"{'n':>10}  {'row':>10}  {'vec':>10}  {'walk':>10}  {'codegen':>10}")
    for n in sizes:
        data = make_column(n)

        t_row = time_it(row_wise, data, predicate, mapfn)
        t_vec = time_it(eager_vectorized, data, predicate, mapfn)
        t_walk = time_it(_run_strategy, data, predicate, mapfn, "walk")
        t_gen = time_it(_run_strategy, data, predicate, mapfn, "codegen")

        print(f"{n:>10}  {t_row:>10.4f}  {t_vec:>10.4f}  {t_walk:>10.4f}  {t_gen:>10.4f}")

    # Compilation does not touch the data, so its cost is flat across sizes.
    # Report it so the tiny-input overhead is measured, not just asserted.
    probe = make_column(10)
    print()
    print("compile overhead (best of 100, independent of n)")
    print(f"{'strategy':>10}  {'microseconds':>12}")
    for strategy in ("walk", "codegen"):
        t = time_compile(_build_graph(probe, predicate, mapfn), strategy)
        print(f"{strategy:>10}  {t * 1e6:>12.1f}")

    t_compile_1k = time_compile(_build_graph(make_column(1_000), predicate, mapfn), "codegen")
    t_codegen_1k = time_it(_run_strategy, make_column(1_000), predicate, mapfn, "codegen")
    share = 100.0 * t_compile_1k / t_codegen_1k
    print(f"\ncodegen at n=1,000: compile is ~{share:.0f}% of end-to-end time")


def _run_strategy(data, predicate, mapfn, strategy):
    from fusion.compiler import compile_graph
    return compile_graph(_build_graph(data, predicate, mapfn), strategy=strategy)()
