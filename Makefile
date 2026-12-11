.PHONY: check test bench

check: test
	uv run python -c "import fusion, bench"

test:
	uv run pytest -q

bench:
	uv run python scripts/run_bench.py
