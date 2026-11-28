.PHONY: help setup test figures lint clean
help:  ## list commands
	@grep -E '^[a-z]+:.*##' Makefile | sed 's/:.*##/\t/'
setup:  ## install dependencies
	pip install -r requirements.txt
test:  ## run the reduced-size black-box test suite
	cd notebooks && python -c "import ecg_tests as T; T.run_blackbox(scale=0.05)"
figures:  ## rebuild README figures from results/*.csv
	python scripts/make_figures.py
lint:  ## style check (needs ruff)
	ruff check scripts notebooks/ecglib.py
clean:  ## remove caches
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
