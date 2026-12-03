# Run from repository root inside the project venv.
PY ?= .venv/bin/python

.PHONY: setup test test-fast lint typecheck probe report

setup:
	/opt/homebrew/bin/python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[data,rl,baselines,dev]"
	$(PY) -m pip install "lightgbm>=4.5" || echo "lightgbm optional install skipped; HistGradientBoosting fallback active"
	$(PY) -m pip freeze --exclude-editable > requirements-lock.txt

test:
	$(PY) -m pytest -m "not live"

test-fast:
	$(PY) -m pytest -m "not live and not slow"

lint:
	$(PY) -m ruff check src tests

typecheck:
	$(PY) -m mypy src

probe:
	$(PY) -m finrl.probe

report:
	$(PY) -m finrl.cli report
