VENV ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
CONFIG ?= configs/toss_basic.yaml

.PHONY: install format lint typecheck test-quick test licenses check demo demo-quick

install:
	test -x $(VENV)/bin/python || python3 -m venv $(VENV)
	$(VENV)/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
	$(VENV)/bin/python -m pre_commit install

format:
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .

lint:
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m ruff check .

typecheck:
	$(PYTHON) -m mypy pfp

test-quick:
	$(PYTHON) -m pytest -m "not render" --no-cov -q

test:
	$(PYTHON) -m pytest

licenses:
	$(PYTHON) -m pytest tests/test_licenses.py --no-cov -q

check: lint typecheck test licenses

demo:
	$(PYTHON) -m pfp.run_demo --config $(CONFIG)

demo-quick:
	$(PYTHON) -m pfp.run_demo --config $(CONFIG) --quick
