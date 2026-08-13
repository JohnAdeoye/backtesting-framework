VENV := .venv
BIN  := $(VENV)/bin

.PHONY: help install test lint fmt demo clean

help:
	@echo "make install   editable install with dev extras"
	@echo "make test      pytest"
	@echo "make lint      ruff + mypy"
	@echo "make demo      the cost-sensitivity table from the README"

$(VENV):
	python3 -m venv $(VENV)

install: $(VENV)
	$(BIN)/pip install -q --upgrade pip
	$(BIN)/pip install -q -e ".[data,dev]"

test:
	$(BIN)/pytest -q

lint:
	$(BIN)/ruff check src tests
	$(BIN)/mypy src --ignore-missing-imports

fmt:
	$(BIN)/ruff format src tests

demo:
	$(BIN)/backtest costs reversion --days 1500 --assets 3 \
		--mean-reversion 0.25 --seed 14 --lookback 5 --entry-z 0.5

clean:
	rm -rf $(VENV) .pytest_cache .mypy_cache .ruff_cache *.egg-info
	find . -name __pycache__ -type d -exec rm -rf {} +
