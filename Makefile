.PHONY: install build-index demo test clean

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -r requirements.txt

build-index:
	$(PYTHON) scripts/build_index.py

demo:
	$(PYTHON) scripts/run_demo.py

demo-no-hyde:
	$(PYTHON) scripts/run_demo.py --no-hyde

test:
	$(PYTHON) -m pytest -v

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf *.faiss *.index .cache/
