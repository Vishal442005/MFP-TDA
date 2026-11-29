VENV ?= $(HOME)/.venvs/mfptda
PYTHON := $(VENV)/bin/python
PYTEST := PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(VENV)/bin/pytest
RUFF := $(VENV)/bin/ruff

.PHONY: help lint test math-pdf paper pilot clean

help:
	@echo "MFP-TDA Makefile targets:"
	@echo "  make lint      - Run ruff linter across package and tests"
	@echo "  make test      - Run pytest unit test suite"
	@echo "  make math-pdf  - Compile docs/math_spec.tex to PDF"
	@echo "  make paper     - Compile paper/main.tex with BibTeX"
	@echo "  make pilot     - Run BreastMNIST + PathMNIST pilot benchmark"

lint:
	$(RUFF) check mfptda baselines experiments visualization tests

test:
	$(PYTEST)

math-pdf:
	cd docs && pdflatex -interaction=nonstopmode math_spec.tex && pdflatex -interaction=nonstopmode math_spec.tex

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

pilot:
	$(PYTHON) -m experiments.run_pilot --config configs/default.yaml

clean:
	rm -f docs/*.aux docs/*.log docs/*.out paper/*.aux paper/*.log paper/*.out paper/*.bbl paper/*.blg
