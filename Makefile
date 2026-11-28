# Repository-facing checks. Everything runs through `uv`, which resolves the
# environment pinned in uv.lock, so a bare `make check` reproduces what CI and
# the release verification do.

NOTEBOOK := notebooks/target_libraries.ipynb

# BLAST+ is an optional system dependency, needed only to go back to reads:
# process_fastq.py shells out to blastn, and tests/test_end_to_end.py skips its
# seven tests without it. The counts this repository ships, the notebook and
# the other 124 tests never touch it, so install reports on blastn rather than
# requiring it.
BLASTN := blastn

.PHONY: help install blast update-dependencies test lint notebook check build clean

help:  ## Show the available targets
	@grep -hE '^[a-z-]+:.*##' $(MAKEFILE_LIST) \
	  | awk -F':.*## ' '{printf "  %-20s %s\n", $$1, $$2}'

install:  ## Create the environment from uv.lock, and report on BLAST+
	uv sync --frozen
	@$(MAKE) --no-print-directory blast

blast:  ## Report whether optional BLAST+ is on PATH
	@if command -v $(BLASTN) >/dev/null 2>&1; then \
	  echo "BLAST+: $$(command -v $(BLASTN)) -- $$($(BLASTN) -version | head -1)"; \
	else \
	  echo "BLAST+: no $(BLASTN) on PATH, which is fine unless you are"; \
	  echo "  re-processing reads with process_fastq.py. The suite then reports"; \
	  echo "  7 skipped, and everything else is unaffected."; \
	fi

update-dependencies:  ## Re-resolve uv.lock within the pyproject bounds
	uv lock --upgrade
	uv sync --frozen

test:  ## Run the test suite
	uv run --frozen pytest

lint:  ## Check formatting and lint rules
	uv run --frozen ruff check .

notebook:  ## Execute the notebook, without writing its outputs back
	uv run --frozen jupyter nbconvert --to notebook --execute --stdout $(NOTEBOOK) > /dev/null

check: lint test notebook  ## Everything the release is verified with
	@echo "all checks passed"

build:  ## Build the wheel and sdist
	uv build

clean:  ## Remove build and cache artefacts
	rm -rf dist build .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
