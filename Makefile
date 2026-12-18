PYTHON ?= python

.PHONY: install test eval clean

install:
	$(PYTHON) -m pip install -e ".[dev]" --no-build-isolation

test:
	$(PYTHON) -m pytest

# Primary evaluation: real model served by Ollama (OpenAI-compatible endpoint).
# Requires GEE_LLM_BASE_URL, GEE_LLM_API_KEY, GEE_LLM_MODEL. See README.md.
eval:
	$(PYTHON) -m gee.run

clean:
	rm -rf .pytest_cache build dist src/*.egg-info
