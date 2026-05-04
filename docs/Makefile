.PHONY: env html publish live clean help

REPO_ROOT     := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))..
VENV_DIR      := $(REPO_ROOT)/.venv-mkdocs
VENV_PYTHON   := $(VENV_DIR)/bin/python
VENV_MKDOCS   := $(VENV_DIR)/bin/mkdocs

help:
	@echo "make env      — create virtualenv and install requirements"
	@echo "make html     — build HTML site (incremental)"
	@echo "make publish  — build HTML site (strict, fails on warnings)"
	@echo "make live     — live-reload server at http://127.0.0.1:8000"
	@echo "make clean    — remove build artefacts and venv"

env: $(VENV_PYTHON)

$(VENV_PYTHON):
	python3 -m venv $(VENV_DIR)
	$(VENV_PYTHON) -m pip install --quiet --upgrade pip
	$(VENV_PYTHON) -m pip install --quiet -r $(REPO_ROOT)/docs/requirements-mkdocs.txt

html: env
	cd $(REPO_ROOT) && $(VENV_MKDOCS) build

publish: env
	cd $(REPO_ROOT) && $(VENV_MKDOCS) build --strict

live: env
	cd $(REPO_ROOT) && $(VENV_MKDOCS) serve

clean:
	rm -rf $(REPO_ROOT)/site $(VENV_DIR)
