SHELL := /bin/bash
CONDA_ACTIVATE = source $$(conda info --base)/etc/profile.d/conda.sh ; conda activate ; conda activate

.PHONY: conda-update
conda-update:
	@$(CONDA_ACTIVATE) base && \
	conda env create -n tf-train --file environment.yml --yes || \
	conda env update -n tf-train --file environment.yml --prune

.PHONY: format-backend
format-backend:
	@echo -e '\n\nFormatting with Black...'
	black --line-length 100 .
	isort tf_train tests

.PHONY: check-format
check-format: black isort

.PHONY: black
black:
	# If you make changes here, also edit .pre-commit-config.yaml to match
	@echo -e '\n\nCheck formatting with Black...'
	black --check --diff .

.PHONY: isort
isort:
	isort tf_train tests --check

.PHONY: flake8
flake8:
	# If you make changes here, also edit .pre-commit-config.yaml to match
	@echo -e '\n\nFlake8 linting...'
	flake8 tf_train
	flake8 tests

.PHONY: mypy
mypy:
	mypy --config-file mypy.ini --incremental ./

.PHONY: check-unmerged-symbols
check-unmerged-symbols:
	@echo -e '\nCheck for "breakpoint()" or "import pdb" left on Python code'
	@! grep --color -nrE '(breakpoint\(\)|import pdb)' tf_train tests

.PHONY: lint-backend
lint-backend: \
	check-unmerged-symbols \
	black \
	flake8 \
	mypy \
	isort

.PHONY: lint
lint: lint-backend

.PHONY: test-backend
test-backend:
	pytest -n auto --durations=25 $(TESTS)

.PHONY: test
test: test-backend

.PHONY: backend
backend: test-backend lint-backend
