# The checks of the files of JuliaPackageTools itself, which run before each commit of the tools. `make ci` formats the
# files, then checks them. `fetch_tools.sh` doesn't copy this file into the packages.

# The Python checkers follow `PYTHON_RULES.md`. They and shellcheck come from this conda environment.
PYTHON_TOOLS ?= $(HOME)/anaconda3/envs/py3.11/bin

MAX_LINE_LENGTH = 120

JL_FILES = $(shell git ls-files '*.jl')
PY_FILES = $(shell git ls-files '*.py')
SH_FILES = $(shell git ls-files '*.sh')

TODO = todo
TODO_X = $(TODO)x

.PHONY: ci
ci: format check

.PHONY: check
check: ascii width flake8 mypy pylint shellcheck $(TODO_X)

# In a full build (`ci`, which is also the default goal), the formatter rewrites the files first. The checks then run in
# parallel (`make -k -j`). A check run by itself is not affected.
ifeq ($(if $(MAKECMDGOALS),$(filter ci,$(MAKECMDGOALS)),ci),ci)
ascii width flake8 mypy pylint shellcheck $(TODO_X): | format
endif

.PHONY: format
format:
	julia --project=format_env -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
	python3 reflow.py $(JL_FILES)
	julia --project=format_env --color=no format.jl
	$(PYTHON_TOOLS)/isort --line-length $(MAX_LINE_LENGTH) --force-single-line-imports $(PY_FILES)
	$(PYTHON_TOOLS)/black --line-length $(MAX_LINE_LENGTH) --target-version py311 $(PY_FILES)

# Every tracked text file, in any language.
.PHONY: ascii
ascii:
	git grep -I --name-only -e '' | python3 ascii.py

# Every tracked text file fits the line width. A Julia file may have a longer line which `reflow.py` allows.
.PHONY: width
width:
	python3 reflow.py --check $(JL_FILES)
	@if git grep -I -n -E '^.{$(MAX_LINE_LENGTH)}.' -- ':(exclude)*.jl'; then false; fi

.PHONY: flake8
flake8:
	$(PYTHON_TOOLS)/flake8 --max-line-length $(MAX_LINE_LENGTH) --ignore F401,E402,F403,W503,E704,E722,E501 $(PY_FILES)

.PHONY: mypy
mypy:
	$(PYTHON_TOOLS)/mypy $(PY_FILES)

.PHONY: pylint
pylint:
	$(PYTHON_TOOLS)/pylint --good-names=X --disable=fixme,protected-access,wrong-import-position,no-name-in-module,\
	too-many-arguments,too-many-locals,too-many-public-methods,too-few-public-methods,bare-except,line-too-long \
	$(PY_FILES)

.PHONY: shellcheck
shellcheck:
	$(PYTHON_TOOLS)/shellcheck $(SH_FILES)

.PHONY: $(TODO_X)
$(TODO_X):
	@if git grep -i -n $(TODO_X); then false; fi
