PACKAGE         := pypolar
GITHUB_USER     := scottprahl

PY_VERSION      ?= 3.15
UV              ?= uv
RUN             := $(UV) run --extra dev
RUN_DOCS        := $(UV) run --extra docs
RUN_LITE        := $(UV) run --extra lite
RM              ?= rm -f
RMR             ?= rm -rf

DOCS_DIR        := docs
HTML_DIR        := $(DOCS_DIR)/_build/html
OUT_ROOT        := _site
OUT_DIR         := $(OUT_ROOT)/$(PACKAGE)
STAGE_DIR       := .lite_src
DOIT_DB         := .jupyterlite.doit.db
LITE_CONFIG     := $(PACKAGE)/jupyter_lite_config.json

# --- GitHub Pages deploy config ---
PAGES_BRANCH    := gh-pages
WORKTREE        := .gh-pages
REMOTE          := origin

# --- server config (override on CLI if needed) ---
HOST            := 127.0.0.1
PORT            := 8000

PYTEST_OPTS     :=
SPHINX_OPTS     := -T -E -b html -d $(DOCS_DIR)/_build/doctrees -D language=en
PYLINT_TARGETS  := pypolar/*.py tests/*.py docs/*.py docs/images/*.py .github/scripts/*.py
YAML_TARGETS    := .github/workflows/citation.yaml .github/workflows/pypi.yaml .github/workflows/test.yaml .readthedocs.yaml
RST_TARGETS     := README.rst CHANGELOG.rst $(DOCS_DIR)/index.rst $(DOCS_DIR)/changelog.rst $(DOCS_DIR)/jones-or-mueller.rst
RST_AUTOMODULE_TARGETS := $(DOCS_DIR)/$(PACKAGE).rst

.PHONY: help
help:
	@echo "Build Targets:"
	@echo "  dist           - Build sdist+wheel locally"
	@echo "  html           - Build Sphinx HTML documentation"
	@echo "  venv           - Sync project environment with uv"
	@echo "  lab            - Start jupyterlab"
	@echo "  readme         - remake images in readme"
	@echo ""
	@echo "Test Targets:"
	@echo "  test           - Run pytest on python files"
	@echo "  note-test      - Test all notebooks for errors"
	@echo "  coverage       - Unit-test coverage report (htmlcov/)"
	@echo "  physverify     - Physics verification (local only) + static scan"
	@echo "  firmware-test  - Compile the Arduino sketch on this computer and simulate the ellipsometer"
	@echo ""
	@echo "Packaging Targets:"
	@echo "  lint           - Run pylint"
	@echo "  rcheck         - Distribution release checks"
	@echo "  manifest-check - Validate MANIFEST"
	@echo "  pylint-check   - Same as lint above"
	@echo "  pyroma-check   - Validate overall packaging"
	@echo "  rst-check      - Validate all RST files"
	@echo "  ruff-check     - Lint all .py and .ipynb files (incl. docs/)"
	@echo "  yaml-check     - Validate YAML files"
	@echo ""
	@echo "JupyterLite Targets:"
	@echo "  lite           - Build JupyterLite site into $(OUT_DIR)"
	@echo "  lite-serve     - Serve $(OUT_DIR) at http://$(HOST):$(PORT)"
	@echo "  lite-deploy    - Upload to github"
	@echo ""
	@echo "Clean Targets:"
	@echo "  clean          - Remove build caches and docs output"
	@echo "  lite-clean     - Remove JupyterLite outputs"
	@echo "  realclean      - clean + remove venv)"

.PHONY: venv
venv:
	@$(UV) sync --python $(PY_VERSION) --extra dev --extra docs --extra lite

.PHONY: dist
dist:
	$(RUN) python -m build

.PHONY: test
test:
	$(RUN) pytest $(PYTEST_OPTS) tests --ignore=tests/test_all_notebooks.py

# unit tests only (no physverify checks), so local runs match the CI badge
.PHONY: coverage
coverage:
	@$(RM) .coverage
	$(RUN) pytest $(PYTEST_OPTS) -p no:physverify tests --ignore=tests/test_all_notebooks.py \
	    --cov --cov-report= --cov-fail-under=0
	@$(RUN) coverage report
	@$(RUN) coverage html
	@echo "HTML report in htmlcov/index.html"

.PHONY: note-test
note-test:
	$(RUN) pytest --verbose tests/test_all_notebooks.py
	@echo "✅ Notebook check complete"

.PHONY: firmware-test
firmware-test:
	@mkdir -p build
	$(CXX) -std=c++17 -Wall -Wextra -Werror -Ifirmware/simulation \
	  firmware/simulation/simulate.cpp -o build/simulate-digitalread
	build/simulate-digitalread
	$(CXX) -std=c++17 -Wall -Wextra -Werror -Ifirmware/simulation -DUSE_DIRECT_PORT_READ=1 -D__AVR_ATmega328P__ \
	  firmware/simulation/simulate.cpp -o build/simulate-portread
	build/simulate-portread
	@echo "✅ Firmware simulation complete"

.PHONY: physverify
physverify:
	$(RUN) physverify scan $(PACKAGE)
	$(RUN) physverify run tests/verify_physics.py

.PHONY: html
html:
	@mkdir -p "$(HTML_DIR)"
	$(RUN_DOCS) sphinx-build $(SPHINX_OPTS) "$(DOCS_DIR)" "$(HTML_DIR)"
	@command -v open >/dev/null 2>&1 && open "$(HTML_DIR)/index.html" || true

.PHONY: readme
readme:
	$(RUN) python "$(DOCS_DIR)/images/make_readme_images.py"

.PHONY: lint
lint: pylint-check

.PHONY: pylint-check
pylint-check:
	-@$(RUN) pylint $(PYLINT_TARGETS)

.PHONY: yaml-check
yaml-check:
	-@$(RUN) yamllint $(YAML_TARGETS)

.PHONY: rst-check
rst-check:
	-@$(RUN) rstcheck $(RST_TARGETS)
	-@$(RUN) rstcheck --ignore-directives automodule $(RST_AUTOMODULE_TARGETS)

.PHONY: ruff-check
ruff-check:
	$(RUN) ruff check

.PHONY: manifest-check
manifest-check:
	$(RUN) check-manifest

.PHONY: pyroma-check
pyroma-check:
	$(RUN) pyroma -d .

.PHONY: rcheck
rcheck:
	@echo "Running all release checks..."
	@set -e; \
	for target in realclean ruff-check pylint-check rst-check yaml-check manifest-check pyroma-check html lite dist test note-test; do \
		$(MAKE) $$target; \
	done
	@echo "✅ Release checks complete"

.PHONY: lite
lite: lite-clean $(LITE_CONFIG) dist
	@echo "==> Staging notebooks from docs -> $(STAGE_DIR)"
	mkdir -p "$(STAGE_DIR)"
	/bin/cp docs/*.ipynb "$(STAGE_DIR)"
	/bin/rm "$(STAGE_DIR)/10d-Ellipsometry.ipynb"
	$(RUN) python -m jupyter nbconvert --clear-output --inplace "$(STAGE_DIR)"/*.ipynb

	@echo "==> Building JupyterLite"
	@$(RUN_LITE) python -m jupyter lite build \
		--config="$(LITE_CONFIG)" \
		--contents="$(STAGE_DIR)" \
		--output-dir="$(OUT_DIR)"
	@touch "$(OUT_DIR)/.nojekyll"  # for github

.PHONY: lite-serve
lite-serve:
	@test -d "$(OUT_DIR)" || { echo "❌ run 'make lite' first"; exit 1; }
	@echo "Serving at"
	@echo "   http://$(HOST):$(PORT)/$(PACKAGE)/?disableCache=1"
	@echo ""
	$(RUN) python -m http.server -d "$(OUT_ROOT)" --bind $(HOST) $(PORT)

.PHONY: lite-deploy
lite-deploy:
	@echo "==> Sanity check"
	@test -d "$(OUT_DIR)" || { echo "❌ Run 'make lite' first"; exit 1; }

	@echo "==> Ensure $(PAGES_BRANCH) branch exists"
	@if ! git show-ref --verify --quiet refs/heads/$(PAGES_BRANCH); then \
	  CURRENT=$$(git branch --show-current); \
	  git switch --orphan $(PAGES_BRANCH); \
	  git commit --allow-empty -m "Initialize $(PAGES_BRANCH)"; \
	  git switch $$CURRENT; \
	fi

	@echo "==> Setup deployment worktree"
	@git worktree remove "$(WORKTREE)" --force 2>/dev/null || true
	@git worktree prune || true
	@rm -rf "$(WORKTREE)"
	@git worktree add "$(WORKTREE)" "$(PAGES_BRANCH)"
	@git -C "$(WORKTREE)" pull "$(REMOTE)" "$(PAGES_BRANCH)" 2>/dev/null || true

	@echo "==> Deploy $(OUT_DIR) -> $(WORKTREE)"
	@rsync -a --delete --exclude ".git*" "$(OUT_DIR)/" "$(WORKTREE)/"
	@touch "$(WORKTREE)/.nojekyll"
	@date -u +"%Y-%m-%d %H:%M:%S UTC" > "$(WORKTREE)/.pages-ping"

	@echo "==> Commit & push"
	@cd "$(WORKTREE)" && \
	  git add -A && \
	  if git diff --quiet --cached; then \
	    echo "✅ No changes to deploy"; \
	  else \
	    git commit -m "Deploy $$(date -u +'%Y-%m-%d %H:%M:%S UTC')" && \
	    git push "$(REMOTE)" "$(PAGES_BRANCH)" && \
	    echo "✅ Deployed to https://$(GITHUB_USER).github.io/$(PACKAGE)/"; \
	  fi

.PHONY: lab
lab:
	@echo "==> Launching JupyterLab with uv"
	$(RUN) jupyter lab --ServerApp.root_dir="$(CURDIR)"

.PHONY: lite-clean
lite-clean:
	@echo "==> Cleaning JupyterLite build artifacts"
	@$(RMR) "$(STAGE_DIR)"
	@$(RMR) "$(OUT_ROOT)"
	@$(RMR) "$(DOIT_DB)"
	@$(RMR) .cache dist $(PACKAGE).egg-info

.PHONY: clean
clean: lite-clean
	@echo "==> Cleaning build artifacts"
	@find . -name '__pycache__' -type d -exec rm -rf {} +
	@find . -name '.DS_Store' -type f -delete
	@find . -name '.ipynb_checkpoints' -type d -prune -exec rm -rf {} +
	@find . -name '.pytest_cache' -type d -prune -exec rm -rf {} +
	$(RMR) .ruff_cache htmlcov
	$(RM) .coverage
	$(RMR) docs/api
	$(RMR) docs/_build

.PHONY: realclean
realclean: clean
	@echo "==> Deep cleaning: removing venv and deployment worktree"
	@git worktree remove "$(WORKTREE)" --force 2>/dev/null || true
	@git worktree prune || true
	$(RMR) "$(WORKTREE)"
	$(RMR) .venv
	$(RMR) docs/omlc.org docs/refractiveindex.info
	@$(RM) uv.lock
