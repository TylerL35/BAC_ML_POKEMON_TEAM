PY ?= python3

.PHONY: help test catalog tables status usage worker clean

help:
	@echo "make test      run unit tests (stdlib only)"
	@echo "make setup-gui create the 3.12 venv for the GUI"
	@echo "make gui       run the Streamlit GUI"
	@echo "make test-gui  run the GUI smoke test"
	@echo "make catalog   build the sv01 catalog (tcgdex, free, ~259 calls first run)"
	@echo "make tables    materialize CSV from JSONL"
	@echo "make status    entity counts + cards in scope"
	@echo "make usage     budget per adapter"
	@echo "make worker    run the background worker"

test:
	$(PY) -m unittest discover -s tests -t .

test-gui:
	.venv/bin/python -m unittest tests.test_gui_app -v

gui:
	.venv/bin/streamlit run app.py

setup-gui:
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e ".[gui]"

catalog:
	$(PY) -m ml_scraper.cli catalog --set sv01 --scope hyper

tables:
	$(PY) -m ml_scraper.cli tables

status:
	$(PY) -m ml_scraper.cli status

usage:
	$(PY) -m ml_scraper.cli usage

worker:
	$(PY) -m ml_scraper.cli worker

clean:
	rm -rf data
