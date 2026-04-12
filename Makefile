.PHONY: demo test

demo:
	PYTHONPATH=src python scripts/run_demo.py
	PYTHONPATH=src python scripts/build_dashboard.py

test:
	PYTHONPATH=src pytest -q
