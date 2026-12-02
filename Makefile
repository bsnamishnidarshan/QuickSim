.PHONY: setup train sim-bench test load-test dev lint

PYTHON ?= python3

setup:
	cd backend && $(PYTHON) -m pip install -e ".[dev]"
	cd frontend && npm install

train:
	cd backend && $(PYTHON) -m scripts.evaluate_e2e --scenarios 120 --paths 400

sim-bench:
	cd backend && $(PYTHON) -m scripts.run_benchmarks

test:
	cd backend && pytest -v

lint:
	cd backend && ruff check . && mypy app
	cd frontend && npm run typecheck && npm run lint

load-test:
	locust -f load_tests/locustfile.py --tags interactive --host http://localhost:8000

load-test-mixed:
	locust -f load_tests/locustfile.py --host http://localhost:8000

dev:
	@echo "Starting QuickSim full stack via Docker Compose..."
	docker compose up --build
