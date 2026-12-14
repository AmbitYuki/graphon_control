PYTHON ?= python3
export PYTHONPATH := src

.PHONY: test smoke reproduce-smoke clean

test:
	$(PYTHON) -m pytest

smoke:
	$(PYTHON) scripts/train_graphon.py --config configs/experiments/smoke.yaml --output runs/smoke
	$(PYTHON) scripts/certify.py --config configs/experiments/smoke.yaml --checkpoint runs/smoke/final.npz --n-ref 4 --points 32

reproduce-smoke:
	$(PYTHON) experiments/reproduce.py --scale smoke --output runs/reproduce_smoke

clean:
	rm -rf runs .pytest_cache
