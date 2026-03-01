.PHONY: install install-dev test train

install:
	python3 -m pip install -e .

install-dev:
	python3 -m pip install -e .[dev]

test:
	pytest -q

train:
	python3 -m transformer_test.train --epochs 5 --batch-size 64 --seq-len 32 --lr 3e-4
