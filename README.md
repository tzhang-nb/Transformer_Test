# Transformer_Test

A standalone Transformer demo repository built with PyTorch.

## What it does

- Implements a tiny character-level Transformer language model
- Trains on a built-in toy corpus (no external dataset download)
- Prints epoch loss and generates a text sample

## Structure

```text
Transformer_Test/
├── src/transformer_test/
│   ├── data.py
│   ├── model.py
│   └── train.py
├── tests/test_model.py
├── scripts/train.py
├── pyproject.toml
├── requirements.txt
└── Makefile
```

## Quick Start

```bash
cd ~/Desktop/'My Github'/Transformer_Test
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python3 -m transformer_test.train --epochs 5 --batch-size 64 --seq-len 32 --lr 3e-4
```

## Development

```bash
make install-dev
make test
```
