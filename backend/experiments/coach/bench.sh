#!/bin/bash
export PYTHONPATH=.
exec venv-jax/bin/python -u experiments/coach/bench.py
