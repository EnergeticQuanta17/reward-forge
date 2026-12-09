#!/bin/bash
export PYTHONPATH=.
exec python3 -u experiments/coach/reference.py "$@"
