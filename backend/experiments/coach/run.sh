#!/bin/bash
# usage: run.sh train|test ...   (from backend/)
export PYTHONPATH=. HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec venv-llm/bin/python -u experiments/coach/coach.py "$@"
