"""JAX GPU worker (runs ONLY inside backend/venv-jax; the main app talks to it via training/backends/brax_mjx.py).

Entry point: ``venv-jax/bin/python -m gpu_worker <spec.json>`` (see ``gpu_worker.train`` for the spec).
Importing this package must stay cheap: JAX is imported lazily by the submodules.
"""
