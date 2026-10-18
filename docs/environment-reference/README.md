# Environment reference contract

The tracked catalog is [environment-reference.json](../../frontend/src/config/environment-reference.json). Detailed, version-pinned pages live in [frontend/public/environment-reference](../../frontend/public/environment-reference); Vite serves each at `/environment-reference/<environment-id>.md`. The reward formula guide consumes the same catalog. Backend consumers can call `training.environment_reference.get_environment_reference(id)`; `get_environment_details` includes it as `data.reference` without replacing legacy reward signal names.

All 23 environments listed in the Studio compatibility catalog have records. The 22 Gymnasium environments were constructed and reset with seed 42 using Gymnasium 1.2.0 on 2026-10-02. This verifies the default spaces, not training performance or every parameter combination. Simple Spread is a source-backed optional dependency record, explicitly not runtime verified. Custom plugins without a reference return `None`; never infer meanings from a signal's array position.

## Rebuild and validation

From the repository root:

```sh
backend/venv/bin/python scripts/generate_environment_reference.py
PYTHONPATH=backend backend/venv/bin/python -m unittest discover -s backend/tests -p test_environment_reference.py
```

The generator reads the installed package's class documentation and source via AST, constructs each default environment, checks complete observation/action index coverage, and writes deterministic snapshots. It does not scrape current web documentation or download dependencies. Commit the catalog, all Markdown pages, the Gymnasium license, the generator and tests together. After a package upgrade, review layout, defaults, reward, termination and version-history changes before accepting the regenerated output. The checked date is the snapshot date; update it when intentionally taking a new snapshot.

## Schema version 1

Each record contains:

- `id`, display name, category and task summary.
- `source`: library/version, official URL, import entry point, source hash, snapshot date and verification status. MPE2 has no local package hash/version and is labelled accordingly.
- `observation.space` and `action.space`: type, shape, dtype, flattened size, Box bounds or Discrete cardinality/start, and tuple subspaces. Non-finite values are strings `inf`/`-inf` for strict JSON. Large homogeneous image bounds are broadcast (`boundsBroadcast`).
- `variables`: exact default flattened `index`, optional inclusive `end`, semantic name, description, unit and declared range. Grouped body features and image pixels are documented as groups; the editor requires a valid individual index before insertion. Discrete actions use a single `action[0]` containing an action ID.
- `reward`: upstream math and reward terms. The full page additionally stores `step` source, including info/breakdown keys and edge cases.
- `episode`: starting state, termination, truncation, registered step limit and reward threshold. A success criterion or reward threshold is not automatically an early termination rule.
- `parameters`: constructor default expressions and registration kwargs. Full pages include argument explanations, reset options, observation packing, reset sampling, simulator settings and version history from the installed source.
- `examples`: optional explained shaping formulas; these are Studio examples, not upstream task objectives or claims of improved learning.
- `compatibleAlgorithms`: Studio configuration guidance, distinct from upstream simulator facts.
- `documentationPath` and `layoutNotes`: reusable links and configuration boundaries.

## Index and wrapper contract

`obs[i]` is the raw current observation after the action; `prev_obs[i]` is the prior observation (reset observation on the first step). `action[i]` is the current raw action. Arrays use NumPy row-major flattening. The original reward plus the formula result times scale is the resulting shaped reward. The backend validates expression syntax and indices; this documentation does not run arbitrary code.

These references describe **default raw environments**. Observation-changing wrappers, excluded coordinates, contact/inertia flags, alternate XML models, map sizes, continuous/discrete variants, agent counts and neighbor filters change layouts. Future features must derive the effective runtime layout and match its configuration before reusing these indices. Do not label normalized LunarLander or BipedalWalker values as unscaled SI measurements; quaternion components are not Euler angles. Observation bounds can be conservative and differ from failure thresholds.

Simple Spread uses per-agent observations/actions and AEC/parallel APIs; its 18-value per-agent default layout must not be confused with the 54-value central state. The current upstream home is MPE2, while Studio retains the legacy identifier. Its full reference links upstream options; local package compatibility and the single-agent shaping wrapper integration remain unverified.

## Licensing

Gymnasium class documentation and implementation snapshots are distributed under its MIT license. The generated directory retains `LICENSE-Gymnasium.txt`. Official web links are navigation aids; the installed source snapshot and hash establish the version that was inspected. Narrative source tables may contain upstream inaccuracies; actual registered spaces, packing source, and reviewed semantic overrides take precedence. Legacy ignored backend configuration JSON remains separate for compatibility and is not the reference's source of truth.
