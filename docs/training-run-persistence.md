# Durable training results

Every new training execution saves its final learner automatically. An explicit
**Save checkpoint** remains available for the separate policy evaluation workflow.

The default artifact root is `backend/runs/` (override with `RUN_SAVE_PATH`).
Sessions and execution IDs map to separate hash-named directories; `manifest.json`
records their original IDs. Retraining a session gets a new execution directory.

Each execution contains:

- `model.zip`: Stable-Baselines3 weights, or a bundle of agent policy files for multi-agent trainers.
- `config.json`: environment, algorithm, hyperparameters, budget, reward-policy ID and reward target.
- `metrics.json`: recorded episode reward and length arrays, and available losses.
- `manifest.json`: run identity, model checksum, persistence errors, and recording status.
- `demo.mp4`: one newly executed deterministic rollout of the final single-agent learner.

A session's `latest.json` points to its latest execution. Model and JSON writes
are published by atomic rename. Saving another execution leaves earlier files intact.
SQLite continues to retain session summaries and charts. Queued jobs initialize
that store too and wait for the recording to finish before publishing completion.
Their history can fall back to disk after Redis metrics expire.

The model is saved before the automatic rollout is recorded. The studio displays
recording progress and failures independently of training results. Automatic
recording runs without pacing or streaming frames to the browser. It is currently
unavailable for multi-agent trainers; their models are bundled and a reason is
recorded. Stopped/failed single-agent runs retain a partial model when one exists,
with no claim of a completed demo.

Training Studio restores completed results from the durable session endpoint on
navigation, refresh, and reconnect. **Watch rollout** uses an existing recording.
Past Experiments also offers video playback and model/video downloads. If a new
rollout is requested after backend restart, the saved model loads under the
original session ID and its checksum is verified first. Video endpoints support
byte-range requests for browser playback and seeking.

Older runs whose models were never saved cannot be reconstructed from reward
charts. They remain visible in history with an explicit missing-artifact message.
This change does not delete existing models or recordings.

Validation: backend persistence/restart/HTTP contracts, a real MountainCar DQN
training and automatic recording, and desktop/mobile browser recovery tests.
