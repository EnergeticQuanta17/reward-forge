# RL Studio MCP Server

An MCP (Model Context Protocol) server that connects your AI coding agent (Claude Code, or any standard MCP client) to [RL Studio](https://github.com/EnergeticQuanta17/reward-forge)'s **Reward Forge**.

Users don't need Anthropic API credits: use the agent you already pay for on your subscription as Forge's autonomous reward designer.

## Quickstart with Claude Code

Add the MCP server to your local Claude Code configuration:

```bash
claude mcp add rl-studio -- uv run --directory /ABSOLUTE/PATH/TO/rl-studio/integrations/mcp rl-studio-mcp
```

Verify the connection:
```bash
/mcp
```
You should see `rl-studio` listed and connected.

## Configuration

Set environment variables if your RL Studio backend is running on a non-default host or port:

- `RL_STUDIO_URL`: Base URL of the backend (default: `http://localhost:8000`).
- `RL_STUDIO_STUDIO_URL`: Base URL of the web studio (default: `http://localhost:8080`).
- `RL_STUDIO_AGENT_TOKEN`: Optional security token if the backend requires `X-Agent-Token`.

Example with custom settings:
```bash
claude mcp add rl-studio -e RL_STUDIO_URL=http://127.0.0.1:8000 -- uv run --directory /ABSOLUTE/PATH/TO/rl-studio/integrations/mcp rl-studio-mcp
```

## Available Tools

| Tool | Parameters | Description |
|---|---|---|
| `rl_studio_status` | none | Query backend engine availability, supported gym environments, presets, and active forges. |
| `forge_create` | `goal`, `environment_id`, `preset="quick"` | Create a new forge run and receive the initial goal contract drafting task inline. |
| `forge_next_task` | `forge_id` | Claim the next pending reasoning task (contract, reflection, repair, judge) with prompts, schema, and keyframe images. |
| `forge_submit` | `task_id`, `result`, `model?` | Submit validated JSON output for a task. Relays 422 errors itemized by term for immediate self-correction. |
| `forge_approve` | `forge_id` | Approve the contract and start training. **Always ask the user for approval before calling unless explicitly instructed to run unattended.** |
| `forge_wait` | `forge_id`, `until="task"`, `timeout_s=240` | Long-poll until a new task arrives, status changes, or training completes. |
| `forge_status` | `forge_id` | Retrieve status, candidate fitness table, hacking flags, and reflections. |
| `forge_candidate` | `forge_id`, `candidate_id` | Inspect candidate terms, diagnostics, evaluation telemetry, and keyframe images. |
| `forge_report` | `forge_id` | Fetch the final generated markdown report and study findings. |
| `forge_cancel` | `forge_id` | Cancel an in-progress forge run. |

## License
MIT
