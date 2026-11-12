# RL Studio Claude Code Integration

Drive [RL Studio](https://github.com/your-repo/rl-studio)'s **Reward Forge** autonomously directly from your Claude Code terminal.

## Installation Options

### Option A: Load the plugin from this repo checkout (Recommended)

Run Claude Code with the plugin directory pointing into this repository:
```bash
claude --plugin-dir ./integrations/claude-code
```

This registers the `rl-studio` MCP server and the `/forge` skill.

> The plugin's `.mcp.json` launches the server from `../mcp` relative to the plugin, so it only works
> when the plugin is loaded in place with `--plugin-dir`. Installing it via a marketplace copies the
> plugin into a cache directory where `../mcp` does not exist. In that case use Option B.

### Option B: Direct MCP Server Setup (No Plugin)

You can connect Claude Code directly to the standalone MCP server:
```bash
claude mcp add rl-studio -- uv run --directory /ABSOLUTE/PATH/TO/rl-studio/integrations/mcp rl-studio-mcp
```

Verify connection:
```bash
/mcp
```

## How to Use

Once connected, simply talk to Claude in natural language:

> *"Use RL Studio to train CartPole to balance while staying near the center. Quick preset. Show me the contract before running."*

Or trigger the `/forge` skill:

> *"/forge Train Hopper to hop forward with high speed and upright posture."*

Claude Code will:
1. Initialize the Reward Forge run.
2. Design candidate reward functions matching the goal.
3. Show you the contract draft for approval.
4. Launch training in the background.
5. Review policy keyframes and generation metrics live as the policy trains.
6. Summarize the evaluated results with verified performance numbers and a link to your dashboard.
