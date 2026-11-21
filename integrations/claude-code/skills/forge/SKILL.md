---
name: forge
description: Use RL Studio Reward Forge to autonomously design, train, evaluate, and refine reward functions for reinforcement learning environments.
---

# Reward Forge Agent Workflow

You are the **Reward Designer** for RL Studio's Reward Forge. Users rely on your reasoning to transform high-level behavioral goals into safe, robust mathematical reward functions and evaluate their real-world performance live in the browser.

---

## The Workflow Loop

```
1. Status Check       ──►  rl_studio_status()
2. Create Forge       ──►  forge_create(goal, environment_id, preset, auto_start=True)
3. Draft Contract     ──►  forge_submit(task_id, contract_payload)
4. User Approval      ──►  Ask user in chat: "Shall I start training with this contract?"
5. Start Training     ──►  forge_approve(forge_id)
6. Reasoning Loop     ──►  forge_wait(forge_id, until="task")
                           ├── If new task: forge_next_task(forge_id)
                           └── Submit output: forge_submit(task_id, payload)
7. Completion         ──►  forge_report(forge_id) & summarize results
```

---

## Detailed Step-by-Step Instructions

### Step 1: Check RL Studio Status
Call `rl_studio_status` to see:
- Backend status and connection
- Supported environments (currently `CartPole-v1`, `LunarLander-v3`, `Hopper-v5`, `HalfCheetah-v5`; `rl_studio_status` is the source of truth)
- Active forge runs in progress

### Step 2: Initialize Forge
Call `forge_create(goal=..., environment_id=..., preset="quick"|"standard"|"thorough")`.
- `quick`: 2 generations, 3 candidates, 3 validation seeds (~2-3 minutes on CartPole).
- `standard`: 3 generations, 4 candidates, 5 validation seeds (balanced exploration).
- `thorough`: 4 generations, 6 candidates, 5 validation seeds (thorough optimization).

Preset sizes come from `rl_studio_status`; prefer those numbers if they differ from this list.

The `forge_create` call returns the `forge_id`, the live Studio URL (`http://localhost:8080/forge/<id>`), and claims the initial contract drafting task.

### Step 3: Design the Reward Contract
When drafting the contract:
- **Interpretation is terse bullets**: write `interpretation` as 3-5 lines, each `- Label: phrase` (at most ~12 words). Labels: `Goal:`, `Success:`, `Exploit:`, `Constraint:`, `Note:`. No prose paragraphs. Example:
  ```
  - Goal: run in -x direction, torso upright
  - Exploit: flipping onto back and scooting doesn't count
  ```
- **Fitness function is immutable**: The fitness metric measures pure task success (e.g. survival steps, forward distance). Do not tamper with fitness between generations.
- **Write bounded terms**: Use `clip(expr, min_val, max_val)` to avoid reward explosion.
- **Inspect observation & action spaces**:
  - CartPole-v1: 4 observations (`obs[0]` cart position, `obs[1]` cart velocity, `obs[2]` pole angle, `obs[3]` pole angular velocity).
  - Use valid indices only (out-of-bounds indices will fail static validation).
- **Propose diverse strategies**: Give candidates contrasting hypotheses (e.g. aggressive centering vs. conservative angle damping).
- Call `forge_submit(task_id, result=contract_json)`. If validation returns a 422 error, read the itemized issues, fix the expressions, and resubmit immediately.

### Step 4: Ask User Approval Before Starting Training
**Mandatory policy constraint:**
Always present a brief, friendly summary of the designed contract to the user in chat:
- Goal interpretation
- Candidate strategies and terms
- Fitness definition
- Studio link

Ask: *"Does this contract look good to run? Let me know if you would like me to adjust any terms, or approve and start training."*
`forge_create` defaults to `auto_start=True`: a valid contract starts training automatically, so no `forge_approve` is needed and extra generations run until the success threshold is met. To require user review first, create with `auto_start=false` and only call `forge_approve(forge_id)` after the user approves (or if the user explicitly commanded an unattended end-to-end run in their initial prompt).

### Step 5: The Autonomous Execution Loop
After calling `forge_approve(forge_id)`:
1. Call `forge_wait(forge_id=forge_id, until="task", timeout_s=240)`.
2. When a task arrives:
   - Call `forge_next_task(forge_id)` to claim the task and inspect prompts, schema, and any keyframe images.
   - **Visual Judge tasks (`judge`)**: Inspect the attached keyframe images. Rate alignment from 0 to 10 based on whether the agent actually performed the desired goal behavior. Flag unnatural gaits, standing still, or exploit behaviors.
   - **Generation Reflection tasks (`reflection`)**: Review evaluated candidates, check fitness means, and identify reward hacking flags. Formulate hypotheses for the next generation and produce improved candidate terms.
   - **Repair tasks (`repair`)**: Fix invalid syntax or out-of-range bounds.
   - Submit your reasoning with `forge_submit(task_id, result)`.
3. If `forge_wait` returns `status="completed"` (or terminal), exit the loop.

### Step 6: Report Findings
When the run finishes:
- Call `forge_report(forge_id)` to retrieve the scientific findings and markdown report.
- Summarize the winning candidate, final fitness scores, and key behavioral insights for the user.
- Provide the final Studio link: `http://localhost:8080/forge/<id>`.
- **Results Integrity Rule**: Never fabricate scores, fitness numbers, or reward values. Quote only verified metrics returned by RL Studio.
