# Codex Project Instructions

Before working on any task, read:

1. `.ai/PROTOCOL.md`
2. `.ai/STATE.md`
3. `.ai/RELAY.md`
4. `.codex/INSTRUCTIONS.md`
5. `.ai/WORK_MODE.md`
6. `.ai/THREE_CLI_ROLES.md`

Follow `.ai/PROTOCOL.md` for all Claude ↔ Codex collaboration.

Declare this session as CODEX_PLANNER (Astra xhigh) or CODEX_EXECUTOR (Luna)
according to the user's role assignment. Do not infer the role from window/PID order.
If no role is assigned, do not automatically claim relay or execution work.

If this is CODEX_PLANNER and the latest Turn in `.ai/RELAY.md` has `NEXT: CODEX`,
review and respond to that turn. CODEX_EXECUTOR must not respond to that routing;
it takes only authorized READY jobs from `.ai/EXECUTION_HANDOFF.md`.
Earlier NEXT fields are history. A relay controller may explicitly supply a different active transcript.

Planner and Claude Opus discuss and review; the designated existing Luna Executor
performs authorized implementation, tests and experiments. Consensus alone is
not execution authorization. Do not re-request authorization already given for
the same concrete scope. These instructions do not change the CLI's actual model.

Do not modify user-defined FIXED_CONSTRAINTS without explicit permission.
