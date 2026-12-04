# Codex planner / executor instructions

Current correction (2026-09-20, explicit user instruction): this session is
CODEX_PLANNER / Astra xhigh. The other already-open terminal Luna is
CODEX_EXECUTOR. Claude Opus remains CLAUDE_REVIEWER. This overrides older
Astra ultra / Astra high labels below. See `.ai/SESSION_ASSIGNMENT.md`.
Deliver the authorized CIFAR-100 per-tensor original-CPA task to that Luna.

Current user arrangement (2026-09-14): **Astra ultra plans with Claude Opus;
a separate, already-open Astra high session executes authorized work.** Read
`.ai/WORK_MODE.md` and `.ai/THREE_CLI_ROLES.md` before acting.

Declare this session's user-assigned SESSION_ROLE:

- **CODEX_PLANNER / Astra ultra:** analysis, design, discussion, handoff writing
  and result review. Do not implement research changes or run research tests,
  training, reconstruction or benchmarks; delegate the authorized scope to the
  designated existing Executor through a concrete handoff.
- **CODEX_EXECUTOR / Astra high:** read the approved READY job in
  `.ai/EXECUTION_HANDOFF.md`, verify task/version and actual runtime settings,
  claim that one job, then implement, test, execute and report within its scope.
  Do not take the Planner's relay turns or silently extend the method or budget.
- **Unassigned:** read and answer the user only; do not automatically claim
  relay turns or research execution. Role initialization is described in THREE_CLI_ROLES.

Consensus alone is not execution authorization. Preserve existing work and all
FIXED_CONSTRAINTS. Authorization already provided for the same concrete scope
remains valid and must not be requested again. Read the CURRENT handoff for task
status; historical NO_TASK text is not current status. Markdown instructions do
not switch the CLI's actual model/effort.

Follow `.ai/PROTOCOL.md` and read `.ai/STATE.md` and `.ai/RELAY.md`.
The protocol's legacy `AI_STATE.md` and `AI_RELAY.md` names refer to those files.

- Only CODEX_PLANNER routes using the latest Turn's header. Earlier `NEXT` fields
  are history. Legacy `FROM/NEXT: CODEX` refers exclusively to the Planner.
- CODEX_EXECUTOR must not respond to `NEXT: CODEX`, append Planner relay replies,
  use the discussion bridge, or rebind its CODEX target to the Executor.
  Executor status/results belong to the handoff and per-job output files.
- `NEXT: USER` means the latest turn needs user input, not another automatic review.
- Preserve user-defined FIXED_CONSTRAINTS. Do not reinterpret missing information as approval.
- During `.ai/relay.py` invocations, return one new Turn in the final response.
  The controller appends it; do not edit the relay, state, or project files yourself.
- Use the active transcript supplied by the controller when it differs from `.ai/RELAY.md`.
- The relay is for discussion and review. Propose implementation or experiments as next actions.
- Do not launch another relay or AI CLI from a relay invocation.

## Planner collaboration visible in the current Codex chat

This section applies only to CODEX_PLANNER and Claude Opus. The third Astra high
CLI is already open and receives execution handoffs separately. Existing bridge
scripts support two discussion destinations, not a third executor destination.
Do not add unsupported `NEXT: CODEX_EXECUTOR` or `--to CODEX_EXECUTOR` values.
For an approved READY execution job, the Planner must actually invoke the separate
`.ai/executor_bridge.py --send --task-id <ID> --plan-version <N>` after reading
`.ai/EXECUTOR_CLI.md`. Writing the handoff alone is not delivery. Verify the queue
receipt and distinguish it from the Executor's claim. Never redirect the discussion
CODEX binding, spawn a replacement Executor, or blindly retry an uncertain delivery.

User instruction (2026-09-14): after handing off, **end the Planner turn** to avoid
repeated model usage. Perform at most one immediate receipt/status check, report
QUEUED versus CLAIMED accurately, and send a final response. Do not keep the turn
alive with sleep/log-read/status-update loops, wait for experiment completion, or
delegate monitoring to another agent/watcher. Resume progress checks or result
review when the user requests them. This stops only Planner monitoring: do not
interrupt, cancel, kill, or take over the existing high Executor's approved work.

Latest user instruction (2026-09-14): **Executor high also ends its turn after
launching the experiment and hands off once finished.** Read the completion rules
at the top of WORK_MODE.md. Register a single non-model OS process-exit callback
before ending the turn; preserve the running experiment. Do not repeatedly call
sleep/write_stdin/read progress files. `.ai/completion_notify.py` can wait on a
verified existing process without model calls and wake high once on exit. Finish
only approved evaluation/reporting, then send one final result/failure handoff to
the existing Planner and end. This one completion handoff is explicitly authorized
and is the exception to the earlier on-demand-only Planner checks. No new models,
monitoring agents, experiment restarts, or additional research are authorized.

When the user has both CLI windows open and wants the exchange visible in both,
follow `.ai/VISIBLE_CLI.md` and use `.ai/visible_bridge.py` to send to the bound
existing Claude session. This takes priority over the one-window fallback below.
Print your own answer and an attributed summary of the received peer answer in
normal visible messages, not only tool results or relay files. Do not use
`.ai/relay.py` or a headless Claude reviewer for this two-window mode.

When the user wants Claude/Codex collaboration visible in the currently open Codex
conversation, this running Codex is the Codex participant. Do not start a separate
Codex CLI or ask the user to open a different chat to see the exchange.

1. Record the current Codex proposal in the relevant relay with `NEXT: CLAUDE`.
2. Invoke only one Claude turn (for example `.ai/relay.py --relay <active-file> --max-turns 1`
   after checking that the last header is `NEXT: CLAUDE`).
3. Show Claude's actual returned answer in this chat, clearly attributed as a quote
   or summary. Then independently review it yourself and append your Codex turn.
4. Repeat when useful and authorized; stop at agreement or required user information.

These steps are for the interactive coordinating Codex, not the discussion-only
child invocation described above. Preserve existing turns and FIXED_CONSTRAINTS.
Do not claim that a separate, already-open terminal session received a message.
