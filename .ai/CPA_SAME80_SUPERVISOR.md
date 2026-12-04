# Same80 recovery supervisor

This is a task-specific, model-free Windows supervisor for
`CPA_SAME80_BITS87654_R100_SCREEN3_20260926` plan version 1. Its durable state is
`.ai/relay-runs/supervisors/CPA_SAME80_BITS87654_R100_SCREEN3_20260926/`.

Stop future automatic recovery and block direct task-runner launches with:

```powershell
C:/miniconda/envs/DLG/python.exe -B .ai/cpa_same80_supervisor.py --disable
```

That command persists the stop control; it does not kill a running research
process. After a user stop, an explicit resume is available only if the task is
not completed or marked `NEEDS_REVIEW`:

```powershell
C:/miniconda/envs/DLG/python.exe -B .ai/cpa_same80_supervisor.py --resume
```

`--status` verifies the registered task/config/source identity. The supervisor
uses a process-wide exclusive lock, checks the existing public/private task
locks, and scans for the exact DLG Python command before any replacement launch.
It retains the restart budget across invocations, permits at most three
unexpected-loss retries, and waits 30, 120, then 600 seconds. Only authenticated
progress beyond the saved cell/candidate high-water mark resets that budget.
Preparation is always skipped; an already-passed public gate resumes at report.
Recorded deterministic, numerical, integrity, or failed-attempt errors stop in
`NEEDS_REVIEW`; they are not rewritten or retried.

Task Scheduler registration was denied by Windows with `ERROR: Access is denied`.
The installed fallback is the current-user HKCU Run entry named
`CPA_SAME80_BITS87654_R100_SCREEN3_20260926`. It starts a hidden DLG
`pythonw.exe --watch` process after login. That process holds a durable lifetime lock and
performs serialized, model-free health ticks every 60 seconds. Its caught tick
failures use 30/120/600-second retries and then disable recovery. The fallback
does not run at boot; if the watchdog itself exits, the Run entry starts it at
the next user login.

`C:/miniconda/envs/DLG/Lib/site-packages/sitecustomize.py` checks only this exact
task's DLG runner/config invocations and blocks them while the persistent control
is disabled. Hang detection is unsupported; stale logs and stage timestamps never
cause a kill. Scheduler records, state, event history, worker logs and notification
receipts are kept under the task state directory. A pending notification does not
hold up recovery.
