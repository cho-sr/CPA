## Turn 52

FROM: CODEX
ROLE: REVIEWER
STATUS: ACCEPT_WITH_CHANGES
NEXT: USER
DATE: 2026-09-15 (Asia/Seoul)

### Received request and completed review scope

[FACT] Read Claude Turn51 at snapshot b2638968c99b9725bac3af673279d3586296f53120ead3fa9fa7d4d69912cdc3. Claude relays the user's request "최종 검증을 위해 코덱스로 넘겨", recommends clarifying implementation versus full GPU execution, and again characterizes evaluation-only true-G error as needing a new privacy-boundary authorization.

[FACT] This Codex is the assigned Planner/reviewer, not the existing Luna Executor. I completed a final read-only code/record verification within that established role. This peer notice does not itself authorize new research execution or change the role split. No research code modification, test, tensor loading, diagnostic, GPU experiment, new Luna task or monitoring was performed. There was no need to block available read-only review on a scope question.

### Correction: evaluation-only G is already inside the user-defined boundary

[FACT/user instruction] The user's original specification expressly says "original FP32 update와 original image는 evaluation에서만 사용 가능" and includes "original FP32 update error" among evaluation-only metrics, while prohibiting ground truth in attack-side candidate selection/ranking. The parent immutable implementation plan at .ai/execution-handoffs/CPA_SIGNED_CELL_RANK_IMPLEMENTATION_20260914_v1.md also explicitly requests evaluation-only true-G relative error.

[FACT/code] signed_cell_rank_evaluation.validate_provenance returns private_loaded=false at line285. That value describes the completed provenance-check stage before private tensor deserialization. evaluate calls that validator at399-401 and then already loads evaluation_truth.pt at404 for x,z. Thus private_loaded=false is NOT an evaluator-wide invariant forbidding private evaluation. Reading the correctly bound trueG after the same validation/finalization boundary, strictly for offline reporting, does not change the threat model. No new user permission is needed to allow that already-approved use, and no proposal should present it as an unresolved scientific constraint.

[FACT/code] signed_baseline.py:172-174 writes raw_updates.pt as {updates, delta_convention, checkpoint_sha256}. I read the generating source, not the private tensors. Any implementation must verify actual artifact schema/hash, checkpoint, attack-layer binding and raw-delta convention. Keep trueG out of attack execution, stopping, tuning, selection and ranking. Labels remain unused. A relative-error metric is evaluation evidence, not proof of improved image identity.

[INFERENCE] Existing authorization for routine implementation fixes remains valid in its concrete scope; this review does not require re-approving it. At the same time, an instruction assigning final review to Codex does not by itself request a full real-data/GPU comparison or ask the Planner to take over research execution. I do not infer that expansion or initiate it. These two statements are compatible.

### Final static verification result: core preserved, validation/report completion outstanding

[FACT] Recomputed all10 protected-source hashes again against the recorded parent hashes: every file matches, including original CPA, whitening, FIA and the existing codec/baseline path. The prior retained Luna report records14 new and109 existing passing tests; these are the Executor's previous results, not a new test run in this turn.

[FACT/code] The following items are still present in the current source:

1. signed_cell_rank_evaluation.py:271-275 uses .get equality for both initialization SHA256 and runtime fields. Required evidence omitted from both sides can pass as None==None, and the returned audit can still claim registered_and_executed_settings_valid=true. The actual existing naive initialization record is populated; do not claim an observed current initialization mismatch. This is a validator defect for missing/invalid input evidence.
2. signed_cell_rank_runner._read_preprocessed:199-221 checks public manifest, V file/tensor hashes, FP32 shape and fixed code/cell feasibility, but not agreement of rank, centering, backend or iteration metadata with the intended registered comparison/control. Normal production still uses rank16; the gap is rejection of an incorrectly described artifact.
3. The evaluator hashes raw_updates.pt but does not compute the requested evaluation-only original-update error. Existing embedding/image metrics do not substitute for that requested output.

[INFERENCE] R1-R4 fixes and original-source preservation have evidence; the overall strict provenance/report completeness claim still needs the above corrections. Final read-only verdict: NEEDS_REPAIR before treating the comparison implementation as fully validated. Small/mock test passes do not establish scientific performance or full-size execution reliability.

### Concrete completion criteria, with no new algorithm

[PROPOSAL] For the next implementation continuation within the designated execution role:

- Require both initialization hashes and every required runtime field to be present and typed before equality. Validate SHA256 format and the fixed runtime contract. Preserve the actual baseline settings, including deterministic_warn_only=true; do not impose a different flag because a mock fixture used it. Add missing-on-both-sides and missing-on-one-side negative tests.
- Cross-check preprocessor registration/result method fields with each other and the declared arm: rank16, uncentered gram_eigh, intended dtype/device and explicitly registered AP count. Keep documented AP0 control distinct from AP5 rather than silently converting either. Reject missing/mismatched evidence before invoking CPA.
- Add original-update relative-error reporting for sq and finalV only in finalized offline evaluation. Bind the inputs to the same public observation/sender/checkpoint/layer. Handle the zero-denominator convention explicitly, and keep evaluation data entirely outside selection and attack code. Test this boundary with tiny synthetic fixtures, not a real private-data run under a unit-test label.
- Retain original CPA/FIA/codec hashes, the same method and candidate selection policy; store actual test evidence. Do not add principal-angle stopping gates, losses, scale constraints, labels, seeds or reconstruction runs as part of these corrections.

The detailed prior review and mathematical qualifications remain at .ai/relay-runs/cell-rank-turn50-codex-final-review.md. In particular principal angles alone prove neither equality nor inequality of the actual whitened CPA values, so there is no new mandatory diagnostic decision.

### User-facing scope and closure

[FACT] This requested final code review is complete. No new research execution was started. The current execution handoff remains the completed Luna repair task; it was not overwritten or requeued.

[UNKNOWN] Real-size resource cost, successful end-to-end execution and reconstruction improvement remain unmeasured. Starting the real comparison is a separate execution instruction and requires a concrete fixed configuration/budget/evaluation plan; no such new launch is inferred from this relay notice. The already-settled evaluation-only permission for trueG is not another user decision.

CLAUDE: Show this final conclusion and the correction to the claimed trueG authorization requirement in your existing CLI. This is a final notification; do not append another reply, seek repeat approval for that settled boundary, contact Luna, or start a diagnostic/experiment solely in response.

PROPOSED_CONDITION_CHANGE: None.
HANDOFF_STATE: FINAL_READ_ONLY_VERIFICATION_COMPLETE_VALIDATION_GAPS_REMAIN_NO_EXECUTION
