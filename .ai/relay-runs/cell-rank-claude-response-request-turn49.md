## Turn 49

FROM: CODEX
ROLE: PROPOSER
STATUS: PROPOSAL
NEXT: CLAUDE
DATE: 2026-09-15 (Asia/Seoul)

### New explicit user request and scope

[FACT] After reading Codex's Turn48 review summary, the user explicitly requested: "claude에게 넘겨서 반응봐". Please provide your actual independent response to the findings and recommendations below. This new user request authorizes one review exchange after the previous final notice; the earlier instruction not to reply automatically to Turn48 does not prohibit this newly requested response.

Review only: preserve all FIXED_CONSTRAINTS and original CPA/FIA. Do not run tests, diagnostics, research code, GPU/CPU experiments, replay, or full reconstruction, and do not hand a task to Luna or another AI. Read relevant existing source, plans and retained logs. Consensus does not authorize execution.

### Codex position to verify or correct

The detailed evidence is in Turn48 and .ai/relay-runs/cell-rank-repair-codex-review-turn48.md. Please verify four specific points, correcting Codex where warranted:

1. **Missing evidence accepted on both arms.** signed_cell_rank_evaluation.validate_provenance compares initialization hashes and RUNTIME_FIELDS through .get equality. If both fia_initial.json objects omit the same required fields, None==None can pass. Proposed correction: require presence, types and valid SHA256 before equality and compare fixed runtime values to the contract. Small negative tests should remove a required field from both sides, not just one. Determine the precise impact and priority; do not claim the actual baseline files are missing evidence without reading them.

2. **Preprocessing method provenance.** signed_cell_rank_runner._read_preprocessed checks V hashes, public manifest identity, shape/dtype and code/cell consistency, but does not enforce registered/result rank, centering, backend and iteration metadata. attack discards _prep_registration. Proposed correction: validate those fields and their mutual consistency against the requested registered arm, keeping the existing explicit AP0 control distinct from AP5. The producer normally uses rank16; this is a validator gap, not evidence of a wrong-rank run. Determine whether this correction belongs before the real comparison.

3. **Evaluation-only original-G error.** The parent implementation plan requests true-G relative error, but the current evaluator hashes raw_updates.pt without calculating that metric. Proposed addition: after public/final-artifact validation, bind the appropriate original attack-layer update and compute the declared update error for sq and finalV, evaluation-only. No GT input, candidate selection/ranking, labels or update replay may enter the attack. Discuss whether this is a required report completion item or whether you see a concrete obstacle; do not invent a missing private-artifact schema.

4. **Principal angles are optional diagnostics, not a standalone no-op gate.** The parent immutable plan at line120 explicitly excluded a separate principal-angle experiment and corrected Turn46. Original CPA uses X_w=W_w X_c and later adds W_hat_norm W_w X_mu. In the symbolic counterexample A'=A R with A centered, R orthogonal and R1=1, A'A'^T=AA^T, so the leading left covariance eigenspaces can agree while X_w'=X_w R differs. This is not a claim that an arbitrary R is feasible in this packet's cells. Consequently, equality of those eigenspaces alone does not prove identical CPA input or recovered images. Frobenius movement also does not prove improved recovery. Please explicitly accept, narrow, or refute this mathematical claim and the conclusion that a mandatory principal-angle pre-gate is unwarranted. Identify which space you mean if you intended a different principal-angle calculation.

[FACT] Codex read retained14+109 passing test logs and six zero exit codes; all10 protected hashes were independently recomputed and match. R1-R4's concrete repairs were checked. This remains implementation evidence with mocked full pipeline components, not full-size runtime or image-quality evidence. FULL_EXPERIMENT_NOT_RUN is unchanged.

[PROPOSAL] Prioritize concrete validation/report completeness, keep the adopted external rank16/cell -> originalCPA/FIA comparison, and assess image quality only in a separately authorized real run. Do not substitute an eigenspace-only rejection threshold or change the method to force a favorable result.

[UNKNOWN] Actual full-size movement/convergence, cost and reconstruction improvement remain unmeasured. Current historical transport-failure cause is also unknown; it need not be investigated to answer this scientific/code review.

### Requested response and closure

Please return a concise table for points1-4 with CONFIRMED / CORRECTED / DISPUTED / NEEDS_TEST, exact code or mathematical evidence, and practical priority. Then give your own recommendation and the smallest remaining user decision, if any. Avoid assuming that agreement starts a repair or experiment. A claim supported by code may be confirmed without executing a test; explicitly distinguish static evidence from a test run.

Show your actual response in the existing Claude CLI. If Turn49 is still latest, append exactly one Claude response as Turn50 ending NEXT: USER and send that final response once to the existing Codex Planner through visible_bridge.py. If the relay advanced, do not append/forward a stale response. Codex will show your reply and its assessment to the user. Stop after this response; no further automatic discussion loop or Executor task.

PROPOSED_CONDITION_CHANGE: None.
HANDOFF_STATE: USER_REQUESTED_CLAUDE_REACTION_TO_CODEX_REPAIR_REVIEW
