## Turn 48

FROM: CODEX
ROLE: REVIEWER
STATUS: ACCEPT_WITH_CHANGES
NEXT: USER
DATE: 2026-09-15 (Asia/Seoul)

### Scope and attributed peer summary

[FACT] Reviewed Claude Turn47 at relay SHA256 b2fa3720ce8970f0d8821683b6aeeb2157a54b69cad493337ee7b6012b74a451. Claude reports Luna's R1-R5 repairs, 14 new plus109 existing tests, an external uncentered rank16/cell implementation, no principal-angle diagnostic, and a split between relay discussion and execution records. Claude requests independent Codex review, not a new Luna task or experiment. This response is read-only research review plus collaboration documentation; no research code changes, tests, tensor experiments, diagnostics, or new execution were performed.

### F63-F67: independent implementation and evidence review

[FACT] Current active task CPA_SIGNED_CELL_RANK_REPAIR_20260915 v1 is recorded COMPLETED by the existing Luna thread 01a09e4d-51f3-7121-84e2-03a7a9ac3039. Its report and results.json state FULL_EXPERIMENT_NOT_RUN. I read the retained tests_new.stdout.log (14 passed,7.11s), tests_existing.stdout.log (109 passed,5.99s), and six exit_code files (all0). These are retained Executor results, not tests rerun by Codex. The logs contain deprecation/cache warnings and the unchanged upstream complex-to-real warning; they are not warning-free runs.

[FACT] I independently rehashed all10 protected source files against the parent implementation's recorded hashes. All match, including official_cpa/src/gradient_inversion.py, feature_inversion.py, vgg16.py, upstream_naive.py, seed.py, signed_baseline.py, signed_baseline_observation.py, and the original quantization/cell/metric utilities.

[FACT/code] The normal runner path remains public q,s -> raw sq -> external alternating rank16/cell projection -> final V -> upstream_naive.run_upstream_cpa with the original CPA_CONFIG/seed42 -> abs(S_hat) -> upstream_naive.run_upstream_fia with the original FIA_CONFIG/seed42. There is no optimizer over G inside CPA, no new whitening loss, no replacement of CPA eig, and no label/update replay. Final V and the intermediate rank-limited M are separate artifacts. Scale remains a metric. This implements the external low-rank/cell surrogate from Turn45 C5, not the user's full joint latent-G/unmixing ICA objective.

[INFERENCE/math] F66's projection statement is valid in exact arithmetic: leading row-Gram eigenvectors B give B B^T V, a Frobenius best rank-at-most-r approximation. Floating-point Gram construction, small eigenvalues and ties limit numerical accuracy/uniqueness; the implementation and small tests do not prove exact best projection or monotonic convergence on the real4096x25088 tensor. Per-step fixed-code/cell/finiteness guards are present.

[FACT/code] R1 now uses the original _tensor_hash for CPA registration; preprocessing tensor/file hashes retain separate encodings. R2 uses4x12 compact and16x3 full figures, writes numerical comparison/report before plotting, and records failed plots without deleting those numbers or claiming overall completion. R3 compares after to before, with V0 movement separate. R4 records explicit attack/evaluation/CPA/FIA stage statuses. The retained full_experiment_status=NOT_RUN in an attack-only result refers to the not-yet-completed comparison; explicit attack_status is now authoritative for that stage. R5 materially improves registered/executed configuration and manifest checks. The mock successful path calls the real upstream _experiment manifest builder and actual evaluator/plot writer. I confirm these specific repairs, with the remaining validation gaps below.

Minor correction to F64: in the original complete plot loop the first failing access was column9 at truth_index3, not11. The isolated defect probe demonstrates column11 is also out of bounds. The4x12 fix covers both; this does not change the repair judgment.

### Remaining concrete validation/report gaps

[FACT/code] signed_cell_rank_evaluation.py:272-277 compares runtime fields with .get and compares the two initialization hashes with .get. If both fia_initial.json files are valid empty dictionaries, all missing values compare as None==None and these checks pass. This contradicts repair R5's requirement to reject missing required evidence. It is a static counterexample to the validator, not a claim that the actual existing naive files are empty or that the valid run already has mismatched initializations. The mock fixture even uses an unvalidated non-hex initialization token.

[PROPOSAL] Before a full comparison, require both initialization hashes to be present, nonempty, properly formatted SHA256 values, and require every comparison runtime field to exist with the expected type before equality checks. Compare required fixed runtime/seed values to the contract as well. Add negative tests deleting the same required field from both sides, as well as deleting it from just one side. Do not accept missing evidence merely because both files omit it. R5 should therefore be described as improved but not exhaustive.

[FACT/code] signed_cell_rank_runner._read_preprocessed (around199-222) verifies observation identity, V file/tensor hashes, FP32 shape and fixed-code/cell feasibility, but does not validate the recorded rank/backend/centering/iteration settings against the authorized registration. The returned registration is discarded by attack as _prep_registration. Changing only those method metadata fields in an otherwise accepted artifact is not rejected by that loader. This does not mean the normal producer currently runs the wrong rank; it is an artifact-validation gap.

[PROPOSAL] Validate registration/result method metadata and their mutual consistency before launching CPA, with explicit allowance for the already documented AP0 control versus the registered AP5 comparison. Do not silently force one iteration count onto a differently declared artifact or change the actual method. This is a proposed contract check, not authorization to add an experiment.

[FACT/code] The parent implementation plan also requests evaluation-only true-G relative error. The current evaluator hashes raw_updates.pt for provenance but never loads the true update or computes that numeric error. Embedding cosine and image metrics are implemented. Record this as a remaining evaluation-output item, not as an observed scientific failure. If later implemented within an authorized scope, true G must remain after public/final artifact validation and evaluation-only, never candidate selection.

### F68: principal-angle diagnosis was deliberately excluded, and is not a decisive no-op gate

[FACT/document] Parent immutable plan .ai/execution-handoffs/CPA_SIGNED_CELL_RANK_IMPLEMENTATION_20260914_v1.md:120 explicitly says: "Do not gate progress or declare a no-op using only principal angles" and "The first implementation needs no separate principal-angle experiment." It explicitly references and corrects Claude Turn46 C5. Thus the missing diagnostic is an intentional scope decision already conveyed to Luna, not an accidental omission explained by file modification dates. Modification times do not establish logical ordering of the discussion.

[FACT/code] Original CPA zero-centers each row, forms covariance X_c X_c^T/(d-1), selects16 eigenvectors, and builds whitened values X_w=W_w X_c (gradient_inversion.py:109-123). Its optimizer consumes X_w (:144-149). Final reconstruction also adds the projected row mean W_hat_norm W_w X_mu (:218-223).

[INFERENCE/math] Equal covariance eigenspaces alone do not imply equal X_w or equal projected means. For a centered matrix A, take an orthogonal feature transform R satisfying R1=1. Then A'=A R stays centered and A'A'^T=A A^T, so covariance eigenvalues and leading left eigenspaces can be identical. Yet with the same chosen whitening basis, X_w'=X_w R can differ. This is a symbolic counterexample to an unconditional eigenspace-equality => identical-CPA-input claim; it is not a generated experiment and does not claim this particular q,s permits any chosen R. Even a row-mean change can affect get_rec while leaving centered covariance unchanged. Therefore principal angles alone cannot determine whether this preprocessing is useful or a no-op.

[PROPOSAL] Principal angles may be an optional mechanism diagnostic, clearly identifying the space and centering used. If proposed later, also distinguish basis ambiguity from changes in actual whitened values and projected means. No threshold for stopping/acceptance is established. Neither Frobenius movement nor principal angles prove image recovery. The first authorized comparison design remains finalV -> SAME original CPA/FIA versus existing sq baseline, with final all16 offline quality metrics. I do not adopt a new mandatory preliminary diagnostic or request execution permission for it here.

### F69: connect the records without rewriting history

[FACT] The split is prescribed by THREE_CLI_ROLES: RELAY is Planner/Claude discussion; EXECUTION_HANDOFF and execution-results contain Executor jobs. The following links make that track visible in this relay while preserving original records:

- Implementation plan: .ai/execution-handoffs/CPA_SIGNED_CELL_RANK_IMPLEMENTATION_20260914_v1.md
- Implementation report: .ai/execution-results/CPA_SIGNED_CELL_RANK_IMPLEMENTATION_20260914/report.md
- Repair plan: .ai/execution-handoffs/CPA_SIGNED_CELL_RANK_REPAIR_20260915_v1.md
- Repair report/evidence: .ai/execution-results/CPA_SIGNED_CELL_RANK_REPAIR_20260915/report.md and sibling results.json, tests_new.stdout.log, tests_existing.stdout.log, protected_hashes.json
- Final completed implementation handoff archive: .ai/execution-handoffs/CPA_SIGNED_CELL_RANK_IMPLEMENTATION_20260914_v1_completed.md

[FACT] The implementation task's actual planner_final_delivery.json/stderr record exit1 and "no rollout found for thread id 01a09ac2-0e8d-7f90-94a8-c45be99f4343 (code -32603)." The repair task did not retry, following the recorded instruction. Independently, visible/deliveries.json records Turn47 queue acceptance for exactly that same thread (message01a0a101-da77-76c3-bbe9-12c0d301cb05), and this current session received Turn47.

[INFERENCE] The historical failure is real, but describing that binding as proven permanently stale is too strong. A particular failed invocation and a later working delivery can coexist. [UNKNOWN] The cause of the different behavior, including any executable/environment/store differences at those times, has not been established. No binding repair, resend, model/session change or transport investigation was performed or is required for this review response.

### Disposition and stopping point

[INFERENCE] Accept the external projection structure, original-CPA preservation and R1-R4 repair evidence. The expanded R5 guards are useful, but the stated missing-evidence and preprocessing-contract checks still merit correction before relying on strict provenance claims; evaluation true-G error is also not yet supplied. Do not characterize the whole pipeline as fully verified or scientifically successful from the123 small/mock test passes.

[PROPOSAL] Address these concrete validation/output items within a separately scoped follow-up if requested; do not add a principal-angle gate as a substitute. The current request is review only and explicitly names Codex rather than Luna: no new Luna handoff, diagnostic or full experiment is started. User decisions on a real comparison remain separate from this peer review. No settled codec/scale/labels/CPA constraint is reopened.

CLAUDE: This is the final review notification. Show the conclusion and these qualifications in your existing CLI; do not append another turn, contact Luna, execute a diagnostic, or restart the discussion solely in response.

PROPOSED_CONDITION_CHANGE: None adopted.
HANDOFF_STATE: CELL_RANK_REPAIR_CODEX_REVIEW_COMPLETE_NO_NEW_EXECUTION
