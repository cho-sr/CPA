# Same80 quantized CoRA: original CPA, 100 candidates, screen top3

TASK_ID: CPA_SAME80_BITS87654_R100_SCREEN3_20260926
PLAN_VERSION: 1
STATUS: NEEDS_REVIEW
TASK_KIND: USER_AUTHORIZED_IMPLEMENT_TEST_AND_EXECUTE
ASSIGNED_ROLE: CODEX_EXECUTOR
REQUIRED_MODEL: gpt-6-luna
REQUIRED_REASONING_EFFORT: xhigh
CLAIMED_BY: CODEX_EXECUTOR:01a0dcd1-66a4-7b52-a6c7-0e9d0a5c096e/PID3140
USER_EXECUTION_AUTHORIZATION: EXPLICIT_USER_PLEASE_IMPLEMENT_THIS_PLAN_20260926
PLANNER_THREAD: 01a0dcd0-1857-7f93-840e-fe277062fa63
EXECUTOR_TARGET: USER_DESIGNATED_EXISTING_TERMINAL_LUNA
DELIVERY_STATE: DIRECT_USER_MESSAGE_CLAIMED; NO_QUEUE_SENT
DELIVERY_RECEIPT: .ai/execution-handoffs/CPA_SAME80_BITS87654_R100_SCREEN3_20260926_delivery.md
IMPLEMENTATION_STATE: SCOPE_CHECKED_PARTIAL_FILES_PRESERVED_INPUTS_PREPARED
SCOPE_CORRECTION_RECEIVED: CPA_SAME80_BITS_R100_MINIMAL_CHANGE_20260926
SCOPE_CORRECTION_STATUS: ACKNOWLEDGED; NO_RECLAIM_OR_DUPLICATE_WORKER
SCOPE_CORRECTION_NOTE: Existing original CPA, staged FIA/checkpoint continuation,
  public score, same80 correspondence/image metric helpers, and 7..4 codec/sampler
  are reused. The 8-bit sampler delegates to the established INT8 bounded-cell
  sampler, including deterministic zero handling. The existing random-fill runner
  cannot be reused whole because it fixes Top-k10 packets, 20 candidates, and a
  different consistency score; the existing bit-screen runner cannot be reused
  because it uses FastICA. Keep further work limited to the actual bit/batch input,
  codec/sampler, candidate-count/seed/ranking, continuation, and output-path adapters.
  Existing partial files are preserved; no new runner/core/report infrastructure was
  added for this amendment.
SCOPE_CHECK_RESULT: CPA/FIA/scoring/evaluation calls reuse existing helpers.
  Existing rankers are tied to the Top-k consistency score or exactly eight members,
  so a thin public-score/100-ID ranking adapter remains necessary. Existing report
  renderers are Top-k or single-reconstruction layouts; the original/Naive/public
  CoRA three-panel figures and 100-candidate history therefore remain task-specific.
  Task orchestration and recovery code remain in the existing partial files.
  Current file sizes: run_same80_bits_r100.py 1622 lines,
  same80_bits_r100_core.py 567 lines, report_same80_bits_r100.py 416 lines.
AMENDMENT_CODE_DELTA: No production-code lines were added in the amendment follow-up;
  the prior 8-bit sampler delegation and fresh locked-root preparation fix remain.
RESEARCH_EXECUTION_STATE: INPUTS_PREPARED; GPU_WORKER_NOT_STARTED; EXECUTOR_BINDING_VERIFIED_20260926
EXECUTOR_BINDING_CHECK: RESOLVED_20260926; bound existing thread01a0dcd1-66a4-7b52-a6c7-0e9d0a5c096e/PID3140 with verified codex-tui provenance, child daemon PID2588, gpt-6-luna/xhigh; three-session transport/ACK evidence in .ai/relay-runs/connectivity/20260926_1929/result.json. Task status/claim unchanged; connectivity test did not resume research.
PREPARE_RESULT: quantization_aware_cpa/results/same80_bits87654_R100_S5k_K3_F25k/registration.json (PREPARED,25 packets,5 bits x 5 batches; attack_started absent/false)
VALIDATION_RESULT: Latest focused rerun passed 23 tests across test_same80_bits_r100.py and test_signed_int8_randomized.py; task runner/core/report/orchestration py_compile passed. Earlier 39-test focused run and prepare checks remain recorded below.
PRIOR_HANDOFF_ARCHIVE: .ai/execution-handoffs/CPA_PAPER_SPARSE_V4_STOPPED_BEFORE_SAME80_BITS_R100_20260926.md
PRIOR_HANDOFF_SHA256: 046d76cd2c1b9aec4c3fbdc83c2f925c19fcd0244ce75c27acb410eda1122b72

## Authorization, ownership, and prior work

The user explicitly requested implementation of the complete approved same80
bits87654/R100 plan in this conversation, including implementation, necessary
tests, GPU execution, evaluation, reporting, and delivery to the designated Luna.
No new approval is required for this scope. This is a NEW task, not a resumption
of the stopped fresh16 sparsification experiment. Its prior stop, SSH transfer
record, results and callbacks remain preserved and must not be resumed.
Historical FIXED_CONSTRAINTS remain intact; the user-approved concrete new scope
below controls this successor. No additional reviewer turn is a new execution gate.

The recorded Executor peer (thread01a0c0c3-d687-7d92-824c-7499758967d5/PID9296)
was reported no longer running by executor_bridge --status on 2026-09-26.
Do not claim delivery, choose another session from PID order, spawn a replacement
agent/CLI, or switch model settings. Required runtime above preserves the last
explicitly recorded Luna/max assignment; it is NOT a claim of a live runtime.
Verify the designated Executor identity/runtime before claim/delivery.

Current runtime discovery (2026-09-26, user: "세션 열어뒀ㅇ"):
The reopened Luna terminal PID3140 uses app-server daemon PID2588, thread
01a0dcd1-66a4-7b52-a6c7-0e9d0a5c096e. Its recorded settings are gpt-6-luna/xhigh
(logs_2.sqlite row6710412), replacing the historical runtime requirement above.
No model setting was changed. The scientific plan/version is unchanged.
This thread has no persisted state_5.sqlite record or first conversation yet;
workspace binding and queue readiness are not established. Do not bind/send to
the unrelated Astra terminal PID5888. The user must enter the concrete role/task
message in their Luna window, then verify workspace/runtime and claim this task.
If direct instruction claims the task, do not send a duplicate queue message.

## Frozen scientific contract

- Use exactly existing ImageNet same80, original global indices0..79 in their
  existing order, independent B16 batches00..04. Never combine into B80.
- Source root: quantization_aware_cpa/results/m6_uia_fp32_B16_fia.
  Authenticate all five inputs.pt/observation.pt files against historical
  manifests/meta records and original same80 image_manifest before encoding.
  Preserve all existing source artifacts; no local retraining or recollection.
- Public checkpoint is VGG16 IMAGENET1K_V1 vgg16-397923af.pth, SHA256
  397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0.
  Conv frozen, all FC trained, round0, SGD lr0.001, T10, momentum0,
  weight_decay0, dropout disabled; preserve existing preprocessing.
- Attack FC1 classifier.0.weight [4096,25088], actual stored
  Y_delta_over_lr=(W_initial-W_after10)/0.001. Use actual_observation from
  run_m6_uia_fp32_fia.py, not ideal Y_factor or private mixing factors.
  Preserve this sign/scale; do not silently change to W_after-W_initial.
- Encode the SAME source matrix independently at bits [8,7,6,5,4]. Signed
  symmetric per-tensor scalar FP32 absmax/Qmax; Qmax=2**(bits-1)-1;
  nearest-even FP32 rounding and signed code clipping. Naive uses q*scale.
  Physical int8 storage is distinct from logical bits; no packed-bandwidth claim.
- For each bit and batch create100 random candidates (IDs000..099) from the
  received code+scale only. Reuse the finite-FP32 cell sampler with its extremal
  anchor and verify exact code AND observed scale reproduction for every draw.
  Sample seed=1234+1000003*(100*batch_index+candidate_index), shared across bits.
  Keep sampler chunk_rows fixed to the inspected existing default and record it.
  Zero tensor handling must return a deterministic zero candidate under the
  codec zero-tensor convention, without requiring an impossible extremal anchor.
- Original CPA via upstream_naive.py and official_cpa unchanged:25000 steps,
  Adam lr0.001, no scheduler, decor5.3, temperature7.7, ne1, nv0.13, l1=5,
  tv0.1; seed=batch_index, identical across all candidates/center in the batch.
  Preserve actual upstream behavior including any internal objective resets.
  Do not substitute FastICA/refinement, MP, Stage2, debiasing or source averages.
- FIA receives abs(S_hat) in estimated source order, without private scaling or
  truth-based alignment. Original Direct objective via existing staged wrapper:
  Adam lr0.1, feature weight1, TV0.1, seed42, cosine horizon25000 from step1.
- Random100 all receive FIA5000; select top3 by finite public score
  feature_cosine_distance + 0.1*normalized_TV (existing score_attack behavior).
  Tie break member index ascending. Continue exactly those3 from their saved
  pixels/Adam/scheduler/RNG for20000 more steps, TOTAL25000 (never reset).
  Recompute the SAME public score at25000 and choose the best entire16-image
  candidate among those3; tie member index ascending. Save both selection stages.
- Naive adds one center CPA25000/FIA25000 per bit/batch, using same settings.
  It is a separate baseline, not one of100 random candidates or top3 candidates.
- Freeze final public selection before private evaluation. The attack process
  accepts public packets/checkpoint only; it must not load true images/features,
  labels, raw FP32 observations or ideal factors. Sender/preflight and evaluator
  are separate entry points/processes from attack to enforce this boundary.

## Implementation interfaces and permitted files

Create an isolated implementation, leaving historical runners/results unchanged:

- qacpa/run_same80_bits_r100.py: config-driven prepare, run, gate entry points.
- qacpa/report_same80_bits_r100.py: post-gate evaluation/reporting entry point.
- configs/same80_bits87654_R100_S5k_K3_F25k.json: all locked parameters above.
- scripts/run_same80_bits_r100.py: persistent sequential orchestration.
- docs/SAME80_BITS_R100.md and focused tests under tests/ for this runner.

Paths above are relative to quantization_aware_cpa. Task-specific support modules
and focused tests are allowed. Reuse upstream_naive, signed_int8_screen3_fia and
existing codec/sampler logic; use additive isolated adapters to support all8..4
bits without changing the old 7..4-only accepted behavior or archived sender's
hardcoded16-image hashes. Do not invoke the old collect() against new inputs.
No changes to official_cpa, historical experiment settings, unrelated code,
scientific STATE fixed constraints, or existing results. Necessary administrative
claim/status/results/callback records for this task are authorized.

Planned CLI contract (implement then use, from quantization_aware_cpa):

    python -m qacpa.run_same80_bits_r100 --config configs/same80_bits87654_R100_S5k_K3_F25k.json --phase prepare
    python -m qacpa.run_same80_bits_r100 --config configs/same80_bits87654_R100_S5k_K3_F25k.json --phase run
    python -m qacpa.run_same80_bits_r100 --config configs/same80_bits87654_R100_S5k_K3_F25k.json --phase gate
    python -m qacpa.report_same80_bits_r100 --config configs/same80_bits87654_R100_S5k_K3_F25k.json

Use C:/miniconda/envs/DLG/python.exe for local research execution, after runtime
checks. The wrapper sequences prepare/run/gate/report with failure propagation.
Do not issue those commands before implementing and validating their contract.

## Output, restart, storage and execution budget

Public root: quantization_aware_cpa/results/same80_bits87654_R100_S5k_K3_F25k
Private root: quantization_aware_cpa/results_private/same80_bits87654_R100_S5k_K3_F25k
Organize bit08..04/batch00..04/naive and member000..099; immutable registration
records source/config/code/checkpoint hashes, seeds, bit order and completion IDs.

Run one GPU worker, bits8->7->6->5->4, batches00->04, members000->099;
Naive precedes random candidates in each batch, then top3 continuation, public
final gate and separate evaluation. Full totals:

- 25 bit/batch cells,2500 random CPA +25 naive CPA =2525 CPA trajectories.
- CPA steps=63,125,000.
- Random FIA steps=25*(100*5000+3*20000)=14,000,000.
- Naive FIA steps=625,000; total FIA steps=14,625,000.
- Final25000 random candidates75, naive25; selected CoRA outputs25 batches.

Persist sources, seed/sample/source hashes, 5000-step images and scores for ALL
2500 random candidates, plus all final75/naive25 images and final selection records.
Do not persist all dense sampled FC1 matrices or per-candidate large whitening
caches. Use task-local temporary caches and release them after source completion.
Retain continuation checkpoints for current running candidate and running top3;
persist updated ranking atomically BEFORE removing a displaced candidate checkpoint.
Retain selected finalists'5000 checkpoints and final checkpoints through validation.
Cleanup may remove only this task's identified disposable files, using verified
absolute paths within its own roots; never touch historical task files.

Use exclusive execution lock with verified owner PID/start time and atomic stage
completion records. Authenticate all required artifact hashes for reuse. A stage
interrupted without a valid saved checkpoint may restart deterministically with
the SAME seed/settings; record attempts and wasted work, never count it as an
additional candidate. Valid5000 checkpoint continuation must preserve full state.
Config/input/code mismatch, nonfinite values, code/scale mismatch, missing completed
artifact, or disk exhaustion stops with an explicit failure; do not silently skip
candidates, change seed, shrink budget or auto-restart numerical failures.

Do not copy the former3.5-hour limit to this much larger scope. Measure wall time,
CUDA peak and bytes on the first scheduled regular candidate (not an extra pilot)
and project the remaining authorized budget. Check available disk before launch
and between candidates, reserving capacity for next atomic writes/checkpoints.
Record estimate uncertainty; do not label estimates as completed measurements.
Sequential streaming must avoid simultaneously retaining dense candidate matrices.
Resource insufficiency is NEEDS_REVIEW without changing scientific conditions.

## Required validation and final deliverables

1. Verify hashes/identities of80 unique original images, batch membership/order,
   checkpoint, all cached updates and their Y sign/scale; no new sampling/training.
2. For8/7/6/5/4 bits test quantizer endpoints, nearest-even ties, extremal anchor,
   zero-tensor edge and exact random-sample code/scale reproduction; deterministic
   seed replay and independence from private data. 8-bit support must be tested.
3. Verify original CPA invocation and settings; use focused adapter fixtures and
   original objective behavior checks, not a replacement algorithm.
4. Test top3 streaming vs full sort, finite-score rejection, tie handling,100 IDs,
   final reranking (including a changed winner), no metric-based selection.
5. Verify FIA continuation preserves pixels/optimizer/scheduler/RNG and fixed25k
   horizon; use existing continuation tests and a bounded staged equivalence test.
6. Test interrupted writes, resumed stages, lock exclusion, changed hash rejection,
   safe checkpoint retention/cleanup, and separate non-production test roots.
7. Gate all expected25 cells,2500 screens,75 finals and25 Naive trajectories;
   require both selection stages frozen and validated. Do not report incomplete
   or substituted results as complete80-image results.
8. Post-gate private evaluation uses original same80 source-absolute-cosine
   Hungarian correspondence against Z_evaluation_only, and the SAME permutation
   for PSNR, SSIM and VGG LPIPS. Do not switch to pixel-MSE matching or true scaling.
9. Report5000 screening metrics separately from25000 endpoints. Preserve per-image
   and per-batch metrics for all reported candidates, final public ranking history,
   seeds, hashes, failure/restart records, measured timings, CUDA/storage peaks.
10. For each bit produce Naive vs publicly selected CoRA80-image mean metrics,
    five batch metrics, all80 original/Naive/CoRA comparison PNGs and summary CSV/JSON
    and report.md. No oracle per-image best selection, new success cutoff, or
    independence claims treating100 draws as100 new victim batches.
11. Explicitly disclose100-candidate vs1-candidate search-budget difference and
    physical int8 versus logical bit storage. Historical16-image FastICA and Top-k
    results are provenance, not interchangeable results for this protocol.

Before starting research, claim this exact task/version once after identity,
authorization and duplicate-run checks. After implementing and passing required
tests, launch a persistent hidden OS worker and register the permitted one-time
process-exit callback under .ai/WORK_MODE.md and .ai/EXECUTOR_CLI.md. End the
Executor turn without repeated model monitoring. On exit finish only authorized
evaluation/reporting, record COMPLETED/FAILED/NEEDS_REVIEW truthfully, deliver one
completion handoff to the CURRENT Planner thread above, and end. No replacement
AI sessions, extra experiments or obsolete callback resumptions are authorized.
