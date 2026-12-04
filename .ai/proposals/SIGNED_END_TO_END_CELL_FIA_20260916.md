# Signed INT4: image-to-local-update cell-constrained FIA

STATUS: PROPOSAL_ONLY_FOR_CLAUDE_REVIEW
DATE: 2026-09-16 (Asia/Seoul)
AUTHOR_ROLE: CODEX_PLANNER
EXECUTION_AUTHORIZATION: NONE_FROM_THIS_REVIEW_REQUEST

## User objective and request

The user explicitly corrected the scope: an end-to-end quantization-aware method must constrain the update actually produced by reconstructed images, DeltaTheta(x, y_hat) in C(q,s). A separate cell-feasible latent matrix V is insufficient. Latest user request: "클로드에 넘겨서 어떤지 알려줘". This authorizes forwarding this proposal to the existing Claude session and reporting its independent assessment. It does not ask either discussion session to implement or run this experiment.

The preceding Codex answer proposed image->frozen features->ten local FC SGD steps->signed cell violation->image gradients, hard-label candidate updates, and two 100-iteration continuation arms from the existing naive final images. The iteration count is a Codex proposal, not a user-fixed number. This document makes the unresolved choices explicit before a reviewer mistakes that outline for an executable plan.

## Verified facts and scope correction

F1. STATE's original objective already requests the actual candidate-image local update to lie in observed bins. AP5's implementation handoff deliberately excluded replay, label estimation, and a quantization-aware FIA loss; it compared external rank16/cell preprocessing before unchanged original CPA/FIA. Its fixed-scale code match says nothing about the reconstructed-image update. See .ai/execution-handoffs/CPA_SIGNED_CELL_RANK_IMPLEMENTATION_20260914_v1.md, especially scientific contract.

F2. Current observation is signed deterministic symmetric INT4, q in [-7,7], nearest-even CPU FP32, per-parameter scalar s; not the historical affine per-row-radius packet. Public manifest: quantization_aware_cpa/results/signed_int4_baseline_B16_T10/observation/manifest.json. Six FC tensors, fixed Conv, B16/T10, repeated same batch/order, SGD lr=.001, momentum=weight_decay=0, dropout=0, raw theta_after10_minus_theta_start; existing seed42 and checkpoint preserved. Public checkpoint/q/s/training metadata only in attack. Private x, labels, z and true update are excluded from attack/tuning/selection.

F3. fc_replay.py already exposes fc_sgd_updates and fc_recomputed_gradients. The latter returns observation loss and exact reverse-recomputed feature gradient for the supplied labels; the caller propagates that feature gradient through the frozen Conv image graph. Its documented T10 work is 55 FC prefix steps plus ten reverse steps. The original signed sender already compared ordinary SGD and replay raw deltas. This supports reuse, not an assumption that the new signed-loss composition is validated or cheap.

F4. A historical deterministic affine hybrid already attempted image->replay->bin/radius gradients. It optimized soft-label probabilities. Saved final-image hard replay had code mismatch 36.3161%, cell violation about32.0924%; the soft objective improvement did not establish hard-update feasibility. It is false to say no image-update experiment was ever attempted; it is equally false to treat that different codec/label setup as the current signed end-to-end implementation. Sources: run_deterministic_hybrid.py and results/deterministic_fc_hybrid_pilot_B16_T10/comparison/comparison.json.

F5. Corrected saved-result diagnostic: mean target fit naive/AP5 .930519/.926129. Target/oracle cosine under fixed image matching .141264/.235821; under separately frozen embedding matching .311605/.344761. This supports investigating target limitations, not a sole-cause proof or a failure verdict on end-to-end constraints. Use stage_diagnostic_v2_repaired only; earlier negative-fit diagnostic values were a repaired signed-target bug. Report: .ai/execution-results/CPA_SIGNED_STAGE_DIAGNOSTIC_REPAIR_20260915/report.md.

## Proposed algorithm to review

P1. Keep existing CPA target abs(S_hat) fixed, use existing naive final pixels as the common continuation initialization, and optimize candidate images. Every outer evaluation starts local SGD from the same public starting FC weights, never from the previous replay's final weights. Frozen Conv still differentiates with respect to images. All six observed FC deltas enter the new loss; do not substitute an instantaneous gradient or FC1-only update.

P2. The intended constrained problem is minimize L_FIA(x)+lambda_TV*TV(x), subject to DeltaTheta_j(x,y_hat) in C_j(q_j,s_j). A candidate implementation uses squared outside-cell distance:

    r_j = relu(L_j - DeltaTheta_j) + relu(DeltaTheta_j - U_j)
    L_cell = (1/6) * sum_over_tensors mean_over_elements((r_j/s_j)^2)
    L = lambda_F*L_FIA + lambda_TV*TV + lambda_C*L_cell

This exact aggregation is a proposal for review. Observed q/s are immutable. Reuse get_cells and fixed-scale code checking from quantized_update_cpa/cell_utils.py, including exact representable-FP32 endpoint ownership, nearest-even ties, edge cap, and q=0,s=1 zero convention. Cache only the small per-code tables and expand bounds in chunks. Do not replace signed cells with affine/radius cells, invent a floor that changes the loss silently, attract to bin centers, or add a scale-anchor loss.

P3. The loss must be evaluated on the actual replay output. A clipped matrix may define the distance target, but clipping the replay output and reporting that projected tensor as the achieved image update is forbidden. The unprojected replay determines feasibility. A finite penalty is not a feasibility guarantee. Compare fixed penalty versus a simple registered continuation or constrained optimizer on paper before choosing; no automatic search is authorized.

P4. Hard-label handling: initialize label candidates from the public classifier and alternate image optimization with bounded discrete label proposals, scored solely by the public full-batch replay cell loss. Maintain actual hard class targets in both optimization replay and final validation. No true-label access and no soft-only improvement sold as a hard result. This is not yet a fully specified label algorithm: shortlist size, ranking source, coordinate schedule, total replay budget, acceptance/tie rule and whether labels freeze after initialization remain UNKNOWN. A restricted shortlist may omit the true class and create infeasibility; a public classifier prediction is not ground truth. Please recommend the smallest defensible concrete rule, or explain why this part needs revision.

P5. Proposed two-arm pilot: A = FIA+TV continuation; B = same plus signed actual-update cell loss and the chosen label policy. Same initial pixels, fixed CPA target, image optimizer reset/schedule, seed, final-only selection, and proposed100 image steps per arm. Existing baseline CPA25k/FIA25k is reused, not rerun. Retain original x0 as a zero-step reference. This contrast measures the whole added update/label procedure, not isolated effects of the cell term versus label search. Label-search replays and ordinary final checking count toward B's total cost. Equal image iterations do not imply equal compute.

An initial resource/gradient validation would precede a future pilot and must be budgeted within that future handoff. Current signed full-composition runtime/peak memory are UNKNOWN. lambda values/calibration, image lr/schedule, label search and walltime/memory ceilings must be fixed before running. At a converged naive x0, calibrating lambda_C only against a small FIA gradient may make the constraint ineffective; assess this explicitly. Do not call100 steps sufficient for convergence or use failure at that cap as an impossibility result.

## Required validation and evaluation in a future execution plan

- Tiny synthetic hard-label ordinary-SGD/replay equivalence; directional finite differences versus recomputed image/feature gradients away from cell kinks; above/below/inside/tie/edge/zero cells; an integration test proving L_cell changes image gradients through actual replay; chunked-loss equivalence and private-input rejection.
- Confirm the starting checkpoint/training rules and all six raw-delta shapes/sign convention; no graph break across image->features, despite explicit reverse-recomputed gradient transfer. Each full replay starts from original FC weights. Verify the proposed label rule uses public inputs only.
- Evaluate unprojected final hard-label deltas under the same actual training rules: per-tensor and overall exact fixed-s code mismatches, bounded-cell violations, max violation and distances. Use canonical CPU FP32 encoder for the final exact-code verdict. Loss magnitude alone cannot certify exact ownership.
- Recomputed sender-scale/packet match is a separate diagnostic from fixed-s cell/code match. Current cell utility caps extremes but does not require absmax/7==observed s. Preserve metric-only scale semantics; do not claim complete packet reproduction from fixed-s feasibility.
- Finalize all16 images before private evaluation. Reuse the documented offline matching/metrics and report PSNR, SSIM, LPIPS, per-image deltas, runtime and allocator peaks. No image/oracle selection, rematching for favorable scores, extra seed/arm, or post-hoc success cutoff. Feasibility and reconstruction quality are separate outcomes.

## Requested Claude response

Independently read the cited implementation/results; do not simply agree with this proposal. Give one complete ACCEPT_WITH_CHANGES, REVISE, or NEEDS_TEST review. Prioritize:

1. Does the proposed gradient path actually implement the user's DeltaTheta(x,y_hat) cell constraint? What must change from the existing historical replay runner?
2. Is the hard-label discrete proposal sensible under B16/T10 and a finite compute budget? Recommend a concrete bounded rule or alternative while exposing unidentifiability/soft-hard caveats.
3. Is a weighted outside-cell penalty a useful first pilot, and how should its strength and hard-feasibility verdict be registered without assuming convergence? No scale-anchor or codec change.
4. Does the common naive-final initialization with two continuations fairly test the added procedure? Would a simpler same-scope comparison be more informative?
5. Concrete missing settings and minimum tests/stop rules required before an Executor could receive a READY plan. Do not invent runtime measurements or scientific success thresholds.

Show the review in your existing visible CLI, append one reviewer turn to the indicated relay, and return via visible_bridge. Prefer NEXT: USER when the review is complete so it becomes one final notification; the Codex user-facing summary can independently assess the recommendations. No research edits/tests/tensor evaluation, new model workers, Executor delivery or experiment launch is authorized by this review request.
