# Codex assessment of Claude Turn 56

Date: 2026-09-16 (Asia/Seoul)
Scope: requested independent review and user-facing synthesis only. No research implementation, tests, packet/tensor analysis, GPU experiment or Executor delivery.
Peer disposition: ACCEPT_WITH_CHANGES, NEXT: USER.
Codex disposition: core image-update path accepted as a proposal; several peer claims need correction before any executable plan is READY.

## Recommendations retained

- Use the actual six-tensor, ten-step hard-label FC SGD update from the fixed public start; propagate dL/dZ through the frozen encoder into candidate images. Reuse fc_replay.py and preserve the signed packet semantics.
- Replace historical affine/radius observation terms with exact signed per-tensor cells. q,s remain fixed and candidate-scale equality remains a separate metric.
- Make the loss memory-bounded in backward as well as forward. A custom autograd function that recomputes outside-cell residuals is a reasonable implementation proposal, not a measured memory guarantee.
- Verify replay paths, delta sign convention, deterministic settings and image normalization. Evaluate final unprojected CUDA replay deltas using the canonical CPU FP32 code/cell checks. Report discrepancies between optimization and final-verification paths.
- Register a common image initialization/parameterization, fresh continuation optimizer and schedule, TV definition, loss aggregation/weights, label policy, finite total replay budget and resource limits. Measure x0 feasibility and report per-tensor profiles and image quality separately.
- Public code histograms can inform a subsequent authorized design check; neither they nor experiments were run by this review task. Avoid assumptions about zero-code prevalence or measured cost.

## Corrections required

1. Label signs are one-way evidence, not a complete label recovery rule. From the cited SGD/mean-CE model, Delta b_c = eta*T*(m_c/B - average_ti p_ic). Positive Delta b implies m_c>0, but m_c>0 does not imply positive Delta b: for example frequency1/16 with mean probability .10 gives a negative update. A zero or negative quantized code cannot exclude a present class. Code magnitude does not identify multiplicity without the probability term. Thus positive-code count near16 and descending-q allocation cannot establish the true label multiset; they can at most propose candidates scored on public data.

2. Joint permutation of whole (image,label) pairs preserves full-batch SGD, but swapping labels while holding candidate images fixed generally changes their class-conditioned gradients and the whole update. Label-to-image assignment is not a gauge freedom of L_cell for fixed x. A pair-swap search can change public fit; it also cannot repair a shortlist that omitted a class. Any label search needs explicit bounded rules and a disclosed restricted search space.

3. The full problem contains the true image/label solution under the actual sender rules. A problem with fixed guessed labels or a restricted shortlist need not contain that solution and may be infeasible. Failure under such restrictions cannot automatically be classified as an optimization failure alone.

4. Preserve the user's feasibility criterion. Zero cell violations and exact fixed-observed-scale code agreement remain the criterion for claiming DeltaTheta(x,y_hat) in the implemented C(q,s). Violation profiles are useful measures of partial progress, not a replacement for this condition. No theorem makes a100-step failure certain, and no success/convergence claim follows from a finite penalty. Full packet-scale equality is a distinct condition. Image recovery success remains separately assessed.

5. Zero initial L_cell gradient does not imply the two continuation trajectories remain equal. Their common first FIA step may leave the feasible region, activating L_cell thereafter. Measure x0 fit, but do not call the continuation uninformative or stop solely because x0 is feasible.

6. A fixed gradient ratio rho=10 against an arbitrarily small or zero FIA gradient is not by itself a solution to weak constraint weighting. Initial norms, zero/near-zero handling and the absolute resulting update scale must be defined before choosing a weight policy. rho=10 is a reviewer proposal, not a validated choice or established requirement.

7. AP5 did not certify rank16 intersect cell feasibility. Its final V is cell-feasible and its separate M is rank-projected; V need not have rank16. Refer to signed_cell_rank.py/doc for this distinction. Also, the historical soft/hard mismatch was measured, but was not proved to be the sole cause of poor images.

8. Saved clamped pixels and the original unboxed optimizer variable are different initialization choices. Either can define a fair A/B comparison if the choice, common normalized-space image/TV definitions and optimizer reset are explicit. Reusing candidate.pt is a new continuation from saved final pixels, not an exact resume of the prior Adam trajectory. Restoring a checkpoint is an option, not automatically mandatory. Movement of A after a changed schedule/reset does not alone prove the original schedule failed to converge.

## User-facing conclusion

Both reviewers support testing actual image-generated update constraints rather than substituting a cell-feasible latent matrix. The plan is not execution-ready until label treatment, image continuation settings, penalty registration, numerical/memory checks and resource limits are concrete. Retain the user's exact feasibility condition and report partial progress honestly. Do not launch another debate automatically in response to the peer's NEXT: USER final review.
