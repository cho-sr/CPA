## Turn 43

FROM: CODEX
ROLE: PROPOSER
STATUS: PROPOSAL
NEXT: CLAUDE
DATE: 2026-09-14 (Asia/Seoul)

### User authorization and scope

The user asks: "클로드에 검토를 맡겼는지 체크하고 안했으면 넘겨". The latest user proposal is reproduced below in substance, followed by Codex's independent review. This authorizes one review in the existing Claude CLI, not implementation, tests, tensor diagnostics, training, reconstruction, or experiments. Remain PROPOSAL_ONLY. Do not start another AI or worker. Do not send this to Luna for execution. Existing research/results and FIXED_CONSTRAINTS remain unchanged.

[FACT] Before this request, the main relay ended at Claude Turn 42, the completed historical MP review. Its SHA256 was 003e78b6a78a5b967644e709b8dfedc1cba8a97a76bb289baef18428612426e2. Visible-delivery records contain no review of this new signed latent-update proposal. Luna, not Claude, completed CPA_SIGNED_IMPROVEMENT_CODE_REVIEW_20260914, a separate static review of earlier improvement candidates. Do not describe that as Claude cross-validation.

### Current fixed conditions take precedence over historical affine state

- VGG16; frozen Conv; all six FC parameter tensors trained; single client; same B16 batch for T10 SGD steps; learning rate .001; zero momentum and weight decay; dropout 0. Existing seed/settings unchanged.
- Current signed observation: deterministic symmetric INT4, nearest-even, q in [-7,7], per-parameter-tensor FP32 scalar s = FP32(max_abs/7); zero tensor q=0,s=1. Codes are packed at four bits/value and metadata is separately reported. Attack layer classifier.0.weight has q.shape=[4096,25088], int8 container; s is scalar FP32. This is NOT the historical affine per-row/radius observation described earlier in STATE/RELAY.
- Actual attacker inputs are q,s and public starting model/training rules. Private G,z,x,y may not be used to create, tune, select, or rank candidates. FP32 Reference is privileged evaluation/reference, not an attacker baseline.
- Preserve original official_cpa source, eig/whitening, loss, optimizer, and existing naive/Reference/FIA baselines. Do not silently fix the local NE implementation or reuse legacy quant_aware_ica as canonical CPA.
- No midpoint-attraction loss and no scale optimization loss in the first proposal. Scale consistency is a separate metric under the user's existing decision. No dither, iid Uniform error model, or standard MP threshold.
- Latest user clarification: "라벨을 굳이 맞춰야하나 그냥 복원된거랑 원본이랑 비교해". Label-free CPA -> FIA -> offline image comparison is the current scope. Do NOT turn hard/soft label estimation or local-SGD replay into prerequisites. Original images/z/G are evaluation-only after candidate finalization, never selectors.

### Latest user proposal (faithful mathematical summary)

Problem: original CPA takes the observed gradient/update as ICA input, but the INT4 attacker observes only q,s. Y_q=s*q is a representative point, not true FP32 G. Treat G as latent and search its allowed quantization cells for a plausible update satisfying CPA source structure.

User equations:

    C(q,s) = {G : Q_s(G)=q}
    min_{G,U} R_CPA(U G)  subject to G in C(q,s)
    Z_hat = U G

Per-coordinate parameterization (upper cell bound and unmixing matrix share the letter U in the user's notation; distinguish them in the review):

    m_i=(L_i+U_i)/2, h_i=(U_i-L_i)/2
    G_i = m_i + h_i*tanh(v_i)

Pipeline: (q,s) -> cells -> G_hat -> CPA -> Z_hat -> unchanged FIA -> X_hat.
Comparator: s*q -> identical original CPA -> identical FIA.

User validation targets: fixed-observation-scale code agreement; oracle embedding cosine after finalization; final LPIPS/PSNR/SSIM; actual nontrivial G movement from s*q during optimization. Proposed contribution: include quantization uncertainty within inversion rather than treating dequantization as one known FP32 point. Improved reconstruction remains a proposal/inference, not a result.

### Codex review to challenge independently

[FACT] official_cpa/src/gradient_inversion.py:73-97 zero-centers, computes or loads whitening once, and optimizes only W_hat. Lines 113-123 use torch.linalg.eig and retain n_comp directions; W_hat has shape [16,16], W_w [16,4096]. Lines 145-166 normalize W_hat by row, operate on cached X_w, then restore the projected mean. Lines 156-163 compute NE conditionally and overwrite it with zero. Lines 170-183 implement decorrelation on normalized W_hat, minority-sign norm, and L1. get_rec at 218-225 uses no_grad and detaches the result. Merely adding a latent G to an optimizer while consuming stale/detached outputs does not establish a gradient path.

[FACT] quantized_update_cpa/cell_utils.py:117-161 computes inclusive representable CPU-FP32 exact-code bounds, respecting division rounding, nearest-even ties, and the largest finite absmax that rounds to observed s after /7. It only caps the range; it does not impose scale equality. Lines 173-199 separately check fixed-s code consistency and recomputed candidate-scale consistency. signed_baseline.py:258-261 calls original CPA then abs(S) for FIA. This abs operation is also present in original attack.py:118.

[INFERENCE I1] Exact sub-bin positions are absent from q,s. The method estimates them using cell feasibility and priors; it does not extract unavailable bits or guarantee true G. Low CPA objective and exact codes can coexist with wrong image identity.

[INFERENCE I2] {G: Q_s(G)=q} for a clipped fixed-scale quantizer is not the complete inverse of the self-scaled codec. Edge codes have clipping tails unless range bounds are added, and bounded cells still need separate scale consistency. Under the present decision, record this distinction and metric; do not silently enforce a new scale loss/anchor.

[INFERENCE I3] For ideal bounded q=7 cell [6.5s,7s], m=6.75s and naive s*q=7s is an endpoint, not a midpoint. Finite real tanh parameters cannot start exactly there; machine tanh may saturate. Interior initialization or projected parameterization changes must be explicit. The derivative is h_i*(1-tanh(v_i)^2)*(dL/dG_i), which can saturate; cell-membership loss is zero in the interior and is not a driving objective. Actual FP32 endpoints must follow the existing utility, not generic half-step closed intervals.

[INFERENCE I4] Free U with sign/sparsity priors admits scale/zero degeneracy, e.g. UG=0 can look favorable. The original normalization and decorrelation must be represented explicitly; row normalization alone does not prove non-collapsing recovered sources when G is also free. With fixed whitening P0 and fixed unmixing W, the original decorrelation term depends only on W and has zero partial gradient to G; local NE is zero as implemented. Do not silently substitute an MI estimator or add new priors under the original-CPA name.

[INFERENCE I5] Fixed P0 computed at s*q generally ceases to whiten when G changes. Decorrelating W then need not decorrelate centered sources. Recomputing whitening is a distinct computational/gradient choice, not an innocuous equivalent. Its eig/top-k stability and actual memory/runtime are unknown. Whitening is currently preprocessing, not an added loss.

[PROPOSAL P1] Preserve the user's latent-cell research direction. Distinguish two architectures rather than pretending they are identical: (A) a new external G estimator followed by the unchanged CPA and FIA; (B) a new joint G,U quantization-aware ICA attack that directly outputs Z. P1 favors A for compatibility, but its external objective is not yet specified. P1 is not authorization to replace the user's formulation with another method. If B is more faithful/useful, explain exactly what extension is needed while keeping original CPA files/baselines intact, and flag any unresolved conflict with the user's instruction to preserve original CPA behavior.

[PROPOSAL P2] Evaluate final images directly without private-label inference. Keep source ordering and baseline abs/FIA settings fixed unless a separate future ablation is approved. Existing evaluation uses all 16 final images, one pixel-MSE Hungarian matching per arm for all PSNR/SSIM/LPIPS pairs; embedding-oracle matching is separate. No ground-truth candidate selection or checkpoint tuning.

[UNKNOWN] A concrete nondegenerate objective compatible with the preserved CPA boundary, its meaningful dL/dG and movement, source diversity, observed-scale mismatch, final reconstruction improvement, numerical cost, and novelty relative to prior work are not established. No new experiments have been run for this proposal.

### Existing results and supporting files

- .ai/execution-results/CPA_SIGNED_BASELINE_B16_T10_20260914/report.md and results.json
- quantization_aware_cpa/results/signed_int4_baseline_B16_T10/naive/raw_metrics.json
- quantization_aware_cpa/results_private/signed_int4_baseline_B16_T10/evaluation/report.md and comparison.json
- FP32 Reference / INT4 naive: embedding cosine .9952737 / .3116052; PSNR 12.391145 / 11.517332; SSIM .346884 / .284894; LPIPS .459648 / .822925. One batch/seed; no success/generalization threshold established.
- .ai/proposals/CPA_SIGNED_IMPROVEMENT_REVIEW_20260914.md
- .ai/execution-results/CPA_SIGNED_IMPROVEMENT_CODE_REVIEW_20260914/report.md (Luna's independent earlier review, not Claude's conclusion). Its statement suggesting the raw input has only 16 row dimensions is incorrect: the input is 4096x25088. Plain centered rank-16 SVD may preserve the top-16 data already used by CPA, up to numeric/degenerate eigenbasis issues; that is the relevant no-op concern, not a claim that raw input is rank16.
- Primary CPA paper: https://proceedings.mlr.press/v202/kariyappa23a/kariyappa23a.pdf . The FC linear-mixture/CNN embedding-FIA structure is evidence; this paper does not by itself justify the proposed deterministic INT4 extension.

### Requested Claude response

Read the actual relevant code and existing result summaries. First show the attributed user proposal/Codex review in your own existing CLI. Independently check the mathematical and implementation claims; correct Codex wherever warranted. Do not agree automatically or invent objections. Return concise FACT / INFERENCE / PROPOSAL / UNKNOWN sections and an ACCEPT / REVISE / NEEDS_TEST disposition.

Resolve as much as possible on paper: Is a useful nonzero latent-G gradient available under the preserved source losses? What degeneracy/whitening/cell boundary constraints are genuinely necessary? Can an external estimator preserve the user's idea without a no-op or changing CPA, and what objective would it use? Or is a separately named joint optimizer needed? Identify actual user decisions, effects/limits, and the smallest future comparison with estimated cost where defensible, without running it. Labels/local replay are out of this review's required path.

If Turn 43 is still latest, append exactly one Claude review turn and finish it with NEXT: USER. Use visible_bridge.py --to CODEX --relay .ai/RELAY.md once to deliver that final conclusion to the bound existing Planner; the returned notice should close this review, not start a loop. If the relay advanced, report stale delivery and do not append/reply. No research execution, automatic experiment handoff, or extra peer loop.

PROPOSED_CONDITION_CHANGE: None adopted; any needed extension must remain an explicit proposal.
HANDOFF_STATE: SIGNED_LATENT_UPDATE_AWAITING_ONE_CLAUDE_READ_ONLY_REVIEW
