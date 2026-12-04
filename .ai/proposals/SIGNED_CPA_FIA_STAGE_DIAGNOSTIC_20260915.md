# Saved-result CPA/FIA stage diagnostic — revised plan after Claude review

PLAN_ID: SIGNED_CPA_FIA_STAGE_DIAGNOSTIC_20260915
PLAN_VERSION: 2
STATUS: PROPOSAL_ONLY
AUTHOR_ROLE: CODEX_PLANNER
REVIEW_REFERENCE: Claude Turn54 ACCEPT_WITH_CHANGES, plus Codex qualifications
REVIEW_INTEGRATION: A-D incorporated with geometric, matching and global-sign qualifications
PREVIOUS_VERSION: SIGNED_CPA_FIA_STAGE_DIAGNOSTIC_20260915_v1.md
EXECUTION_AUTHORIZATION: NOT_REQUESTED_FOR_THIS_NEW_DIAGNOSTIC
PROPOSED_CONDITION_CHANGE: None to original attack or codec

## 1. User request and known results

[FACT/user] The user requested "실험계획 구상후 클로드에게 넘겨". Claude returned Turn54 with ACCEPT_WITH_CHANGES. After Codex summarized the review and its qualifications, the user wrote "보안해줘".

[INFERENCE/scope] In this discussion, the last message is interpreted as "보완해줘": incorporate the review into the experiment plan. It does not explicitly request a security audit or a new diagnostic run. This version completes the plan revision. No implementation, tensor evaluation, tests, Executor handoff or background work is started. The completed previous evaluation remains completed. The unchanged v1 is archived with SHA256 acb8f14bdae1c6f69452e72bc042d8f91d7bbc57466db3790fed461d223a58d2; the reviewed relay snapshot is 9045e991945313565f9b523a5db3a8b9d4664d29d696a7b2ccce63f95f7e0b2e. Do not call this v2 a newly Claude-approved revision: Claude reviewed v1 and proposed the changes now incorporated.

[FACT/repository] .ai/execution-results/CPA_SIGNED_CELL_EVALUATION_REPAIR_20260915/report.md and quantization_aware_cpa/results_private/signed_cell_rank_B16_T10/evaluation_ap5/comparison.json record a completed comparison. Naive / AP5 cell-rank: embedding-oracle cosine 0.3116051623 / 0.3447613957; LPIPS 0.8229246028 / 0.7941681929; PSNR 11.5173321456 / 11.5045254289 dB; SSIM 0.2848939897 / 0.2816569652; true-G relative Frobenius error 0.7322295906 / 0.6336743394. Image metrics are mixed. No second seed/batch was tested.

[FACT/log] Last FIA log (iter24999) gives loss_fi=0.06948098540306091 for naive and 0.0738714337348938 for AP5. Direct.step defines this as mean(1-cosine(target_z,feature(S_hat))) before the optimizer update. Thus mean target-fit cosine at that logged state is approximately 0.9305190 / 0.9261286. This is NOT yet a fresh final-candidate diagnostic or a per-image measurement.

[FACT/code] official_cpa/src/feature_inversion.py:Direct.step boxes the normalized latent image, evaluates features, then applies its optimizer step. get_rec uses official utils.normalize(method='ds') to denormalize and clamp pixels to [0,1]. upstream_naive.run_upstream_fia obtains get_rec AFTER completing optimization. signed_cell_rank_runner and signed_baseline save these pixels in candidate.pt and keep target_z=abs(S_hat) in sources.pt. The VGG16 feature map is flatten(avgpool(features(normalized_image))), dimension25088, with the existing vgg16-397923af.pth checkpoint.

[FACT/evaluation] Image scores use a per-arm pixel-MSE Hungarian assignment, while published embedding cosine uses a distinct maximum-cosine Hungarian assignment. These mappings can differ. Example from existing JSON: naive source0 maps to truth7 for embedding but candidate0 maps to truth4 for image; AP5 source0 maps to truth7 but candidate0 maps to truth9. This difference is not itself a bug. It means per-source embedding and per-image scores cannot be joined by index while silently treating both truth IDs as equal.

[INFERENCE] The large logged target-fit versus oracle-feature gap supports examining recovered feature quality first, but comparing two differently defined aggregate cosines does not establish a causal bottleneck. The diagnostic must measure FINAL pixels and retain consistent identities before classifying the evidence. A good FIA target fit does not prove the target or image identity is correct.

## 2. Objective, hypotheses and limits

[PROPOSAL] A single saved-result analysis localizes feature errors for each of the same16 candidates in naive and AP5. No input/candidate/attack changes. It is a stage diagnostic, not an intervention proving that a component causes failure.

H_TARGET: Final images track their assigned recovered targets reasonably well, but those targets differ from true embeddings. This would support prioritizing preprocessing/CPA target recovery.
H_FIA: Recovered targets are closer to the relevant true embeddings than the final image features achieve, and final target fit is deficient. This would support investigating FIA fit/target realizability, without changing original FIA code.
H_MIXED: Assignment differences, heterogeneous sources, nonunique feature inversion, or defects in both stages prevent a unique stage attribution.

The first analysis cannot distinguish rank preprocessing from ICA separation within H_TARGET, prove that a target is realizable by an image, or establish a causal effect of the observed 7.14% scale drift. It also cannot isolate the causal effect of the existing abs(S_hat) adapter; the sign statistics below quantify its geometric change only. Those causes remain Unknown. No new scale constraint, MP threshold, joint G optimization or iteration sweep is part of this plan.

## 3. Fixed scope and artifacts

Use only already completed naive and AP5 cell-rank artifacts:
- quantization_aware_cpa/results/signed_int4_baseline_B16_T10/naive/{candidate.pt,sources.pt,registered_arm.json,result.json,fia_result.json}
- quantization_aware_cpa/results/signed_cell_rank_B16_T10/cell_rank_ap5/{candidate.pt,sources.pt,registered_arm.json,result.json,fia_result.json}
- existing public observation and sender/checkpoint binding
- existing evaluation_ap5/comparison.json with frozen image and embedding mappings
- bound evaluation_truth.pt for saved oracle z, only after offline provenance validation

Reuse the existing metric results and their matching. No new LPIPS/PSNR/SSIM computation is needed for this primary plan. No raw_updates.pt tensor deserialization is needed; reuse its already-computed error report as context only. Original x need not be consumed; labels must never be read/indexed/used. The existing truth file contains x/labels/z together, so deserialization may materialize them; disclose that honestly and consume only z. Do not claim the serialization loader physically omits labels unless that is actually true.

Preserve signed deterministic INT4 [-7,7], scalar FP32 per-parameter s=max_abs/7, original rounding/zero/edge semantics; VGG16 Conv frozen/FC trained, single-client B16/T10 seed42; raw delta theta_after10_minus_theta_start; classifier.0.weight [4096,25088]; AP5 uncentered rank16 gram_eigh and final-only selection; original CPA/FIA 25k settings and code/eig/whitening/loss/optimizer unchanged. Scale remains metric-only. No attacker access to oracle metrics, selection/ranking/tuning, replay, new seed/arm or reconstruction rerun. No private identity label is required.

## 4. Measurement definition and identity policy

[PROPOSAL] For each arm a and candidate/source index i=0..15:

- t[a,i] = sources.pt target_z[i], exactly abs(S_hat[i]) already supplied to FIA. Verify candidate and source ordering through generation code and manifest/fingerprint, not through a new oracle reorder.
- p[a,i] = saved candidate.pt pixels[i]. Check shape[3,224,224], finite values and [0,1] range. Do not resize, augment or apply another min/max normalization.
- h[a,i] = f_theta((p[a,i]-ImageNet_mean)/ImageNet_std), using the SAME frozen VGG16 features/avgpool checkpoint and eval feature path. Normalization occurs exactly once. This is forward-only evaluation of final pixels, not an optimization step.
- z[j] = bound saved oracle feature row j; verify [16,25088], metadata and matching encoder convention.
- pi_I[a,i] = candidate-to-truth assignment already frozen in image_metrics.per_image.
- pi_E[a,i] = source-to-truth assignment already frozen in embedding_oracle.per_source.

### 4.1. Input and encoder checks before measuring features (CHANGE C)

[PROPOSAL] Authenticate completed manifests and file hashes first. The current saved candidate schema is a dictionary with pixels in [0,1], produced by Direct.get_rec -> normalize(method='ds') -> the runner's pixels save. Bind that producer/source-hash evidence, the pixels key, shape[16,3,224,224], dtype, finite/range checks, and recorded source/candidate ordering. Range alone does not identify a normalization convention. Do not require an invented metadata field absent from the real legacy schema, retrofit metadata, or guess a convention when producer evidence is missing. Record a validation failure/Unknown in that case.

Normalize verified pixels exactly once with mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225), matching the original ImageNet utility. No additional clamp, auto-detection, augmentation or min/max renormalization is introduced; the saved pixels have already been returned through get_rec. Record this explicit contract in registered_plan.json.

Verify the full publicly known checkpoint SHA256 397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0 against the source/sender/oracle-z and completed arm metadata. Confirm the actual loaded feature weights match the features portion of that checkpoint (exact state-dict tensor equality or a consistently specified tensor hash) and that the forward is flatten(avgpool(features(input))). A filename or model class alone is insufficient. The model is frozen and in eval mode. Compare h with saved z only after the same checkpoint/feature definition has been established; do not regenerate z with a different model to force agreement.

### 4.2. Candidate chain and frozen assignment views

Primary candidate chain uses the same j=pi_I[a,i] throughout:

1. C_fit[a,i] = cosine(h[a,i], t[a,i]) — final FIA target fit, requires no oracle.
2. C_target_I[a,i] = cosine(t[a,i], z[pi_I[a,i]]) — target quality for the SAME truth as published image scores, evaluation-only.
3. C_image_I[a,i] = cosine(h[a,i], z[pi_I[a,i]]) — final image-feature quality for that same truth, evaluation-only.
4. Reuse that exact candidate/truth row's existing LPIPS, PSNR, SSIM, MSE. Join by explicit arm/candidate/truth keys, never by list position.

Keep published embedding-oracle results under pi_E separately; additionally report C_image_E=cosine(h,z[pi_E]) and C_target_E=cosine(t,z[pi_E]) for the same source-to-image chain. These are secondary assignment-sensitive diagnostics, NOT replacement image scores. Do not recompute a new best mapping of final h to truth, or choose whichever mapping yields a more favorable conclusion. Record agreement/disagreement of pi_I and pi_E and both full maps.

Within an arm, keep the 16 candidate/source chains fixed. Across arms, pair rows for image-metric deltas by the SAME truth ID under pi_I; never pair same-numbered ICA sources across arms as if source order were shared. Any comparison under pi_E is a separately named embedding-assignment comparison.

Report per-vector L2 norms and explicit finite/zero-norm flags. For a zero norm, cosine is undefined: JSON null plus reason; never an apparently successful zero/one by an epsilon convention. Preserve existing historical scores without overwriting them. New cosine calculations accumulate dot products and norms in float64 after the fixed FP32 feature forward. All32 candidates are retained, including problematic ones. Geometry checks below use a preregistered absolute numerical tolerance1e-10, which is a floating-point consistency tolerance, not a scientific success threshold. Store raw cosine values; clamp only excursions outside [-1,1] within that tolerance, recording the correction. Larger excursions/nonfinite values are numerical validation failures, not silently repaired scores.

### 4.3. Candidate-level geometric bounds and oracle closeness change (CHANGE A)

[PROPOSAL] For each valid candidate and each separately named frozen view pi_I/pi_E, let h,t,z be unit-normalized feature vectors for that SAME candidate/truth chain. Define a=cos(h,t), b=cos(t,z), c=cos(h,z). Report:

    radius = sqrt(max(0, (1-a*a)*(1-b*b)))
    lower = a*b - radius
    upper = a*b + radius
    interval_width = upper - lower
    interval_violation = max(0, lower-c, c-upper)
    oracle_cosine_change = c-b

[INFERENCE/math] These are the inner-product bounds obtained by decomposing h and z into their components along t and perpendicular to t. They are valid for each actual vector triple and avoid applying arccos to aggregate mean cosines. Within the numerical policy, c must lie in [lower,upper]. A violation indicates a calculation/join/numerical problem; do not report it as attack performance. If per-candidate angles are also displayed, use arccos of each valid individual cosine, never arccos(mean cosine) as a per-image or aggregate bound.

Optionally report normalized interval position (c-lower)/interval_width only when width exceeds the numerical tolerance. For a collapsed/near-collapsed interval use JSON null with DEGENERATE_GEOMETRIC_INTERVAL; preserve its bounds and actual c. Any undefined input cosine propagates null with its source reason.

Interpretation correction to Claude CHANGE A: position within this geometric interval is NOT by itself an oracle improvement test. The explicit delta c-b indicates whether the FINAL image feature is closer to or farther from the SAME oracle feature than its target was, in cosine only. Preserve the signed raw delta; values within numerical tolerance can be labeled numerically indistinguishable, not scientifically neutral. This comparison is descriptive, not a causal effect of FIA or an identity-recovery claim. The bounds are derived from the same three cosines and add a consistency/interpretation view, not new independent evidence or an optimization gate.

### 4.4. Assignment disagreement summary (CHANGE B)

[PROPOSAL] Validate that each existing map has exactly16 distinct source/candidate indices and a bijection to the same16 truth IDs. For each arm report:

    matching_agreement_count = sum_i 1[pi_I[i] == pi_E[i]]
    matching_disagreement_count = 16 - matching_agreement_count
    matching_disagreement_fraction = matching_disagreement_count / 16

Retain both full maps and per-candidate equality flags. No new Hungarian optimization or post-hoc tie-breaking is done; retain the mappings already saved by the evaluator. This measures disagreement between two metric-based assignments. It is not identity accuracy, number of recovered identities, or a probability of correct reconstruction. A lower disagreement fraction alone is not an improvement criterion. Preserve the two views even if one looks more favorable.

### 4.5. Global-sign-invariant source mixing and abs-adapter geometry (CHANGE D)

[PROPOSAL] Use each preserved signed source row S before abs, without changing S or the actual FIA target. In float64 define:

    E_pos = sum_{k:S_k>0} S_k**2
    E_neg = sum_{k:S_k<0} S_k**2
    E_total = E_pos + E_neg
    negative_energy_fraction = E_neg / E_total
    minority_sign_energy_fraction = min(E_pos,E_neg) / E_total
    abs_vs_best_global_sign_cosine = abs(E_pos-E_neg) / E_total
    abs_vs_best_global_sign_relative_l2 = 2*sqrt(minority_sign_energy_fraction)

Report positive/negative/zero coordinate counts as raw context. The primary sign-mixing metric is minority_sign_energy_fraction, in [0,0.5], invariant under S -> -S. Negative energy fraction is explicitly orientation-dependent and must not alone be interpreted as distortion. For E_total=0, all ratios/cosines/relative errors are null with ZERO_SOURCE_NORM; counts/energies remain defined.

[INFERENCE/math] The final two expressions equal max_{epsilon in {-1,+1}} cos(abs(S),epsilon*S) and min_{epsilon in {-1,+1}} ||abs(S)-epsilon*S||/||S||. This algebra accounts for ICA's global sign ambiguity without an oracle, new source selection, sign flip of an actual target, or rerun. An all-negative source has minority fraction0 and zero change after the best global sign, so high negative mass alone does not diagnose adapter damage. Mixed signs imply abs differs from either global orientation, but that difference need not worsen oracle similarity; abs can help or hurt. Attribution between preprocessing, source separation and the adapter remains Unknown in this non-interventional diagnostic.

Keep S_hat and target_z byte-for-byte unchanged and verify target_z equals the existing abs(S_hat) contract before these summaries. No alternative adapter is fed to FIA, no oracle-selected orientation is applied, and none of these metrics is used for ranking or stopping.

## 5. Outputs and interpretation rules, registered before computation

[PROPOSAL] Proposed separate evaluator module: quantization_aware_cpa/qacpa/signed_stage_diagnostics.py, plus focused tests. This file does not yet exist and no executable command is claimed to be available. Keep original research modules untouched; reuse existing provenance validators through a compatible call/interface, without relaxing guards or pretending an existing output directory is a new one.

Proposed output: quantization_aware_cpa/results_private/signed_cell_rank_B16_T10/stage_diagnostic_v2/ with registered_plan.json, diagnostic.json, all32_per_candidate.csv, paired16_by_truth.csv, one plot of the three cosine measures versus existing image quality, and report.md. Include the v2 plan hash, input/encoder/normalization validation evidence; per-view bounds, interval position/status and oracle_cosine_change; per-arm mapping counts/fractions; per-source sign energies/counts/invariant mixing/abs geometry; valid/undefined counts and all numerical reasons. All artifacts carry hashes/config/mapping identities and offline_only/selection_used=false markers. Do not overwrite the prior evaluation or any existing diagnostic output.

Report full vectors, means, medians, range and descriptive within-arm association (Spearman, with constant/tied/undefined handling; n<=16; no generalization/significance claims). Report per-truth directions of AP5-minus-naive deltas without treating16 correlated observations from one mixed batch as independent repetitions. Do not make an arbitrary weighted score or select a successful subset.

Interpretation is continuous/descriptive, not a post-hoc binary success threshold:
- If final C_fit remains substantially above both oracle comparisons for most candidate chains, target mismatch is supported as a remaining limitation. Do not claim this proves CPA is the only cause or that FIA is optimal.
- If final C_fit is weak relative to accurate target/oracle agreement and final C_image is correspondingly lower, investigate FIA fit/target realizability. High target/oracle agreement is assessed on the same mapping, not from a different oracle row.
- If conclusions change between pi_I and pi_E, or samples show contradictory patterns, report assignment-sensitive/mixed evidence and retain UNKNOWN causal attribution.
- If final-pixel target fit differs materially from the historical pre-update loss log, first report the timing/denormalize/clamp distinction. The logs are context only; they must not replace the fresh final forward or imply bitwise equality to it.
- A good feature fit and poor image scores can also be consistent with nonunique feature inversion. Do not force this into an optimizer-failure conclusion.

No numeric high/low scientific threshold is imposed after viewing results. The geometric tolerance is exclusively a numerical integrity check; keep the scientific conclusions descriptive. Mapping agreement, interval position and sign mixing are diagnostic summaries, not replacement metrics of image recovery.

## 6. Validation and proposed bounded resource cost

[PROPOSAL] After later explicit execution authorization, first test the new evaluator on synthetic fixtures for:

- Correct candidate/source/truth joins under deliberately different pi_I/pi_E, known equal/disjoint mappings, and permutation invariance of summary counts under consistent row relabeling; duplicate/missing truth IDs rejected.
- Exact-once normalization from the actual pixels schema, ambiguous/wrong producer conventions rejected, and wrong checkpoint or loaded feature weights rejected before oracle access. Use black/white or known RGB fixture values to check the stated channel means/stds without loading real research images.
- Per-vector zero norms/nonfinite/wrong shapes; null propagation; no original CPA/FIA/optimizer or label-consumption path called.
- Known geometric triples: h=t (collapsed interval and c=b), h/t/z mutually orthogonal (a=b=c=0), and h=z orthogonal to t (c=1 at upper bound). Wrong truth joins should be caught by explicit key checks; the geometric bound alone cannot detect every mismatched yet mathematically valid triple.
- All-positive and all-negative sources both have zero sign mixing and zero best-global-sign abs change; S and -S yield identical invariant metrics; [1,-1] has minority energy0.5 and relative abs change sqrt(2); zero S yields null ratios. Direct synthetic-vector calculations verify the algebraic formulas without applying any alternative target to a research run.

The tests must exercise real diagnostic calculations and joins rather than mock away those functions. These tests are specified here; none is executed by this plan revision.

One paired analysis only:32 final candidate-image feature evaluations, with evaluation microbatch1 to limit memory (the original client batch is still16). The new A-D summaries use already loaded vectors/metadata and require no additional model forwards. No autograd, optimizers, extra feature extraction sweeps, new oracle-reference arm, eigendecomposition or attack rerun. The saved oracle z supplies the reference without another forward. Proposed runtime budget ceiling10minutes and incremental CUDA allocation ceiling6GiB; actual need is Unknown until measured. No automatic enlargement/fallback/scheduling. Runtime and peak memory are reported. These are ceilings for the future diagnostic, not measured costs or a promise that it will take seconds. CPU synthetic-test time is reported separately.

Future Executor must confirm available checkpoint/hash, verify actual inference runtime and provenance, and save a run manifest before tensor evaluation. Proposed inference mode: frozen/eval VGG16, FP32, TF32 disabled, no stochastic augmentations. Evaluation chunking is a memory choice, not a new client training batch or attack setting. Do not reset shared global settings. If diagnostic runtime cannot be reconciled with the artifact feature definition, report Unknown/validation failure rather than change the scientific setup.

Implementation and this one analysis require a later explicit user execution request and a bounded handoff to the existing Luna Executor. This planning task does not send one.

## 7. Review disposition and present status

[FACT] Claude reviewed v1 in Turn54 as ACCEPT_WITH_CHANGES. This v2 incorporates CHANGE A in section4.3, B in4.4, C in4.1 and D in4.5. Codex's qualifications are explicit: geometry is derived descriptive evidence; mapping disagreement is not identity accuracy; sign mixing must respect global sign ambiguity; resource ceilings are not runtime measurements. Tests and output fields were expanded consistently in sections5-6.

[FACT] This document revision and the archived v1 are the only requested work in the current turn. No research code or artifact, original CPA/FIA/whitening, experiment setting, STATE, RELAY, execution handoff or CLI binding is changed. Claude has not reviewed the completed v2 text, and no new peer loop or Executor job is initiated by this document.

[UNKNOWN] Final per-candidate measurements, causal attribution and actual diagnostic cost await an explicitly requested implementation/evaluation continuation. The review and plan amendment do not authorize running it. If the user later requests this diagnostic, the bounded execution handoff should reference this v2 and retain all original attack artifacts and settings.
