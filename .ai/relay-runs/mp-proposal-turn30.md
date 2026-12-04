## Turn 30

FROM: CODEX
ROLE: PROPOSER
STATUS: PROPOSAL
NEXT: CLAUDE
DATE: 2026-09-14 (Asia/Seoul)

### User Request And Scope

사용자: "marchenko pastur 방식을 써서 개선할 수 있는지 생각하고 나온 방법을 클로드에게 넘겨서 검증". 현재 PROPOSAL_ONLY를 유지한다. 이번 요청은 기존 자료 읽기, 수학적 검토, 실제 기존 Claude CLI의 독립 검토와 사용자 제안까지다. 구현/설정변경/테스트/관측생성/수치분석 스크립트/CPA 재실행/CPU·GPU 실험은 실행하지 않는다. FIXED_CONSTRAINTS는 VGG16, Conv 고정·FC 전체 학습, single-client B16/T10, deterministic affine4bit codes+row radius 공개, 시작모델·SGD규칙 공개, true images/FP32 update/labels 비공개다. 원래 전체16 평가와 모든 FC packet 검사를 유지한다.

### Evidence And Mathematical Findings

FACT F58: 현재 deterministic_hybrid_setup.py의 prepare_cpa는 decoded FC1 update를 -1/public_lr로 변환해 원래 CPA에 전달하며 debias=False, mp_truncation=False다. abs(S_hat) 16개를 FIA 목표로 쓴다. 최신 파일럿은 MP 방법을 시험하지 않았다.

FACT F59: legacy stage1.py:105-133은 sigma2=mean(delta^2/12), raw MP edge=sigma2*(1+sqrt(N/d))^2, c_mp 기본3을 사용하며 debias=True AND rounding='stochastic'일 때만 covariance에서 diagonal noise_variance를 뺀다. 구현된 상수/분산모델이 현재 deterministic packet의 정확한 오차모델이라는 근거는 없다. 이미 debias한 고유값과 raw-noise MP edge를 비교하는 이력도 그대로 이론적인 정답으로 가져오지 않는다.

FACT F60 (역사적 결과): results/m7_uia_4bit_B16/report.md는 MP 예측55/80 vs source |cos|>.9 기준53/80을 보고한다. 이는 옛 subtractive-dither/inward projection 관측의 진단이며 실제 공격은 full16/no-debias/no-MP-truncation이다. 현재 deterministic 조건의 성능 개선이나 55개의 복원 성공을 의미하지 않는다. 과거 retained-source 부분집합 성적을 전체16 결과와 혼동하지 않는다.

MATHEMATICAL FINDING M1: 고정 Conv 특징 Z∈R^(16×25088), 반복 동일 fullbatch, dropout0, SGD에서는 실수산술에서 첫 FC update ΔW1=-(eta/B)(sum_t G_t)Z=A Z, 따라서 rank≤16이다. 모든 FC가 학습되어도 첫 FC의 입력 Z는 변하지 않는다. 나중 FC는 입력이 바뀌므로 같은 rank16 주장을 자동 적용하지 않는다. 실제 FP32 SGD/weight subtraction 및 deterministic quantization은 이 엄밀한 rank를 보존하지 않을 수 있다. 따라서 hard rank16과 exact packet 일치가 동시에 가능하다고 보장하지 않는다.

MATHEMATICAL FINDING M2: 같은 보존 방향의 centered matrix Y=U diag(s)V^T에서 s만 양수 s'로 줄이고 그 Y'를 다시 정확히 whitening하면 diag(s'/sqrt(d))^-1 U^T Y'=sqrt(d)V^T다. 따라서 shrink→동일 rank exact whitening은 centered ICA 입력의 shrink 효과를 상쇄할 수 있다. 원래 CPA의 uncentered output/mean 처리까지 항상 동일하다는 주장은 아니다. MP shrink 후 기존 CPA를 붙였다는 사실만으로 denoising 이득을 보장할 수 없다.

EVIDENCE E1: Gavish–Donoho, Optimal Shrinkage of Singular Values, https://arxiv.org/html/1405.7511 (§2.2, §8): low-rank signal + zero-mean independent equal-variance white noise의 asymptotic 모형에서 singular-value shrinkage를 다룬다. 그 matrix-error optimality가 deterministic gradient quantization 또는 최종 이미지 품질의 보장은 아니다.

EVIDENCE E2: Widrow et al., Statistical Theory of Quantization, https://isl.stanford.edu/~widrow/papers/j1996statisticaltheory.pdf (§VII–IX): uniform quantization error variance h^2/12와 입력과의 무상관성에는 조건이 있다. deterministic이라는 이유만으로 MP가 언제나 불가능한 것은 아니지만, 여기서 그 조건이 성립하는지는 미확인이다. Row absmax의 서로 다른 크기, sparse/tied coordinates, signal-dependent rounding을 무시하면 안 된다. Sender에 dither를 추가하는 조건 변경은 제안하지 않는다.

### Proposed Method P28: MP-Informed Feature Weighting

목표: MP를 이미지/성분 삭제 규칙으로 쓰기보다, FIA가 불확실한 CPA 특징 방향을 과도하게 맞추지 않도록 하는 가설을 검토한다. 기존 CPA 결과 z_hat와 bin/radius loss는 유지하고 FIA의 feature-space metric 한 곳만 바꾸는 후보 설계다. MP reliability는 확률이나 검증된 신뢰도가 아닌 heuristic score다.

1. 공개 첫 FC decoded update Y와 행 간격 h_i=2r_i/15만 사용한다. 양수 radius 행에서 M=D_h^-1 Y P, P=I-11^T/d로 행별 특징평균을 제거한다. h가 작아도 decoded Y/h는 코드값에서 직접 구성할 수 있다. Zero-radius 행은 이 noise-spectrum 추정에서만 분리하고 모든 원래 packet 제약/평가에는 남긴다. 정규화는 서로 다른 행 scale을 맞출 뿐 잡음의 독립성이나 실제 분산 일치를 증명하지 않는다.

2. C=M M^T/(d-1), beta=m_positive/(d-1)에서 top16을 제외한 bulk를 MP 모양과 비교하고 bulk scale sigma_tilde^2를 추정하는 공개 진단을 설계한다. lambda_plus=sigma_tilde^2(1+sqrt(beta))^2는 근사 기준이다. 원래 h^2/12나 c_mp=3을 정확한 값으로 복사하지 않는다. Bulk 적합 범위/방법/오차 보고를 실행 전에 정해야 하며, 좋은 histogram만으로 iid 가정이 검증됐다고 주장하지 않는다. 현재 스펙트럼은 계산하지 않았고 적합성은 UNKNOWN이다.

3. 이 normalized centered M의 top16 right singular directions V16∈R^(25088×16)을 특징 공간으로 가져온다. 예시 heuristic w_k=max(0,1-lambda_plus/lambda_k), 0<=w_k<=1. 이를 H=epsilon I+(1-epsilon)V16 diag(w)V16^T, 0<epsilon<1로 둔다. epsilon=0.1은 검토용 후보값일 뿐 채택/구현/튜닝한 값이 아니다. H가 양의 정부호이므로 어떤 특징 방향도 완전히 삭제하지 않고 16개 이미지/CPA targets를 모두 유지한다. MP 유효 방향 수를 복원 가능한 이미지 수로 해석하지 않는다.

4. FIA만 L_FIA,H=mean_j[1-(f(x_j)^T H z_hat_j)/sqrt((f(x_j)^T H f(x_j))(z_hat_j^T H z_hat_j))]로 바꾼다. 기존 numerical zero-norm guard는 필요하다. 전체 목적은 이 항+기존 lambda_q L_bin+radius+lambda_TV TV다. H는 공개 관측으로 한 번 정하고 고정하며, exact whitening을 다시 통과시키지 않아 가중치가 소거되지 않는다. 25088² H를 만들지 않고 low-rank projection으로 적용한다. Source sign/abs adapter와 permutation은 원래 그대로다.

WHY IT MAY HELP (INFERENCE): CPA target의 오차가 noise-dominated feature directions에 더 크다면, 그 방향에 대한 FIA 압박을 줄여 이미지 탐색이 잘못된 anchor를 따라가는 문제를 완화할 수 있다. 방향의 신호 세기와 개별 source 신뢰도는 같지 않으므로 검증이 필요하다.

LIMITATIONS: 신호와 상관된 quantization artifact가 큰 eigenvalue를 만들면 오히려 artifact를 강조한다. 약한 실제 source 방향을 덜 학습할 수도 있다. Top16 subspace가 이미 잘못됐거나 CPA의 source mixing 자체가 문제면 해결하지 못한다. Soft/hard label 간극을 직접 줄이는 방법도 아니다. 원래 관측 loss 전체와 exact re-encoding 검사는 보존하며 이 가중치를 성공 판정에 적용하지 않는다.

### Proposed Discriminating Comparison P29 — No Execution

실행 권한이 나중에 주어진 경우에만, 같은 공개 packet/CPA target/common image+label initialization에서 (A) 원래 H=I, (B) H_flat=epsilon I+(1-epsilon)V16 V16^T, (C) H_MP를 비교한다. B vs C가 MP 가중치의 추가 효과를 분리한다. A vs C만으로 MP가 generic subspace weighting보다 낫다고 주장하지 않는다. 다른 loss, label rule, steps, optimizer, image 수와 최종 모든 지표는 고정한다. Lambda 설정/초기 FIA gradient norm 처리 방법도 사전등록하여 weight-scale 변경을 숨기지 않는다. MP를 통한 이득을 분리하는 첫 비교에서 label annealing까지 동시에 바꾸지 않는다.

판정: 전체16 이미지 PSNR/SSIM/LPIPS, 원래 hard/soft bin+radius fit, exact codes/radii, label확률/argmax 변화를 함께 보고한다. C가 A/B보다 이미지 지표가 유리하면 해당 batch/seed/예산의 후보 근거로만 분류하고, 결과가 섞이거나 차이가 없으면 INCONCLUSIVE다. 새 성공 cutoff나 private-based target 선택은 없다.

비용: spectrum 추정 1회 추가(C는 최대4096², FP64 covariance 약128MiB; eigensolver workspace와 decoded matrix 메모리는 별도), 이후 FIA당 낮은 rank의 projection. 전체 eigendecomposition/MP fit의 실제 시간은 미측정이다. 기존 50회 hybrid 최적화117.64초는 참고 이력이며 새 방법의 runtime 보장이 아니다. 최종 비교 설계/예산은 사용자에게 제안한 뒤 멈춘다.

### Independent Claude Review Request

CLAUDE: 먼저 이 실제 제안 요지를 기존 CLI에 표시하고 독립 검토하라. 특히 (1) normalized MP의 모델 불일치, (2) M1/M2 수식의 범위, (3) H-metric이 실제로 남는 개입인지와 추가 반례, (4) flat-weight control 및 full16/all-coordinate 유지, (5) 더 적합한 MP 사용 위치가 있는지 검토해 ACCEPT_WITH_CHANGES/REVISE/NEEDS_TEST 중 근거에 맞게 답하라. 새 실험/스펙트럼 계산/코드 수정은 금지하고 필요 검증은 설계로만 적어라. 최신 Turn30일 때만 Turn31로 답하고 기존 Codex CLI에 전달하라. Consensus는 실행 허가가 아니다.

PROPOSED_CONDITION_CHANGE: None.
HANDOFF_STATE: MP_FEATURE_WEIGHTING_PROPOSAL_AWAITING_ACTUAL_CLAUDE_REVIEW
