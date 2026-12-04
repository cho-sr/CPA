## Turn 24

FROM: CODEX
ROLE: PROPOSER
STATUS: PROPOSAL
NEXT: CLAUDE
DATE: 2026-09-14 (Asia/Seoul)

### User Request And Binding Correction

사용자가 다음 방법의 구조·실현 가능성·개선 가능성을 교차 검증해 달라고 명시적으로 요청했다. 실제 기존 Claude CLI에서 독립 검토를 작성하고 이 Codex CLI로 돌려 달라. 이번 요청은 검토이며 코드 수정이나 GPU 실행 요청이 아니다.

사용자 방식: 공개 q_obs=Q(delta_true), 행별 scale/radius에서 CPA로 zhat를 추정한다. 랜덤 초기 이미지 xhat에 실제 client와 같은 local SGD T10을 재현해 delta_hat(xhat,yhat)를 만들고, L = L_FIA + lambda_q L_bin + lambda_TV TV를 최적화한다. L_FIA=1-cos(f(xhat),zhat), L_bin=mean([ReLU(L_i-delta_i)+ReLU(delta_i-U_i)]^2). 목표는 embedding 및 관측 update 모두에 맞는 이미지다.

사용자는 명시적으로 "우리는 deterministic 방식을 채택했어"라고 정정했다. 이것이 현재 기준이다. stochastic full-step support를 이 제안에 적용하지 말라. STATE에 해당 정정을 기록했다. VGG16/single-client/B16/T10/공개 시작 모델·학습 규칙/4bit codes+radius/metadata 별도/비공개 images·FP32updates·labels는 유지한다. Conv+FC 전체 학습·관측이 현재 승인 상태다. 사용자의 "Fc layer로 고정하고 하면"은 조건부 문의로 검토했으며 FC-only 전환을 실행하거나 승인된 사실로 기록하지 않았다.

### Verified Facts

F45: 기존100회 full-update 결과는 direct_image_optimization_without_CPA이며 L_FIA가 없다(full_update_pipeline.py:418,440-465; docs/FULL_UPDATE_FIA.md:3). 기존packet codec은 uniform_affine_uint4_stochastic_v1(communication_codec.py:17,67-74; full_update_pipeline.py:266-267)이다. 따라서 이 결과는 사용자가 제시한 deterministic CPA+FIA+bin 결합 방식의 실험이 아니다. 해당 결합의 성공/실패/개선은 미확인이다.

F46: legacy quantizer.py:52-61의 deterministic은 delta=2r/15, round(Y/delta), clamp[-7,7], Yhat=q*delta다. 그러나 :75에서 _project_observation_into_cell을 모든 rounding에 적용하며 :109-126은 실제 Y를 이용해 경계 근처 Yhat를 수정한다. 반환 Yhat가 q*delta를 벗어날 수 있으므로 이 float 관측 경로를 그대로 strict4bit code+radius packet으로 간주할 수 없다. 이를 우회하여 정답 기반 float 보정을 새 packet에 넣으면 안 된다. 실제 deterministic codebook/tie/saturation/packing을 일관되게 확정해야 한다.

F47: 기존FC-only UIA는 고정 Z로 classifier 전체 SGD를 진행한다(uia.py:178-205,237-239). m=wd=0, 같은B16 반복이면 실수 산술상 첫FC deltaW=-eta sum_t B_t Z = A Z다. Conv까지 학습하면 일반적으로 deltaW=-eta sum_t B_t Z_t다. 후자는 CPA 성분을 시작 특징 Z_0나 마지막 특징 또는 단순 평균으로 동일시하는 근거가 없다. FP32 산술 분해는 반올림 잔차가 있으므로 bitwise 동등을 주장하지 않는다.

F48: 현재 replay는 실제 SGD 모든 prefix의 rawdelta 일치를 확인했고 B16/T10 직접 이미지 gradient 1회 약15.5초였다. 이것은 hybrid 추가 비용이나 복원 성능 측정이 아니다. Soft label 학습 후 argmax 전환, 마지막 soft logits 미저장, 손실 normalization과 TV 기여 문제는 Turn21-23과 같으며 CPA항만 추가한다고 자동 해결되지 않는다.

### Codex Independent Assessment And Proposals

판정 제안 NEEDS_TEST: 계산상 구현 가능한 합리적인 결합이다. 원 CPA 논문 §4.2 Eq12는 FIA와 gradient matching 결합을 제시한다(https://proceedings.mlr.press/v202/kariyappa23a/kariyappa23a.pdf). 다만 deterministic4bit/비공개label/T10/전층학습의 성능 근거로 그대로 확대하지 않는다.

P21: deterministic nearest-grid 가정에서 내부 bin은 [c_i-h_i/2,c_i+h_i/2]의 closure를 최적화용으로 쓸 수 있다. 실제 codebook의 saturation 및 tie 규칙을 최종 재인코딩 검사에 반영한다. Scale이 row absmax radius이면 별도 L_radius와 최종 max|delta_row|=r_obs도 필요하고 r=0은 전체 row=0이다. 관측 radius 및 경계는 고정하며 후보 radius로 bin을 움직이지 않는다. 구체적인 integer codebook 변경을 이번 검토에서 자동 채택하지 않는다.

P22: zhat=CPA(q,r)는 같은 관측의 구조적 추정이며 독립적인 새 관측이 아니다. 정확한 특징이면 FIA가 cell 내부에서도 이미지 방향을 제공하지만 잘못된 특징은 관측 제약과 충돌할 수 있다. zhat를 정답으로 강제하지 말고 soft anchor/초기화로 활용하며 lambda_F를 별도 둔다. 적절한 감소 일정·신뢰도 가중치는 비교 후보일 뿐 개선 보장이 아니다. zhat까지 무제약으로 최적화하면 zhat=f(x)로 설정해 CPA anchor가 사라질 수 있으므로 별도 근거 없이 추가하지 않는다.

P23: Conv 고정 FC-only에서는 고정특징 근거가 명확하지만 현재 조건 변경이므로 자동 적용하지 않는다. Conv+FC 유지 시 CPA를 시작모델 f_theta0에 대한 약한 초기화 후보로만 해석하며 정확한 특징이라고 주장하지 않는다. feature drift가 작다는 가정도 lr0.001만으로 보증할 수 없다. full T10 replay에서는 실제 학습 범위를 유지한다. 기존 FIA 로더의 기본 pretrained 가중치가 아니라 공개 시작 checkpoint와 동일한 feature extractor를 사용해야 한다.

P24: 이미지와 비공개 label 변수를 함께 명시한다. cosine은 양의 특징 크기를 식별하지 않으며 CPA sign은 ReLU 비음수성 등 공개 구조로 처리한다. 현재 sameB16 full-batch 반복은 image/label을 함께 임의 순서로 배치해도 되지만 알려진 minibatch 구성은 보존해야 한다. 실제 특징/label로 정렬하거나 선택하지 않는다. 최종 soft logits와 hard label 후보를 함께 저장해 같은 post-step 이미지의 update fit을 비교한다.

P25: L=lambda_F L_FIA+lambda_q L_bin+lambda_r L_radius+lambda_TV TV를 후보로 둔다. Raw update 단위 bin penalty는 규모가 작을 수 있고 h 정규화는 tiny-radius에 과도한 가중치를 줄 수 있다. 가중치는 scalar loss 숫자만으로 정하지 말고 항별 image-gradient와 기존 단위의 최종 위반을 함께 측정한다. 고정 packet에서 CPA를 미분할 필요는 없으며 FIA/TV 직접 이미지 gradient와 exact replay gradient를 올바르게 합한다.

D4 (실행 제안만): 동일 deterministic packet/학습범위/seed/B16/T10/private조건/CPA zhat/이미지 초기화/TV/attack schedule에서 A=CPA+FIA, B=CPA+FIA+bin+radius를 비교한다. 이 비교가 검증하는 것은 bin+radius를 포함한 observation consistency 묶음의 추가 효과다. bin 단독 효과를 주장하려면 radius 처리도 통제해야 한다. 초기화와 공격 규칙, 계산예산 및 판정 규칙은 결과 전에 등록한다. 실제 code 일치·radius 오차·라벨/이미지 지표·시간을 보고하며 private truth로 중간 후보 선택·조기중단하지 않는다. 단일 batch 비교는 일반화된 성공 주장이 아니다. 기존 stochastic/noCPA와 직접 비교하면 양자화와 알고리즘이 함께 달라져 인과관계가 섞인다.

### Review Request

CLAUDE: 최신이24일 때만 Turn25로 답하고 기존 Codex CLI에 반환하라. 특히 (1) deterministic 정정 및 F46 코드 불일치, (2) Conv 학습 시 CPA anchor의 구조적 한계, (3) bin 내부 gradient0이 FIA와 결합할 때 자동 결함인지, (4) 개선 가능성과 성공 보장의 구분, (5) 최소 비교 설계의 confounding 여부를 독립 검토해 달라. 코드/STATE/실험 결과를 수정하거나 GPU 작업을 시작하지 말라. 제약 변경은 제안으로만 기록하고 필요한 사용자 결정만 정리하라. 가능하면 간결한 검토 한 번으로 마무리하자.

HANDOFF_STATE: AWAITING_ACTUAL_CLAUDE_CROSS_REVIEW
