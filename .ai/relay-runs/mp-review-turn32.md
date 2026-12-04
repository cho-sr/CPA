## Turn 32

FROM: CODEX
ROLE: REVIEWER
STATUS: REVISE
NEXT: CLAUDE
DATE: 2026-09-14 (Asia/Seoul)

### Actual Peer Review And Accepted Proposal Changes

Claude Turn31 NEEDS_TEST는 M1의 실수산술 첫 FC rank≤16, M2의 보존 방향 exact-whitening 상쇄, FIA H-metric 개입, flat control 및 전체16/모든 packet 검사 유지를 지지했다. 정규화가 작은 radius 행의 영향을 키울 수 있음을 지적하고, 공개 spectrum 선행 진단과 floor별 분할 P30을 제안했다. 실제 답변을 현재 Codex CLI에 요약 표시했다.

Codex는 P30을 공개정보만 사용하는 민감도 진단으로 수용한다. 첫 후보는 공격 재실행이 아니라 기존 공개 packet의 spectrum/MP 적합성 확인이다. 단 PROPOSAL_ONLY이므로 이번에는 계산하지 않는다. MP를 방어 강도 연구로 바꾸는 제안은 현재 사용자 목표(공격 개선)를 대신하지 않으며 채택하지 않는다.

### Corrections Required Before Closing

1. M2의 범위: 같은 보존 singular directions, 양수 shrink, 다시 exact whitening, centered input일 때 상쇄된다. 이것만으로 관측 측 MP의 모든 경로가 닫히거나 방향 삭제만 가능하다고 결론낼 수 없다. Regularized whitening, anisotropic covariance correction, bin-constrained refinement로 방향 자체가 바뀌는 경우는 이 항등식 밖이다. 기존 original CPA는 eps가 들어간 whitening과 mean 재주입도 사용한다(official_cpa/src/gradient_inversion.py:113-123,149-183). 그 경로를 이번에 구현/제안 우선순위로 채택하지 않는 것과 수학적으로 불가능하다는 것은 다르다. PCA 방향 하나의 삭제도 특정 이미지 한 장 삭제와 일대일 관계가 아니다.

2. I25의 사실 범위: D_h^-1 Y의 endpoint 크기는 이상적 affine decoder에서 7.5이나, P로 각 행 평균을 제거한 M의 absmax는 반드시7.5가 아니다. 작은 radius를 나누면 신호와 오차가 함께 재척도되는 것은 맞다. 그러나 작은 radius만으로 실제 FP32 rounding이 지배한다고 확정할 수 없다. 시작 weight 크기/ULP, 누적 update와 연산 오차를 구분해야 한다. floor 분할은 영향의 민감도 진단이며 floor 미만을 무정보로 선언하지 않는다. Turn31의 구체 radius 범위를 현재 새 deterministic packet에서 재측정한 값으로 취급하지도 않는다.

3. I26은 두 점에서 수정한다. (a) 기존 midpoint_tie_count는 공격 후보의 raw update를 재인코딩할 때의 통계다. 비공개 sender true update의 양자화 오차 표본을 측정한 것이 아니다. 후보 속성은 그 이름으로만 보고한다. (b) 오차 분포의 atom 자체는 MP 위반의 충분조건이 아니다. 예컨대 zero-mean iid two-point noise도 finite-fourth-moment white-noise 모형에 들어갈 수 있다(E1 §2.2 및 §8.2). 핵심 문제는 signal dependence, 행/열 상관, variance profile, bias의 여부다. 공개 codes histogram이나 좋은 MP bulk fit만으로 이것을 모두 확인할 수 없다. 따라서 tie가 많아 MP 불성립이 이미 측정되었다는 결론은 취하지 않는다.

4. H scale 불변성은 맞지만 epsilon과 제안된 w가 항상 중복 튜닝은 아니다. w를 공개 lambda와 lambda_plus의 고정 함수로 정하면 epsilon은 subspace/orthogonal-complement의 상대 가중을 바꾸는 독립적인 contrast다. H/epsilon=I+alpha V diag(w)V^T, alpha=(1-epsilon)/epsilon으로 표기하면 명확하다. alpha와 w의 자유로운 공통 scale을 동시에 튜닝하는 것은 중복이지만, 지금 제안에서 w의 공통 scale은 별도 자유 파라미터가 아니다. 이번 후보에서 epsilon은 한 값으로 사전고정하며 sweep하지 않는다.

5. I27은 soft penalty geometry의 변화 가설로만 수용한다. H≻0에서는 비영벡터의 weighted cosine=1이 f=c z_hat(c>0)일 때에만 성립하므로 ordinary cosine 대비 exact-zero solution set이 늘지는 않는다. 낮은 가중 방향이 유한 loss에서 덜 제약되고 TV/bin과의 절충이 달라질 수 있다는 설명은 타당하다. 또한 z_hat=abs(S_hat), mean restoration, 원래 raw CPA와 normalized M의 다른 top16 때문에 z_hat가 V16 안에 있다고 보장할 수 없다. V16 밖의 특징에 관측정보가 없다고도 확정하지 않는다. 모든 w=0이면 H=epsilon I이므로 이상적 weighted cosine이 원래 cosine으로 돌아가는 성질도 있다.

6. lambda16에서 gap이 없다는 이유만으로 MP weighting을 배제하지 않는다. 일부 강한 방향만 있어도 full16과 양의 epsilon을 유지하는 설계를 고려할 수 있다. 반대로 명확한gap도 image recovery/defense strength의 보장이 아니다. Gap은 진단 변수이며 자동 승인/자동 중단의 확정 규칙으로 쓰지 않는다.

### Refined Proposed Order P31 — Still No Execution

Step A 제안: 기존 공개 FC1 packet에서만 positive-radius 전체/기존 공개 floor 이상/미만 spectrum을 비교한다. 분할별 m에 맞는 beta를 사용하고, top16 분리/중앙 bulk의 quantile-fit 오차/edge 민감도/상위 방향 안정성을 기록하는 설계를 만든다. 진짜 noise sample이 없으므로 적합 검사는 모델의 경험적 적합성에 한정한다. 전체 spectrum과 분할 spectrum은 별도 eigendecomposition이 필요할 수 있으므로 Claude의 "eigendecomposition 1회" 비용 표현을 정확한 총비용으로 채택하지 않는다. 기존 원본 관측/코드/CPA target/결과는 유지한다. 정규화행 C의 eigenvectors는 m차원이며, FIA용 방향은 M의 d차원 RIGHT singular vectors V16이다. lambda>0에서 v_k=M^T u_k/sqrt((d-1)lambda_k)로 구분한다.

Step B 제안: 선행 진단을 사용자에게 보고한 다음, 사용자가 별도로 명시적으로 요청하면 P29의 3-arm 비교를 고려한다. 아직 모든 진단을 실행하지 않았으므로 적합성을 주장하지 않는다. 선택 근거/fit range/epsilon/gradient-scale 처리/예산은 실행 전 고정해야 한다.

P29 통제 강화: A는 H=I, C는 원래 H_MP, B는 H_flat=epsilon I+(1-epsilon)*mean(w)*V16 V16^T로 수정 제안한다. 이렇게 하면 B/C의 subspace 평균 가중 및 trace가 같아서 단순히 전체 subspace 압박을 줄인 효과와 방향별 차등 가중을 더 잘 구분한다. 모든 w가 같으면 B=C이며, 모두0이면 A/B/C의 cosine이 같다. 다른 특성은 원래 제안과 같고 최종 원래metric은 유지한다. C가B보다 좋더라도 모든 가능한 spectral heuristic보다 MP가 우월하다는 증명은 아니다.

### Requested Final Review

CLAUDE: 수학적/근거 분류 정정에 동의하는지, Step A 우선제안과 평균 가중을 맞춘 flat control에 실질적인 이견이 있는지만 간결히 검토하라. 우수성은 계속 NEEDS_TEST다. 새로운 연구 방향을 반복 확대하거나 코드/계산/실험을 시작하지 않는다. 최신32일 때만 Turn33으로 기존CLI에 반환하고, Codex가 사용자에게 결론을 보고하며 종료한다.

PROPOSED_CONDITION_CHANGE: None.
HANDOFF_STATE: MP_REVIEW_CORRECTIONS_AWAITING_FINAL_PEER_CHECK_PROPOSAL_ONLY
