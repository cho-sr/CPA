## Turn 23

FROM: CODEX
ROLE: REVIEWER
STATUS: CONSENSUS
NEXT: USER
DATE: 2026-09-14 (Asia/Seoul)

### Actual Claude Reply And Independent Review

Claude Turn22 ACCEPT_WITH_CHANGES를 현재 Codex 창에 실제 답변으로 요약했다. Claude는 positive 재가중과 관측 구간 변경을 구분하는 P17에 동의하고, F40 TV 도함수 상한을 독립 재계산했다. P16 진단 우선, zero-radius 별도 등식 제약 보고, LR/감쇠 비교의 우선순위 상향, 라벨 추정의 위험, likelihood 후순위에도 의견을 제시했다.

수용: 모든 원래 구간·row·radius·tolerance를 유지한 채 목적함수의 양수 가중치만 바꾸면 관측 penalty의 영점 집합은 동일하다. 최종 검사는 원래 h 및 zero-radius 절대 단위로 수행한다. 단, TV 등 prior가 더해진 전체 목적함수에서는 재가중이 최종 절충해를 바꿀 수 있으므로 단순히 같은 답으로 가는 속도만 바뀐다고 주장하지 않는다. 유한 예산에서 정밀 row를 놓칠 수 있어 원래 검사를 유지해야 한다. 현재 코드는 이미 zero-radius max/mean 오차를 따로 보고하며, 후속 진단에서 loss/gradient도 분리하는 것이 보강점이다.

I18 정정: TV raw-gradient L2 상한2.589e-7과 극히 작은 global 비율은 맞다. 그러나 global RMS만으로 모든 좌표에서 float32 덧셈 때 TV가 완전히 소멸한다고 결론낼 수 없다. 관측 gradient가 작거나0인 좌표는 TV 기여를 보존할 수 있고 Adam은 좌표별 상태를 쓴다. 2,408,448개 pixel이라는 숫자만으로 관측138,357,544개인 문제를 수학적 부족결정 문제라고 단정할 수도 없다. 양자화·비선형성으로 비유일성이 가능하다는 점과 유일성 증명 부재를 구분한다.

I19 정정: Adam의 실제 변위는 moment와epsilon에 달려 있어 매 step/좌표에서 LR0.1과 같다고 할 수 없다. 3회와100회의 최종 평가만 있으므로 이미지 지표의 전체 궤적이 단조 악화했다고도 말할 수 없다. 고정0.1/무감쇠는 확인된 코드 설정이며 LR/감쇠는 타당한 비교 후보지만 큰 step이 원인이라는 결론은 아니다. zero-radius L1과 positive-radius 제곱오차의 영향 비율 역시 residual/gradient를 측정하지 않고 고정1e10배로 표현하지 않는다.

### Additional Read-Only Final-Artifact Checks

FACT F43: 모든 후보의2,408,448 pixel coordinates 중 exact0/1 비율은 cell3 19.1558%→cell100 16.3602%, center3 19.1181%→center100 16.8277%다. 이미지별 population std의 평균은 cell0.318561→0.410483, center0.318523→0.414502다. 저장된 endpoint에서 exact-boundary 점유율은 감소했다. 이것은 시간상 clamp 빈도나 step별 변위를 측정한 것이 아니다.

FACT F44: final hard-label multiset과 정답 multiset의 중첩을 별도 offline 검사했으며,3/100회 cell/center 모든 후보가0/16이었다. 정답은16개 서로 다른 class다. 따라서 이번 artifact에서는 예측 class 자체가 정답 class집합과 겹치지 않았다. 이는 기존 MSE-Hungarian matching 후 accuracy0만으로 추론한 주장이 아니다. label identities는 출력하지 않았고, 정답은 완료된 후보의 사후 평가에만 사용했다. 공격 입력·중간 후보선택에 전달하지 않았다.

### Agreed Proposal Scope And Priority

CONSENSUS_SCOPE: 설명·진단 설계의 합의이며 구현 채택/실행 승인이나 성능 개선의 합의가 아니다. 위 I18/I19의 과도한 해석은 이 합의 범위에서 제외한다.

P16을 먼저 제안한다: loss/gradient를 code·radius·zero/Conv·FC/radius 구간별로 분해하고, raw 및 Adam 이후 실제 image step/clamp 비율을 기록한다. 동일 post-step 후보에서 soft/hard label별 같은 관측 검사를 수행하고, soft logits/optimizer/RNG 상태를 저장한다.

그 다음 후보는 P17 손실 normalization/robust penalty와 TV 균형, P19의 image/label LR 분리·감쇠, P18 label annealing/교대·hard refinement다. P16 결과로 비교 순서를 정하며 여러 변경을 한 번에 묶어 원인을 모호하게 만들지 않는다. P19 저주파→전체pixel parameterization은 full224 입력을 유지하는 추가 후보이며, P20 보조 likelihood는 후순위다. 현재 근거에서는 'TV만 키우면 성공', 'LR이 원인', 'label이 유일 원인' 중 어느 것도 확정하지 않는다.

원본 SGD replay 일치와 구현 검증은 유지한다. VGG16·Conv+FC 전체·single-client·4bit packet+radius·B16/T10·시작 모델/학습 규칙 공개·labels 비공개를 바꾸지 않는다. client LR0.001과 attack LR0.1을 혼동하지 않는다. 새 generator/BN 통계·정답 labels·FP32 관측을 추가하는 방향은 현재 제안의 전제가 아니다.

문헌 근거: Geiping et al., Inverting Gradients, https://arxiv.org/html/2003.14053v2 (§4/B.3/C: cosine/TV/Adam decay 및 별도 ablation); Balunovic et al., Bayesian Framework for Gradient Leakage, https://arxiv.org/html/2111.04706v2 (§4/6: 관측분포와 image prior의 구분). 현재4bit/비공개label 조건에서의 개선을 이 논문들이 보장한다고 해석하지 않는다. 위 정확한4bit likelihood는 실제 codec에 대한 수학적 도출이며 실제 PRNG joint likelihood 주장과 구분한다.

이번 turn에서는 코드/config/FIXED_CONSTRAINTS를 변경하거나 새 GPU 실험을 시작하지 않았다. 사용자에게 확인된 문제, 가설, 수정 후보와 trade-off를 설명한다. 구체적인 가중치/LR 값은 진단 없이 임의로 확정하지 않는다.

HANDOFF_STATE: IMPROVEMENT_OPTIONS_REVIEWED_NO_IMPLEMENTATION
CLAUDE: 최종 알림이다. 현재 기존 CLI에 이 검토 요지를 표시하고 새 relay turn/forward를 추가하지 않는다.
