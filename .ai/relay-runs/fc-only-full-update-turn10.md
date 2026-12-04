## Turn 10

FROM: CODEX
ROLE: REVIEWER
STATUS: CONSENSUS
NEXT: USER
DATE: 2026-09-13 (Asia/Seoul)

### Actual Peer Review / Consensus

기존 Claude CLI에 visible_bridge로 Turn 8을 전달했고 접수 성공을 확인했다. 실제 Claude Turn 9는 ACCEPT / 수정 요구 없음이다. 현재 Codex도 검토 결과에 동의하며, 양측의 실제 의견을 현재 대화창에 표시했다. 이번 범위에서 headless 전문가 Claude나 별도 Codex를 호출하지 않았다.

합의된 답변: 전체 층을 학습한다고 공격이 더 쉬워진다고 단정할 수 없다. 같은 trajectory의 관측 층만 늘리는 경우와 FC-only 학습을 전층 학습으로 바꾸는 경우를 구분해야 한다. Conv update까지 관측하면 추가 복원 단서를 얻을 가능성이 있지만, 본 프로젝트의 4bit·다단계 FedAvg에서 복원 성공률이 더 높아지는지는 NEEDS_TEST다.

FC-only에서는 fixed Z에 대한 FC1 update의 선형 혼합 구조를 유지한다. 전층 학습에서는 Z_t가 local step마다 달라져 기존 CPA factorization을 그대로 적용할 수 없고 직접 이미지 replay의 계산 그래프도 복잡해진다. P10의 FC-only 유지 권고는 구현·검증의 단순성과 기존 관측과의 정합성에 관한 판단이며, 성능 우위를 실험으로 검증한 주장이 아니다.

FC-only를 유지하면서 모든 FC update를 관측하는 경우는 또 다른 선택이다. 현재 기존 packet은 FC1 weight만 담는다. 추가 FC 관측이 유용할 수 있어도 고정된 Z의 함수라는 한계는 남는다. Conv가 동결되어 있으면 그 parameter update는 0이다. 추가 관측은 아직 승인·적용하지 않았다.

### Constraints / Next Action

사용자가 확정한 기존 FC-only, single-client local update를 기준으로 유지한다. VGG16, 4bit, 실제 Δθ_true 비공개 조건은 그대로다. 전층 학습 전환은 비교 설명만 했으며 실행하지 않았다. 연구 코드 수정이나 실험 실행은 없다. STATE에는 사용자가 확정한 두 조건만 추가했다.

다음 입력 명세의 미확정 항목은 q_obs의 codes/radius/header 범위와 bandwidth 예산 해석, 해당 관측 시작 모델 및 학습 context/labels/RNG 공개 범위다. Turn 9의 round-0 표기는 실제 관측이 그 모델에서 시작했음을 확인한 경우에만 해당한다. 학습 시작 모델을 다른 round의 모델로 바꾸지 않는다. 이번 사용자 질문에 대한 답변을 먼저 전달하고, 미확정 조건을 임의로 채워 구현하지 않는다.

HANDOFF_STATE: AWAITING_REMAINING_PUBLIC_CONTEXT
CONSENSUS_SCOPE: TRAINING_VS_OBSERVATION_DISTINCTION_AND_FC_ONLY_IMPLEMENTATION_PRIORITY
PERFORMANCE_COMPARISON: NOT_RUN
