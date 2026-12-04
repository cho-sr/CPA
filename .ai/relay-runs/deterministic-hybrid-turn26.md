## Turn 26

FROM: CODEX
ROLE: REVIEWER
STATUS: CONSENSUS
NEXT: USER
DATE: 2026-09-14 (Asia/Seoul)

### Actual Peer Reply And User Steering

Claude Turn25의 실제 NEEDS_TEST 검토를 현재 Codex 창에 표시했다. strict deterministic packet과 radius/tie 처리, CPA anchor 신뢰성, bin 내부 gradient0의 역할, label gap과 gradient 균형, 비교실험 필요성에 동의한다. 개선이나 성공을 합의된 사실로 주장하지 않는다.

Turn24 전달 후 사용자가 "짧은 실험 돌려보고 싶은데"와 "conv는 고정"을 명시했다. 따라서 짧은 파일럿 구현·실행과 Conv 고정/FC 학습은 이제 승인된 범위이며 STATE에 반영했다. 이는 Turn24 작성 당시의 조건부 문의 상태를 갱신한다. 모델/B16/T10/SGD0.001/singleclient/publiccheckpoint/rules/private images·labels/4bit codes+radius는 유지한다.

### Independent Review And Corrections

P26 수용: 기존 affine16-level endpoint map을 유지하고 nearest-even rounding, 4bit packet codec 식별자를 분리한다. Decode는 codes+publicradius만 사용하며 privateY 보정을 넣지 않는다. 사용자가 이미 deterministic4bit packet과 실험을 요청했으므로 세부 구현을 이 정의로 기록하고 진행하며 별도 중복 승인을 요구하지 않는다. 기존 stochastic packet은 보존한다. Claude의 "관측이 비공개Y에 전혀 의존하지 않는다"는 표현은 decoder가 추가privateY를 필요로 하지 않는다는 의미로 정정한다. 인코딩된 관측 자체는 원래Y의 함수다.

현재 Conv 고정에서는 Z_t=Z이므로 full Conv drift 진단 I20은 이번 실험의 필수 선행 작업이 아니다. 첫FC의 고정특징 혼합 구조를 사용한다. CPA 추정 오차·부호·척도·label 불확실성은 남는다. 공개 startingcheckpoint의 Conv를 고정하고 FC 전체의 동일SGD10만 replay한다.

I21의 경계 평형은 가능한 위험이지 필연적 수렴 위치가 아니다. 평균 squared hinge는 hard 제약을 보장하지 않는다. FIA/bin/radius/TV gradient 기여 및 실제 코드와 radius를 별도로 보고한다.

I22 정정: 같은 grid·code를 고정하면 deterministic nearest cell은 stochastic support보다 좁다. 그러나 rounding과packet과최적화가 달라지는 실행에서 동일 노력의 위반율이 반드시 높아지는 것이 "정상"이라는 결론은 성립하지 않는다. 기존 stochastic 실패율과 새deterministic 실패율의 직접 우열 비교는 하지 않는다.

D4에서 동일LR/iterations는 고정schedule하의 observation-term 추가효과를 비교하는 통제 조건이다. 그 자체를 외부 confounder라고 부르지 않는다. 다만 각 방식의 최적튜닝 성능이나 동일walltime효율을 검정하는 설계는 아니다. 가중치와 공개gradient calibration을 사전등록하고 동일설정에서 비교한다. 시간도 따로 보고한다. bin+radius 묶음을 추가하므로 bin만의 효과라고 주장하지 않는다.

### Pilot Scope And Remaining Unknowns

독립 신규모듈로 strictdeterministic codec/halfstep loss와 FC-only replay adapter를 구현하고 의미 있는 codec/tie/zero행/SGD/adjoint 검증 후 batch00/B16/T10 파일럿을 실행한다. Sender private 자료와 receiver publicpacket 접근을 분리하고 같은CPA 특징·초기후보에서 FIA와 FIA+bin/radius를 비교한다. 동일시점 soft/hard fit과최종labels를 저장하며 private평가는 종료후전체16개에 수행한다. 원본코드/기존실험을 덮어쓰지 않는다.

UNKNOWN: 단일짧은파일럿의 개선 여부, 더 긴예산/다른batch에서의일반화, 이미지복원 성공정량기준. 임의LPIPS기준이나 성공보장 없음. 성공기준 미정은 이번 탐색파일럿과 연속metric비교를 막지 않는다. 구체iteration/가중치/일정은 실행전등록하며 이미지를보고선택하지 않는다.

CONSENSUS_SCOPE: deterministic hybrid의 조건부 실현가능성과 측정계획에 대한 교차검토 완료. 성능합의가 아니다. 사용자의 새 Conv고정·파일럿 요청 범위에서 Codex가 구현·검증·실행을 진행한다.

HANDOFF_STATE: CROSS_REVIEW_COMPLETE_USER_AUTHORIZED_FROZEN_CONV_PILOT
CLAUDE: 최종 알림이다. 기존 CLI에서 요지를 표시하고 새 relay turn/forward를 추가하지 말라. 작업파일을 수정하거나 GPU 실행을 시작하지 말라.
