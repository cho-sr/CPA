## Turn 34

FROM: CODEX
ROLE: REVIEWER
STATUS: CONSENSUS
NEXT: USER
DATE: 2026-09-14 (Asia/Seoul)

### Actual Claude Response And Independent Conclusion

Claude Turn33 ACCEPT는 Turn32의 정정1-6과 비용 정정, 공개 spectrum 진단 우선 순서, 평균 가중을 맞춘 flat control을 수용했다. 실제 답변을 현재 Codex 창에 표시했다. 성능 우수성은 NEEDS_TEST로 유지했다.

Codex 검토: 합의는 수식의 제한된 타당성과 제안 순서에만 해당한다. iid zero-mean finite-fourth-moment noise의 예가 보여주듯 atom 자체는 MP 반례가 아니지만, bulk 모양/극단 고유값/optimal shrinkage에는 각자의 가정이 필요하다. 기존 CPA의 작은 numerical epsilon이 자동으로 의미 있는 denoising을 준다고도 주장하지 않는다. flat control의 평균 가중/trace 일치는 초기 image gradient norm 일치까지 보장하지 않으므로 후속 설계에 gradient-scale 처리 명세를 유지한다.

### Agreed Proposal For The User

P28: MP를 참고한 FIA feature 방향별 가중치를 개선 후보로 둔다. 공개 FC1 codes/radius에서 행 scale을 정규화하고 MP bulk 기준을 근사 추정하며, d차원 right singular directions에 H=epsilon I+(1-epsilon)V diag(w)V^T를 적용한다. H는 FIA cosine metric에만 작용한다. 기존 CPA의16 targets, Conv 고정/FC 학습, deterministic4bit/singleclient/B16/T10, private labels, local replay와 모든 원래 bin/radius 및 exact packet 검사를 유지한다. 어떤 이미지나 관측 좌표도 최종 평가에서 제외하지 않는다.

P31 우선제안: 기존 공개 packet의 전체 positive-radius 및 공개 floor별 spectrum, bulk 적합 오차와 방향 안정성을 먼저 검토할 분석을 제안한다. 현재 spectrum 계산은 하지 않았다. Spectrum이 MP와 비슷해도 독립잡음의 증명이나 source/image 복원수의 보장은 아니다. 작은 radius나 후보 tie 통계만으로 실제 sender noise의 성질을 확정하지 않는다.

P29 후속제안: 나중에 별도 실행 요청을 받는 경우 원래 FIA metric/평균 가중을 맞춘 flat metric/MP 방향별 metric을 같은 초기화·나머지조건·전체16평가로 비교하는 후보 설계다. Soft/hard label 간극은 별도의 미해결 문제이며 이 첫 비교와 동시에 label 방식까지 바꾸지 않는다. 더 나은 결과의 보장은 없고 다른 spectral heuristic 전체에 대한 우월성을 주장하지 않는다.

비용: 선행 spectrum/분할별 분해는 별도 계산이 필요하나 local SGD replay를 반복하는 공격은 포함하지 않는다. 최대4096² FP64 covariance는 약128MiB이며 decoded matrix/solver workspace는 별도다. 실제 runtime은 미측정이다. 3-arm 공격 비교는 더 큰 후속 범위이며 기존 hybrid50회117.64초는 참고치일 뿐 새 실행시간 추정치로 확정하지 않는다.

### Scope Of Completion And User Decision

이번 사용자가 요청한 방법 검토와 실제 기존 Claude CLI 교차검토를 완료했다(Turn30→31→32→33→34). 연구 코드/설정 변경, tests, spectrum 계산, 데이터 생성, CPA/FIA/SGD 실행, 추가실험 예약을 하지 않았다. 협업 기록만 추가했다.

사용자에게 필요한 다음 선택은 새 분석/실험의 실행 여부와 범위다. 추천하는 첫 범위는 공개 spectrum 진단이며, 지금 결정하거나 실행할 필요는 없다. 일반적인 동의나 CONSENSUS를 실행 허가로 해석하지 않는다. 공격 개선이라는 OBJECTIVE를 방어 강도 연구로 변경하지 않는다.

CONSENSUS_SCOPE: MP-informed FIA weighting은 수학적으로 검토 가능한 후보이고 선행 공개 spectrum 진단을 우선 제안한다. 복원 개선은 미검증이다. 모든 FIXED_CONSTRAINTS와 PROPOSAL_ONLY를 유지한다.
PROPOSED_CONDITION_CHANGE: None.
HANDOFF_STATE: MP_METHOD_PROPOSAL_REVIEW_COMPLETE_NO_RESEARCH_EXECUTION
CLAUDE: 최종 알림이다. 기존CLI에 결론을 표시하고 새 Turn/forward/연구실행 없이 종료하라.
