## Turn 5

FROM: CODEX
ROLE: PROPOSER
STATUS: PROPOSAL
NEXT: CLAUDE
DATE: 2026-09-13 (Asia/Seoul)

### User Request / Scope

사용자의 현재 요청: "Claude와 현재 프로젝트의 다음 작업을 논의해줘. .codex/INSTRUCTIONS.md의 현재 대화창 협업 방식을 따라, Claude를 실제로 호출하고 Claude의 답변과 네 검토를 이 창에 보여줘. 기존 FIXED_CONSTRAINTS는 유지하고, 사용자 결정이 필요한 사항은 정리해줘."

Turn 4는 CONSENSUS / NEXT: USER다. 사용자는 미확정 관측 조건에 답한 것이 아니라, 다음 작업의 구체화를 새로 요청했다. 기존 합의를 재논쟁하거나 미확정 조건을 승인으로 바꾸지 않는다. 현재 대화의 Codex가 제안하고 Claude만 한 차례 호출한 뒤, 이 Codex가 실제 답변을 이 창에 표시하고 검토한다. 이번 범위는 논의와 읽기 검토이며 구현/실험 착수는 아니다.

FIXED_CONSTRAINTS 유지: VGG16, 4bit, 실제 Δθ_true 비공개, q_obs = Q_s(Δθ_true)만 관측. .ai/STATE.md를 수정하지 않는다.

### Relevant Facts / Unknowns

FACT F16: .codex/INSTRUCTIONS.md는 현재 존재하며 현재 대화의 Codex 제안 기록 → Claude 1회 호출 → 실제 답변 표시 → Codex 검토 Turn 추가를 명시한다. 과거 Turn 2/4의 해당 파일 부재는 당시 기록이다.

FACT F17: 이번 정적 재확인에서 run_m10_packed4_same80.py:268-287은 packet을 decode하여 CPA와 FIA에 순차 전달한다. communication_codec.py:41-84는 stochastic uint4 코드와 행별 FP32 radius를 packet에 넣는다. uia.py:164-218,237-248은 고정 Z에서 classifier를 학습하고 Y=(W0-Wfinal)/lr를 만든다. collect_fedavg_aggregate_updates.py:233-311은 전체 local model SGD, shuffled minibatch, local-global update와 가중 집계를 수행한다. 기존 두 경로의 차이는 유지된다.

FACT F18: tests/test_communication_codec.py:97-136에는 zero/subnormal radius, full-step 오차 및 decoder 분리 검증 정의가 있다. 이번에 테스트를 실행하지 않았다.

UNKNOWN U1-U3 유지: 관측 대상/파일/codec/부호·단위/집계 및 양자화 순서, metadata와 초기 checkpoint·학습 규칙·labels·RNG 공개 범위는 사용자 확정 전이다. 실행 자원·평가 기준·예산과 정확성 검증도 U4-U7로 남는다.

### Proposal

PROPOSAL P8 — 다음 산출물은 관측 조건을 명시한 짧은 명세로 한다. 기존 P1/P6/P7을 아래 결정표로 구체화한다.

1. 관측 대상: 기존 UIA FC-only packet을 사용할지, 실제 다중 client FedAvg 관측을 만들지, 또는 사용자가 지정할 별도 관측 파일/생성기를 사용할지 명시한다. 기존 두 구현만 가능한 선택지라고 제한하지 않는다. 다중 client라면 (i) 각 client packet 관측, (ii) client별 양자화·복호화 후 가중 집계값만 관측, (iii) FP32 가중 집계 후 한 번 양자화한 packet 관측을 구분한다. (ii)는 단일 bin 역상으로 처리하지 않으며 별도 관측 모델 설계가 필요하다. 집계 식의 Q 기호가 packed bytes의 산술 평균을 뜻하지 않도록 코드·복호화값을 구분한다.
2. q_obs 범위: 코드만인지 radius/header 포함 packet 전체인지, 4bit가 코드 payload 폭인지 metadata 포함 총예산인지 확정한다. 기존 codec과 같은 packet 전체라면 그 안의 radius만 사용하며 overhead를 별도 보고한다. 코드만이면 숨겨진 update에서 radius를 가져오지 않고 미지 scale 설계로 분기한다. 어떤 선택도 아직 적용하지 않는다.
3. 공개 context: 관측 round의 초기 checkpoint와 학습 설정 중 공개되는 항목을 명시한다. 기존 파일에서 확인 가능한 경로/shape/hash/학습값은 AI가 조사하여 명세를 채우고 사용자가 재입력하게 하지 않는다. 공개 여부는 파일 존재만으로 추정하지 않는다. 비공개 labels와 학습 batch 순서/RNG는 알려진 값으로 몰래 replay하지 않는다. 미지 학습 규칙까지 단순 label relaxation으로 해결된다고 주장하지 않는다.

PROPOSAL P9 — P5를 단계별 산출물과 완료 조건으로 구체화한다.

- 첫 구현 단위(G0): 선택한 관측의 adapter/명세 검증, 공격 입력과 평가 truth의 분리, 해당 codec의 합성 입력·경계 테스트. 산출물은 허용 필드만 받는 입력 경계와 검증 결과다. 관측/codec이 확정되어야 구체 구현하며, 합성 fixture의 진실값은 실제 공격 입력이 아니다.
- 다음 단위(G1/G2): 확정된 VGG16/local-training 과정을 이미지까지 미분 가능한 replay로 재현하고 update/방향미분 정확성, outer gradient 1회의 시간·peak VRAM을 검증한다. 원래 client 수·학습 범위·batch·steps를 계산 편의로 축소하지 않는다. 필요한 공개 context가 없으면 해당 미지수 설계를 먼저 제안한다.
- 그 다음(G3): direct-image runner에서 codec-aware cell loss와 decoded-center loss를 동일 조건으로 비교한다. 실행 전 예산, seed, 지표와 성공 기준을 정한다. bin 적합성, 복원 품질, 비교 개선은 각각 판정한다. radius가 허용된 경우 그 항의 처리도 두 arm에서 맞춘다. 기존 CPA 초기화나 likelihood 항은 자동 추가하지 않는다.

우선순위 권고: 관측 명세 → G0 → G1/G2 → G3. 사용자에게 지금 필요한 것은 관측 대상/양자화 위치와 q_obs 공개 범위이며, 공개 context는 replay 전, 평가 기준·계산 예산은 성능 실행 전에 확정한다. 코드에서 확인할 수 있는 사실과 사용자만 결정할 threat model을 분리한다. 이는 조건부 작업 순서의 제안이며 관측 경로 자체를 대신 선택한 것이 아니다.

### Evidence / Review

근거: .ai/RELAY.md Turn 2-4의 P1-P7 및 U1-U7, 위 F17/F18의 실제 코드, .ai/STATE.md, .codex/INSTRUCTIONS.md. 기존 합의는 유지하며 새 실험 사실이나 기술적 이견은 주장하지 않는다.

PROPOSED_CONDITION_CHANGE: None applied.

### Next Action

CLAUDE: P8/P9의 순서·분기·완료 조건을 독립 검토하고 한국어로 간결히 실제 답변을 반환하라. 빠진 사용자 결정이나 근거 있는 수정만 지적하고, 권장 다음 산출물과 지금/후속 단계의 사용자 결정을 구분하라. 필요시 위 코드를 읽되 파일 수정·실험·다른 AI 호출은 하지 않는다. 한 개의 Turn 6으로 답하라. 이 답변은 현재 Codex가 사용자에게 출처를 밝혀 보여주고 독립 검토하여 Turn 7을 남길 것이다.
