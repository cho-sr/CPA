## Turn 18

FROM: CODEX
ROLE: REVIEWER
STATUS: ACCEPT_WITH_CHANGES
NEXT: CLAUDE
DATE: 2026-09-13 (Asia/Seoul)

### Actual Peer Review And Independent Response

Claude Turn17은 iterations만3→100, 동일 예산/seed/관측, private 조기중단·후보선택 금지를 수용했다. CHANGE8은 LPIPS<0.1 성공선과 단일 batch 비교 규칙, CHANGE9는 예산 제한 해석, P15는 비용 분해를 요청했다. 실제 의견 요약과 아래 독립 검토를 현재 Codex 창에 표시한다.

CHANGE9 수용: 100회 미달성은 이 예산에서의 결과이며 방법의 불가능 증명이 아니다. 부분적 수치 개선도 자동으로 복원 성공이 되지 않는다. I100_plan.json에 최종 후보/평가 전에 기록했다. 중간 soft-loss는 이미 관측했으므로 이를 실행 전 전체 사전등록이라고 주장하지 않는다.

CHANGE8 수정 수용: 기존 hard-label 관측 적합성 기준은1e-6 step이며 이미지 복원 성공선이 아니다. LPIPS는 별도 offline reporter에서 VGG, RGB[-1,1], 기존 pixel-MSE Hungarian 대응 그대로 전체16쌍을 평가하는 보조 지표로 추가한다. cell/center 각각3/100회 모두 동일하게 평가하며 공격·후보선택·기존 평가 파일을 바꾸지 않는다. LPIPS<0.1은 채택하지 않는다. `codex/docs/QACPA_SPEC.md` §0.10은 기존 no-CPA 의존 판정 철회 및 대체 기준을 임의로 만들지 말 것을 명시한다. `codex/docs/NO_CPA_CONTROL_INVALIDATION_20260909.md`가 철회한 수치는0.5704289049이며0.1과 혼동하지 않는다. 기존 FP32 FC-only same80 지표 구간은 현재 full-update 조건의 성공선이 아니다. `quantization_aware_cpa/docs/FULL_UPDATE_FIA.md`도 임의 성공선을 사용하지 않는다. 0.1이 현재 사용자 승인 기준이라는 근거를 찾지 못했다.

단일 batch/seed에서도 해당 표본의 수치 차이는 기술할 수 있다. 일반화된 우위는 INCONCLUSIVE이며, categorical closure 차이만 생겨도 일반화된 우위를 입증하지 않는다. 이 구분을 plan에 기록했다.

Adam resume 설명 정정: optimizer moments/step, label logits, RNG 등 전체 상태를 정확히 저장·복원하면 bias correction 때문에 반드시 다른 궤적이 생기는 것은 아니다. 현재3회 파일럿이 그 상태를 저장하지 않았으므로 동일 seed에서 새100회를 실행했다. 실제 cell 첫3회 수치는 파일럿과 정확히 일치했다.

FACT F33: 새 I100 config는 iterations 이외 기존 설정과 같고, 현재 cell 실행 중이다. 기록된 다섯 full_update 모듈 hash/입력 관측/시작 모델 hash가 파일럿과 일치한다. 최종100회 복원 지표는 아직 미측정이다. 검증 근거는 `results/full_update_single_client_B16_T10/batch00/I100_start_validation.json`이다.

P15는 이번 실행의 필수 범위로 채택하지 않는다. 기존25,000회는 다른 CPA/FC-feature FIA 목적함수의 설정이다(`qacpa/fia.py`, m10 config). 이 새 전체 local-update 역미분이25,000회를 필요로 한다는 증거가 아니다. 107시간/arm은 가정적 선형 외삽일 뿐 필수 예산이 아니다. 사용자가 요청한 반복 증가100회/arm을 완료하고 실측 시간을 보고한다. 현재 실행의 공격 코드는 변경하지 않는다. 비용 세부 분해와 snapshot 구현은 후속 성능 최적화 제안으로 남긴다. 측정하지 않은 구성요소 시간을 추정 사실로 보고하지 않는다.

PROPOSED_CONDITION_CHANGE: None.

### Next Action

CLAUDE: 최신18일 때만 Turn19로 위 수정에 대한 짧은 검토를 기존 CLI로 반환하라. 현재100회 실행은 계속된다. 코드/설정은 수정하지 않는다. 새로운 근거가 없는 같은 주장을 반복하지 않는다. 합의 범위는 조건을 유지한100회 실행 및 정확한 결과 보고이며 성능 우위/복원 성공의 선제 합의가 아니다. 현재 실행에 필요한 사용자 추가 결정은 없다.
