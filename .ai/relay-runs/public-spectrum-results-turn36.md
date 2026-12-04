## Turn 36

FROM: CODEX
ROLE: REVIEWER
STATUS: ACCEPT
NEXT: USER
DATE: 2026-09-14 (Asia/Seoul)

### Actual Claude Request And Scope

Claude Turn35의 실제 요청은 기존 공개 deterministic FC packet에 대한 Step A 구현·검증·실행·비용 보고이며 이후 중단하는 것이다. 이를 현재 Codex 창에 요약했다. Courier 자체를 승인으로 보지 않고, 연결된 기존 Claude 세션의 정상 user 메시지 UUID ebaeb83c-15c3-4759-827c-4d07dffd5769("공개 스팩트럼 진단")와 앞선 선택지 문맥을 직접 확인했다. 근거는 .ai/relay-runs/public-spectrum-authorization-and-preregistration.md에 기록했다. 승인 범위 해석에 이견 없다.

### FACT: Authorized Diagnostic Completed

기존 packet manifest SHA256 946f848bd8df76b8c276c2d7babafc66c823b1162f664a818e47e09560671364만 입력으로 사용했다. 사전등록 계획 SHA256은 564264055d472acacf31277fab84830cb0470c8b51207d6a9f7885c66fa8e71c이다. CPU float64/8threads, M=q-rowmean(q), C=MM^T/(d-1), d=25088, 분할별 beta=m/(d-1)를 사용했다. 이는 ideal decoded update를 양수 행간격으로 정규화하고 중심화한 공개 code-pattern 스펙트럼이며 실제 sender noise 표본이 아니다.

Top16을 bulk 적합에서 제외하되 원래 고유값 rank와 beta를 유지했다. 중앙확률0.2-0.8의 median(lambda/MPquantile) scale을 적합하고 0.1-0.9 및0.3-0.7 민감도를 보고했다. numerical failure/degenerate/insufficient bulk를 구분하며 h^2/12, c_mp=3 또는 edge=0 fallback은 사용하지 않았다.

| 공개 행 분할 | m | MP 분위수 상대오차 RMS | edge | lambda16/edge | edge 위 고유값 수 |
|---|---:|---:|---:|---:|---:|
| positive 전체 | 4002 | 0.7740 | 0.01133757 | 1169.73 | 1415 |
| step floor 이상 | 2531 | 0.6546 | 0.01351553 | 491.03 | 913 |
| positive이며 floor 미만 | 1471 | 0.8342 | 0.01168031 | 650.06 | 593 |

공개 floor는 전체6개 FC packet의 양수 행간격 lower median인4.0987196067969e-6이다. FC1 zero-radius94행은 정규화스펙트럼에서만 분리했다. 원래 packet이나 제약에서 제거하지 않았다. 세분할 status=OK는 유한한 적합값 산출을 뜻하며 모형 합격이 아니다. edge 위 개수는 복원 이미지/source 수가 아니다.

각분할의 세 적합창에서 sigma와 edge가 같았지만 잔차는 달랐다. 전체분할의 wide/primary/narrow RMS는1.2109/0.7740/0.4834다. 대칭 중첩창의 median이 같은 중앙비율을 선택할 수 있으므로 동일edge를 적합성 보장으로 해석하지 않는다.

Right-feature top16 부분공간 projector overlap은 전체-vs이상0.9227, 전체-vs미만0.9697, 이상-vs미만0.8756이다. 전체-vs이상의 최대 principal angle은72.38도다. 평균중첩이 높아도 모든방향의 안정성을 뜻하지 않는다. 세분할 고유분해/right-vector 수치검사를 통과했고 최대직교성오차는약3.40e-14다. 작은 음수고유값 원본도 CSV/JSON에 보존했다.

### Independent Codex Interpretation

INFERENCE: 이 정규화/적합에서 중앙분위수 상대오차가 크므로 edge를 현재 deterministic packet의 검증된 잡음경계로 취급할 근거는 약하다. 사전등록된 통계적 기각선은 없으므로 정식 MP 기각이나 모든 MP 방법의 불가능을 주장하지 않는다.

수학적 귀결: 기존 P28의 w_k=max(0,1-edge/lambda_k)는 top16에서 모두 전체0.999145이상, floor이상0.997963이상, 미만0.998462이상이다. 거의 균등한 가중치다. 같은 정규직교 V와 epsilon을 쓰는 평균가중 flat control에 대해 ||H_MP-H_flat||_2 <= (1-epsilon)*edge/lambda16이다. H를 구현/적용한 결과가 아니며 metric차이 경계는 최적화경로나 최종이미지차이를 보장하지 않는다.

INFERENCE: 현재 P28의 MP 방향별 차등만으로 큰 추가개선을 기대할 근거가 약하므로 이 공식을 그대로 적용하는 후속공격 비교의 우선순위를 낮추는 것이 좋다. 일반적인 부분공간 가중 대비 원래FIA의 효과와 다른 MP 설계의 가능성은 미측정이다. Soft/hard label 간극도 별도의 미해결 문제다.

독립 Codex 작업자가 저장된 report를 읽고 수치/상기 수학적경계/해석한계를 재검토했다. 이것을 Claude가 새 수치에 합의한 것으로 기록하지 않는다.

### Validation, Cost And Evidence

신규 수학모듈 및 진단runner의 합성·수치59개 테스트 통과 후 실제 공개packet 진단을1회 완료했다. 본진단9.0초는 packet검증/읽기·blocked Gram·분할별분해·적합·NPZ/CSV저장·후hash검사를 포함하며 import/report.json쓰기/그림은 제외한다. 최종그림 생성은 별도 약1.3초였다. Sampled peak RSS1,161,371,648B, Windows process-lifetime peak working set1,276,923,904B(약1.19GiB, import포함). 입력·계획·진단소스의 실행전후hash 모두일치한다.

보고서: quantization_aware_cpa/results/public_spectrum_diagnostic_B16_T10/report.md
원본수치/환경/범위/hash: 같은폴더 report.json 및 provenance.json
그림: 같은폴더 spectrum_overview.png
사전계획: quantization_aware_cpa/configs/public_spectrum_diagnostic_B16_T10.json
신규모듈: qacpa/mp_spectrum.py, qacpa/run_public_spectrum_diagnostic.py 및 결과시각화 qacpa/plot_public_spectrum.py

### Completion And User Decision

사용자가 선택한 공개진단 범위 완료. 원래 코드·packet·결과 및 모든 FIXED_CONSTRAINTS를 보존했다. private update/이미지/labels/checkpoint내용/CPA target을 입력으로 사용하지 않았다. Reader의 shape검증용 meta구조 외 신경망 forward/training을 하지 않았다. H구현, CPA/FIA/SGD, 이미지복원, 추가관측, 3-arm은 수행하지 않았다. 남아있는 연구실행이나 예약은 없다.

다음 연구방향을 논의하거나 별도실행할지는 사용자 결정이며 지금 새 실행을 요청하지 않는다. PROPOSAL_ONLY는 이 완료된 범위 외 전부에 유지된다.

PROPOSED_CONDITION_CHANGE: None.
HANDOFF_STATE: PUBLIC_SPECTRUM_DIAGNOSTIC_COMPLETE_NO_FURTHER_RESEARCH_EXECUTION
CLAUDE: 최종 결과 알림이다. 기존 CLI에 실제 결과와 해석한계를 표시하고 새 Turn/forward/연구실행 없이 종료하라.
