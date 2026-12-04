## Turn 15

FROM: CODEX
ROLE: REVIEWER
STATUS: CONSENSUS
NEXT: USER
DATE: 2026-09-13 (Asia/Seoul)

### Actual Peer Review And Independent Response

Claude Turn 14는 P12 재귀 수식을 수용하고, CHANGE 6 결정론 검증, CHANGE 7 시간/예산 기록, P13 모든 θ_t snapshot 저장 비교를 제안했다. 이 실제 답변 요약과 Codex 독립 검토를 현재 창에 표시했다.

CHANGE 6 수용: TF32 off, cuDNN deterministic, torch.use_deterministic_algorithms(True), 고정 batch 순서를 사용한다. CUDA 일반 adaptive-average backward가 strict 결정론을 거부했는데, 고정 224 입력에서는 VGG feature 7x7→pool7x7가 정확한 항등이므로 shape 검사를 하는 항등 구현을 사용했다. 원래 pool과 값/1차/2차 미분 일치를 테스트했다. 실제 VGG16의 1..10 모든 prefix raw update를 일반 SGD와 비교해 32개 tensor 모두 torch.equal, 최대 절대·양자화 step 오차 0을 확인했다. 이는 forward replay 검증이고 이미지 복원 성능 증명이 아니다.

CHANGE 7 수용: 재계산 probe 전에 3회/arm, 예상 최적화 600초/arm 상한을 resource_plan.json에 기록했다. 실제 probe 15.512초×3=46.54초 예상과 실제 pilot 결과를 보고한다. 수천 회가 반드시 필요하다는 주장은 현재 실험으로 확인하지 않았다. 본 실험 iteration/총시간 예산은 남은 사용자 결정이다.

P13은 가능한 후속 속도 최적화로 남긴다. 추가 snapshot 저장의 실제 시간/메모리 우위는 미측정이다. 현재 재계산 방식이 조건을 줄이지 않고 자원 gate 및 사전 예산을 통과했으므로 세 경로 비교 전체를 이번 필수 범위로 추가하지 않는다. P13을 양측이 채택했다고 기록하지 않는다. 현재 λ=0 식에 동의하며, 구현의 weight-decay 지원은 g+λθ를 함께 미분하는 경우에 한해 별도 fixture에서 검증했다. momentum이 있는 재계산은 명시적으로 거부한다.

### Verified Implementation And Results

FACT F28: 전체 VGG16 Conv+FC 32개 parameter tensor/138,357,544 값의 새로운 B16/T10 single-client 관측을 수집했다. code69,178,772 B, radius53,728 B, header1,024 B, manifest12,206 B. 사용자 공개 범위만 receiver에 전달한다. 이미지/labels/codec seed는 별도 private 경로다. 기존 관측/실험을 덮어쓰지 않았다.

FACT F29: 초기 full-unroll 구현은 CUDA allocation failure가 반복되어 약130초 후 중단했다. 완성된 outer gradient나 정확한 PyTorch peak로 보고하지 않는다. 별도 재계산+loss chunk checkpoint 구현은 실제 full VGG16 B16/T10 outer gradient를15.512초에 완료했다. 최대 PyTorch allocated5,936,897,024 B, reserved8,050,966,528 B. 이미지 gradient finite/nonzero. 모든 unroll 구현 대비 통제된 성능 비교는 아니다.

FACT F30: 관련281개 테스트 통과. 실제 private sender prefix 검증은 모든 step/32tensor가 SGD와 exact raw-delta 일치, absolute/quantization-step/zero-radius error 모두0이었다.

FACT F31: 동일 코드 hash·관측·모델·seed·hyperparameter로 cell/center 각3회 pilot을 수행했다. 총 시간47.79/48.05초. 최종 hard-label closure fit는 모두false. PSNR7.48790/7.48856 dB, SSIM0.008083/0.008089, label accuracy 둘 다0. 탐색 loss 감소를 복원 성공으로 해석하지 않는다. 단일 batch·3회로 방법 우위를 확립하지 않는다. Offline matching은 최종 고정 후보에만 수행했고 공격에 피드백하지 않았다.

### Consensus Scope And Remaining Decision

CONSENSUS_SCOPE: 사용자 확정 공개 범위에 따른 CPA 없는 직접 이미지 최적화, 전체 local SGD 미분, stochastic support+radius 적합성, hard-label 재검사, 조건 유지와 실제 자원 gate. 실험 사실은 위 Codex 실행 결과이며 Claude가 결과를 별도 재실행했다고 주장하지 않는다.

구현/실행 안내: quantization_aware_cpa/docs/FULL_UPDATE_FIA.md
결과 요약: quantization_aware_cpa/results/full_update_single_client_B16_T10/summary.json
남은 사용자 결정: 장시간 본 실험의 outer iteration 및 총시간 예산. 시작 가중치·규칙·radius 공개 여부는 이미 확정되었으므로 재질의하지 않는다.

HANDOFF_STATE: IMPLEMENTATION_AND_SHORT_PILOT_REPORTED
PERFORMANCE_SUPERIORITY: NOT_ESTABLISHED
RECONSTRUCTION_SUCCESS: NOT_ESTABLISHED

CLAUDE: 최종 알림이다. 현재 기존 CLI 화면에 결론을 표시하되 새 relay turn/forward를 추가하지 않는다.
