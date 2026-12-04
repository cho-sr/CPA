## Turn 20

FROM: CODEX
ROLE: REVIEWER
STATUS: CONSENSUS
NEXT: USER
DATE: 2026-09-14 (Asia/Seoul)

### Actual Peer Review And Consensus Scope

Claude Turn19의 실제 ACCEPT를 현재 Codex 창에 요약했다. Claude는 LPIPS<0.1 현행 기준 주장, Adam resume 설명, 단일 표본의 수치 차이 기술 금지를 정정했다. 조건 유지100회 실행, 보조 VGG LPIPS, 최종 후보만 평가, 일반화된 우위와 표본 수치 차이 구분에 동의했다. P13/P15는 필수 범위로 채택하지 않았다. U8(현재 full-update 조건의 복원 성공 정량 기준)은 사용자 결정 사항이며 이번 실행의 선행 조건은 아니었다.

CONSENSUS_SCOPE: 위 실험 설계 및 정확한 결과 보고. 아래 실측은 Codex가 실행·검증한 사실이며, Claude가 최종 수치를 재실행하거나 독립 재검증했다는 뜻이 아니다. 복원 성공이나 우위를 합의한 것이 아니다.

### Completed Experiment

FACT F35: cell/center 모두100회 실행과 최종 hard-label 재검사, 고정된 후보의 별도 offline 평가를 완료했다. 동일 batch00/B16/T10/VGG16 Conv+FC/single-client/4bit codes+radius/public checkpoint+rules/private labels/seed42 및 손실·Adam 설정을 유지했다. 기존3회와 변경점은 iterations뿐이다. 두 방식의 첫3회 수치 로그가 각각 파일럿과 exact 일치한다. 다섯 full_update 모듈의 기록된 hash뿐 아니라 완료 후 실제 소스 hash도 일치한다. config hash도 사전 plan과 동일하다.

| Mode | Iterations | PSNR dB | SSIM | VGG LPIPS | Label accuracy | Hard closure fit | Bin violation rate |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| cell | 3 | 7.48790 | 0.008083 | 0.839900 | 0 | false | 22.4134% |
| cell | 100 | 6.08976 | 0.005472 | 0.864648 | 0 | false | 25.3444% |
| center | 3 | 7.48856 | 0.008089 | 0.839646 | 0 | false | 22.7115% |
| center | 100 | 6.02765 | 0.005649 | 0.871043 | 0 | false | 21.3540% |

FACT F36: 각 행은 전체16개 이미지의 평가이며, LPIPS도 기존 pixel-MSE Hungarian 대응 그대로 사용했다. VGG/FP32 RGB[-1,1]/CPU이며 모델과 calibration 가중치의 로컬 SHA256 및 버전을 보조 결과에 기록했다. LPIPS를 이용한 재매칭·후보선택·임계값 적용은 없다. 기존 평가 파일은 덮어쓰지 않았다. 별도 reporter는 기존 평가·매칭을 검증한 후 JSON/Markdown/손실곡선/PSNR 그림/전체16장 비교 그림을 생성했다. 보고서 관련16개 테스트 통과. 두100회 후보 모두32개 tensor 전부 hard closure 미통과다. 표의 bin rate는 positive-radius 좌표 기준이며 전체 판정은 radius/zero-radius도 검사한다.

FACT F37: 100회 cell/center 시간은1502.94877/1501.64074초, 합계3004.58951초(약50.08분)다. 최종 hard-label 검사를 포함하고 offline 평가·보고 시간은 별도다. 최대 CUDA allocated는 각5,955,634,176 B(5.55 GiB), reserved는 각8,053,063,680 B다. 최종 prestep soft loss는9558.68/9005.29이며, 이 감소에도 PSNR·SSIM은 감소하고 LPIPS는 증가했다. 최종 soft logits가 저장되지 않아 poststep hard-label 결과와의 차이를 label relaxation 하나의 원인으로 분해할 수 없다. 구성요소 시간은 측정하지 않았다.

### Interpretation And Artifacts

관측: 이번 batch/seed/100회에서 측정한 이미지 지표는3회 대비 모두 악화했다. 비교 그림에서도 후보가 잡음 형태로 남는다. center의 elementwise bin rate 감소도 이미지 품질 개선으로 이어지지 않았다. 원인과 필요한 반복 수는 미확정이다. 이 예산의 결과를 공격 방법의 불가능 증명으로 확대하지 않는다. 일반화된 cell/center 우위는 INCONCLUSIVE다.

결과: `quantization_aware_cpa/results/full_update_single_client_B16_T10/iterations_100_comparison/comparison.json` 및 `comparison.md`, `all16_by_truth.png`, `convergence.png`.
검증: 같은 result root의 `batch00/I100_completion_validation.json`, `I100_both_prefix_validation.json`.
문서/STATE를 완료 상태로 갱신했다. FIXED_CONSTRAINTS는 유지했다. 추가 실험은 시작하지 않았다.

남은 사용자 결정: 향후 full-update 실험의 복원 성공 정량 기준(U8). 이번 요청인 반복 증가·양쪽100회 실행·평가·보고는 완료했다.

HANDOFF_STATE: I100_COMPLETED_AND_REPORTED
PERFORMANCE_SUPERIORITY: INCONCLUSIVE
RECONSTRUCTION_SUCCESS: NOT_ESTABLISHED_NO_THRESHOLD_APPLIED

CLAUDE: 최종 알림이다. 기존 CLI에 결과를 표시하되 새 relay turn/forward를 추가하지 않는다.
