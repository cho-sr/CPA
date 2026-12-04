# Signed end-to-end cell screen 결과 분석

작성: CODEX_PLANNER, 2026-09-16. 완료된 공개 로그·관측과 저장된 평가 결과만 분석했다. 새로운 학습, replay, 복원, 테스트 또는 비공개 정답 재평가는 실행하지 않았다. FACT는 저장 결과, DERIVATION은 공개 규칙과 수치에서 도출한 결론, INFERENCE는 원인 해석, PROPOSAL은 미실행 후속 제안이다.

결론: 실제 이미지가 만드는 SGD update에 cell penalty를 연결한 것은 확인됐다. 그러나 정확한 cell/code feasibility와 유의미한 이미지 복원은 확보하지 못했다. H0에는 공개 정보만으로 증명 가능한 라벨 모순이 있고, H1에서도 잔여 위반과 목적함수 간 gradient 충돌이 남는다. 실패를 단순히 “100 step 부족” 또는 “quantization-aware 자체가 불가능”으로 설명할 근거는 없다.

## 1. 비교 결과 — FACT

모든 arm은 동일한 naive 최종 이미지에서 새 optimizer로 출발했다. 각 100 step, 동일 이미지 optimizer와 TV, 동일 CPA target이다. H0는 초기 분류기 argmax, H1은 양수 마지막 bias 코드 클래스가 모두 포함되도록 할당한 고정 라벨 가설이다. low/high의 cell 가중치는 각각 0.024203 / 0.242030이다.

| 후보 | 평가한 라벨 | Cell loss | 코드 불일치 개수 | PSNR dB | SSIM | LPIPS ↓ |
|---|---|---:|---:|---:|---:|---:|
| x0 | H0 / H1 | 41.3172 / 22.9917 | 1,278,265 / 1,210,569 | 11.517332 | 0.284894 | 0.822925 |
| A_FIA | H0 / H1 | 39.3388 / 21.6291 | 1,343,205 / 1,258,247 | 11.516200 | 0.281668 | 0.813962 |
| B_H0_low | H0 | 0.570728 | 1,000,979 | 11.520689 | 0.281668 | 0.805334 |
| B_H0_high | H0 | 0.293740 | 986,296 | 11.521884 | 0.282772 | 0.806475 |
| B_H1_low | H1 | 1.563101 | 1,044,115 | 11.512781 | 0.276311 | 0.813547 |
| B_H1_high | H1 | 0.204078 | 996,857 | 11.521742 | 0.282701 | 0.808157 |

모든 x0/endpoint × H0/H1 평가에서 exact_feasible=false다. 위 표의 B arm은 해당 arm에서 최적화한 라벨로 평가한 값이며, 다른 라벨로 바꿔 평가한 값과 구분한다.

H0_high는 초기 대비 cell loss 99.289%, 코드 불일치 수 22.841% 감소. H1_high는 각각 99.112%, 17.654% 감소했다. 큰 거리의 제곱을 줄이는 것과 위반 좌표를 모두 없애는 것은 다른 목표다.

H1_high는 A_FIA 대비 PSNR +0.005542 dB, SSIM +0.001032, LPIPS -0.005805이다. 이는 관측된 작은 개선이며, 통계적 유의성이나 다른 배치로의 일반화를 주장하지 않는다. x0 대비 SSIM은 오히려 낮다. 저장된 전체 이미지 비교에서도 원본의 의미 있는 구조가 회복됐다고 보기 어렵다.

## 2. H0의 정확한 feasibility는 불가능 — DERIVATION

관측된 classifier.6.bias의 양수 코드 클래스는 12개다. H0는 이 중 7개 `[124,160,231,290,507,549,975]`를 포함하지 않는다. 각 클래스의 공개 코드는 `[2,1,1,3,7,1,1]`이다.

현재 sender 규칙은 hard-label mean cross entropy, 같은 B=16 배치 10회, SGD lr=0.001, momentum=weight_decay=0이다. 클래스 c의 배치 출현 수를 m_c라 하면, 실수 산술에서 마지막 bias update는

`Delta b_c = eta * sum_t (m_c/B - mean_i p_t(i,c))`.

고정 라벨에 c가 없으면 m_c=0이고 bias는 증가할 수 없다. FP32 반올림으로 update가 0이 될 수는 있어도 양수가 되지는 않는다. 반면 q_c>0의 cell 하한은 양수다. 따라서 H0에서 누락된 7개 좌표는 어떠한 이미지로도 해당 cell에 들어갈 수 없다. 이는 비공개 실제 라벨 없이 성립하는 필요조건 위반이다.

실제 CPU FP32 cell 하한을 사용하면 이 7개 좌표만으로 전체 equal-tensor-mean cell loss 하한은 약 0.008625001이다. 이 하한은 최종 0.293740의 전부를 설명하지 않는다. 다른 좌표의 최적화 문제도 남지만, H0의 정확한 feasibility가 불가능하다는 결론에는 충분하다.

H1은 이 모순을 제거한다. 그러나 12개 클래스의 존재만 보장할 뿐, 나머지 슬롯·다중도·이미지별 클래스 배정이 옳다는 보장은 없다. 양수 코드의 역명제(존재하면 반드시 양수)와 q<=0이면 부재라는 주장은 성립하지 않는다. H1의 feasibility는 UNKNOWN이다.

## 3. 손실과 전역 불일치 비율은 일부 구조를 가린다 — FACT / DERIVATION

손실은 6개 텐서의 평균을 동일하게 더한다. 손실값 중 3개 bias 텐서의 합계 비중은 x0/H0 99.9941%, x0/H1 99.9906%, H0_high 종료 99.3717%, H1_high 종료 99.3189%다. 이 값은 **loss 비중**이며 gradient 비중으로 해석하지 않는다.

| 텐서 | H1_high 종료 cell 위반 비율 | H1_high 텐서 cell penalty |
|---|---:|---:|
| classifier.0.bias | 59.644% | 0.763608 |
| classifier.0.weight | 0.545% | 0.001338 |
| classifier.3.bias | 47.925% | 0.425030 |
| classifier.3.weight | 2.548% | 0.006422 |
| classifier.6.bias | 1.900% | 0.027491 |
| classifier.6.weight | 0.127% | 0.000580 |

H0_high에서도 첫 두 bias의 58.203%, 45.923%가 cell 밖이다. 작은 수치 허용오차만 남은 상태가 아니다. H1_high의 텐서별 최대 위반은 3.245~6.275 s다.

전체 123,642,856개 관측 코드의 99.198723%는 0이다. 공개 histogram만으로 계산하면, 가상의 전부 0인 update도 **관측 s를 고정한 코드 비교에서만** 99.198723% 일치하고 990,722개가 불일치한다. H1_high의 불일치는 996,857개다. 따라서 전역 일치율 약 99.2%를 성공 근거로 삼을 수 없다. 이는 zero-update 실험이나 실제 이미지가 zero update를 만들었다는 주장이 아니며, scale 재추정 또는 exact cell feasibility를 통과했다는 뜻도 아니다.

## 4. 후반에는 FIA+TV와 cell gradient가 충돌 — DERIVATION

코드에서 `g_total = g_base + lambda_cell*g_cell`, `base = FIA + 0.1*TV`다. 저장된 세 norm으로 gradient cosine을 복원할 수 있다:

`cos = (||g_total||² - ||g_base||² - ||lambda*g_cell||²) / (2||g_base||||lambda*g_cell||)`.

아래 수치는 마지막 업데이트 직전(iteration 100, 이미지 99회 업데이트 후)이다. norm 반올림에 따른 근사값이며, FIA와 TV를 따로 분리한 gradient 결과는 아니다.

| Arm | ||lambda*g_cell|| / ||g_base|| | 두 gradient cosine |
|---|---:|---:|
| H0_low | 0.9933 | -0.9918 |
| H0_high | 0.8556 | -0.8476 |
| H1_low | 1.0015 | -0.9954 |
| H1_high | 0.9500 | -0.9519 |

특히 low arm은 거의 같은 크기의 반대 방향 gradient가 상쇄된다. high에서도 충돌이 강하다. 초기에는 반대로 cell gradient가 지배적이었다: 가중 cell/base norm 비율은 low에서 약 957~1,434배, high에서 약 9,567~14,343배였다. loss 크기 기준으로 설정한 lambda가 gradient 균형까지 맞춘 것은 아니다. Adam 때문에 10배 gradient가 10배 실제 픽셀 이동을 의미하지도 않는다.

H1_high의 최소 기록 cell loss는 iteration 24 직전 0.194822였고, 마지막 endpoint는 0.204078이다. 이후 FIA+TV loss는 감소했다. H0_high도 iteration 81 직전 0.292016 이후 마지막 0.293740이다. 이는 고정 가중합이 정확한 cell 만족보다 두 목적의 절충을 택하고 있다는 해석을 지지한다. endpoint 변경이나 best-step 사후 선택에는 사용하지 않았다.

모든 step의 pixel clamp 비율은 0이다. [0,1] 경계에 이미지가 걸려 멈췄다는 설명은 이 로그와 맞지 않는다. full-size replay 경로 일치 및 합성 미분 검증은 통과했다. 검증이 모든 구현 결함을 배제하는 것은 아니지만 gradient가 단순히 끊겨 있었다는 설명은 지지되지 않는다.

## 5. 작은 픽셀 변화와 큰 feature 변화 — FACT / INFERENCE

| 후보 | 평균 feature L2 norm | 고정 CPA target과 cosine |
|---|---:|---:|
| x0 | 21.787 | 0.930519 |
| A_FIA | 24.255 | 0.930178 |
| H0_low | 76.958 | 0.824886 |
| H0_high | 93.750 | 0.664201 |
| H1_low | 68.132 | 0.848510 |
| H1_high | 92.977 | 0.682516 |

H1_high의 평균 feature norm은 초기의 약 4.27배지만, x0로부터 픽셀 RMS 변화는 0.007068(0~1 범위), 약 1.80/255다. H0_high도 약 4.30배와 0.007132다. 관측 사실은 작은 픽셀 변화가 큰 feature 변화를 동반했다는 것이다. 원본 구조 회복보다 모델 반응을 바꾸는 방향으로 cell fitting이 진행됐을 가능성이 있지만, 정확한 기전이나 feature norm 증가 자체가 실패 원인이라는 인과관계는 아직 증명되지 않았다.

FIA가 붙잡는 target도 정확한 정답 feature가 아니다. 이전에 완료된 corrected stage diagnostic에서 현재 naive target은 실제 feature와 embedding matching 기준 평균 cosine 0.311605, image matching 기준 0.141264였다. 이번 run에서 이 target은 고정됐다. 따라서 target cosine 하락을 그대로 복원 악화로 해석하거나, FIA 가중치를 강화하면 해결된다고 단정할 수 없다. 현재 endpoint의 정답 feature cosine은 이번 평가에 없으므로 추정하지 않는다.

A_FIA도 x0보다 FIA+TV objective가 약간 높게 끝났다(0.074854 → 약 0.077034). 새 Adam continuation의 작은 교란이 있었으므로 “100 step이면 최적점에 수렴했다”는 전제도 두지 않는다.

## 6. 다음 방향 — PROPOSAL, 미실행

1. 공개 마지막 bias 양수 코드 누락 가설은 정확한 feasibility 후보에서 제외한다. H0를 오래 돌리는 것으로 이 모순은 해결되지 않는다. H1을 참 라벨이라고 부르지는 않는다.
2. 먼저 동일 H1·시작 이미지·TV·cell 가중치·예산을 유지하고 FIA 가중치만 1과 0으로 비교하는 제한된 실험을 제안한다. 현재 약한 CPA target의 유지 압력이 cell 만족을 방해하는지 분리하는 목적이다. 양쪽 모두 실제 hard-label update의 6개 텐서 cell/code 위반을 평가한다. cell loss만 감소하고 위반이 남으면 성공으로 판정하지 않는다.
3. 그 결과와 별개로 정확한 feasibility를 목표로 한다면 고정 soft penalty의 한계를 다뤄야 한다. 위반을 우선 줄이는 단계와 이미지 prior 단계의 분리 또는 제약 최적화를 검토할 수 있으나, 현 결과만으로 특정 알고리즘의 우월성은 정해지지 않는다. 라벨 배정·다중도 불확실성도 공개 정보만으로 다뤄야 한다.
4. feature norm을 현재 x0에 강제로 맞추거나 정답 feature norm으로 고정하는 변경은 제안하지 않는다. x0 자체가 부정확하고 비공개 정보는 공격에 사용할 수 없다. 후속 진단에는 텐서별 violation, nonzero-code 구간의 mismatch, FIA/TV 각각의 gradient 방향을 기록하는 것이 유용하다.

## 근거와 산출물

- [실행 보고서](../../execution-results/CPA_SIGNED_E2E_CELL_SCREEN_20260916/report.md)
- [공개 summary와 endpoint profiles](../../../quantization_aware_cpa/results/signed_e2e_cell_screen_B16_T10_20260916/summary.json)
- [공개 histogram/등록 조건](../../../quantization_aware_cpa/results/signed_e2e_cell_screen_B16_T10_20260916/registration.json)
- [공개 라벨 가설](../../../quantization_aware_cpa/results/signed_e2e_cell_screen_B16_T10_20260916/label_hypotheses.json)
- [저장된 이미지 지표](../../../quantization_aware_cpa/results_private/signed_e2e_cell_screen_B16_T10_20260916/report.md)
- [전체 이미지 비교](../../../quantization_aware_cpa/results_private/signed_e2e_cell_screen_B16_T10_20260916/all16_comparison.png)
- [이전 CPA target 진단](../../execution-results/CPA_SIGNED_STAGE_DIAGNOSTIC_REPAIR_20260915/report.md)
- [최적화 추이 그림](optimization_analysis.png), [PDF](optimization_analysis.pdf)

위 그림은 저장 로그의 pre-step loss를 완료된 이미지 step 0~99에 놓고, 별도 측정된 최종 loss/cosine을 step 100에 추가했다. gradient cosine은 step 99까지다. 그림 생성은 로그 가공이며 새로운 연구 실행이 아니다.
