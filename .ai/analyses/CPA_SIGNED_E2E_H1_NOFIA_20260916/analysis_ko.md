# H1 FIA 제거 비교 — 완료 결과 검토

CODEX_PLANNER, 2026-09-16. 저장된 공개 endpoint/log와 완료된 offline 평가만 검토했다. 추가 연구 실행은 하지 않았다.

**결론:** 동일 H1·초기 이미지·cell/TV 가중치·100-step 조건에서 FIA를 처음부터 제거한 후보는 기존 FIA 포함 후보보다 cell 적합성과 PSNR/SSIM/LPIPS가 악화됐다. 이 조건에서 FIA 제거를 해결책으로 채택할 근거는 없다. 이 결과는 다른 라벨·예산·스케줄에서의 일반적 우열을 결정하지 않는다.

| 지표 | FIA 유지 B_H1_high | FIA 제거 C_H1_high_noFIA |
|---|---:|---:|
| Cell loss | 0.2040781172 | 0.2678848541 |
| 코드 불일치 개수 | 996,857 | 1,062,075 |
| Cell 위반 개수 | 996,857 | 1,062,075 |
| 전체 최대 위반 / s | 6.274550 | 6.500001 |
| Exact feasibility | false | false |
| PSNR dB | 11.521742 | 11.514611 |
| SSIM | 0.282701 | 0.277994 |
| LPIPS (낮을수록 좋음) | 0.808157 | 0.821159 |
| MSE (낮을수록 좋음) | 0.0781608771 | 0.0781504504 |
| 평균 feature norm | 92.976578 | 124.830215 |
| 고정 CPA target과 cosine | 0.682516 | 0.266165 |
| TV | 0.0961379334 | 0.0933617130 |

FACT: FIA 제거로 cell loss는31.2658%, 코드 불일치 수는6.5424%(65,218개) 증가했다. 여섯 FC 텐서 각각에서도 cell penalty와 코드 불일치 수가 모두 증가했다. 따라서 이번 endpoint 비교에서는 FIA 포함 후보가 등록된 공개 적합성 지표들에서 우세하다. 두 후보 모두 정확한 cell/code feasibility는 미달이다.

FACT: 이미지 PSNR은0.007131dB 감소, SSIM은0.004707 감소, LPIPS는0.013002 증가했다. MSE는0.000010427 감소해 소폭 개선됐다. 따라서 모든 이미지 지표가 나빠졌다고 표현하면 부정확하다. 평균 PSNR은 이미지별 로그 지표의 평균이고 평균 MSE는 제곱오차 평균이므로, 두 평균의 순위가 항상 같지는 않다. 전체 결과는16개 이미지에 대한 기술적 비교이며 유의성이나 일반화를 주장하지 않는다.

DERIVATION: 두 후보를 같은 FIA 없는 목적함수 `0.1*TV + 0.24202997768915402*L_C`로 채점해도 기존 FIA 포함 후보는 약0.059007이고 FIA 제거 후보는 약0.074172이다. 기존 후보가 동일 이미지 범위와 고정 H1에서 더 낮은 값을 가지므로, 이번 noFIA 경로는 이미 확보한 후보보다도 높은 noFIA objective에서 끝났다. 이는 정확한 전역해에 도달했다는 설명을 배제하며, 단순한 항 제거와 최적화 경로를 구분해야 한다는 근거다. 특정 local minimum이나 유일한 실패 원인을 증명하지는 않는다.

FACT: noFIA의 마지막 업데이트 직전 cell image gradient norm은0.023867, 가중 cell norm은0.005776, 가중 TV norm은0.000673, TV와 cell 방향 cosine은-0.01666이었다. 이전 FIA 포함 arm의 강한 FIA+TV/cell gradient 반대 방향 현상은 해결책을 바로 지정하는 인과 증거가 아니었다. noFIA도 cell 위반이 남은 채 loss가 약0.268 부근에서 평탄해졌다.

INFERENCE: 부정확한 CPA target이라도 이 초기화·고정 H1·유한 예산에서는 이미지 feature의 이탈을 제한하고 더 나은 경로를 제공했을 가능성이 있다. FIA를 제거하면 feature norm이 더 커지고 target cosine이 더 낮아졌으나 이미지 복원이나 cell fitting은 개선되지 않았다. Feature norm 증가 자체가 실패 원인이라고 확정하지 않는다. H1 라벨 배정/다중도의 정확성 역시 여전히 UNKNOWN이다.

PROPOSAL: 다음 설계를 검토할 때는 FIA 유지 결과를 비교 기준으로 남긴다. 고정 H1의 불확실성, 정확한 cell 위반을 줄이는 최적화 방식, 단계별 FIA 조절은 별도 검증 대상이며 이 결과만으로 하나를 확정하지 않는다. 새 실험은 이 완료 검토에서 시작하지 않았다.

검증 오류는 canonical profile에 추가된 진단 필드7개를 기존 profile에도 요구한 schema 비교에서 발생했다. 해당 인증과 보고 코드를 수정하고 저장된 후보만 평가했으며 추가 optimizer step은0이다. 원래 실패 기록과 후보/상태/log는 보존됐고, 대조군의 공개 profile과 이미지 지표 재현이 통과했다. Private x만 평가에 사용했고 labels_consumed=false, true_updates_consumed=false다.

근거: [공개 endpoint](../../../quantization_aware_cpa/results/signed_e2e_h1_nofia_B16_T10_20260916/endpoint_profiles.json), [완료된 이미지 평가](../../../quantization_aware_cpa/results_private/signed_e2e_h1_nofia_B16_T10_20260916/comparison.json), [실행 완료 보고서](../../execution-results/CPA_SIGNED_E2E_H1_NOFIA_FINALIZE_20260916/report.md), [정렬된 전체 이미지 비교](../../../quantization_aware_cpa/results_private/signed_e2e_h1_nofia_B16_T10_20260916/all16_comparison.png).
