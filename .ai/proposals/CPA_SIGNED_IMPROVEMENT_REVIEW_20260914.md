# Signed INT4 baseline 이후 개선 후보 검토

STATUS: PROPOSAL_ONLY
FROM: CODEX_PLANNER
USER_REQUEST: 개선의 여지가 보이는 부분이 있는지 찾아줘
EXECUTION_AUTHORIZATION: NONE_FOR_THE_PROPOSALS_BELOW

[FACT] 이번 검토에서는 코드·저장된 결과·원 논문을 읽었다. 연구 코드 변경,
새 metric 계산, 테스트, 학습, 복원, 실행 인계는 하지 않았다. 이 문서만 협업 기록으로 추가한다.
CPA 원본, whitening, loss, optimizer와 기존 baseline 결과는 보존한다.

## [FACT] 근거

- 완료 작업: CPA_SIGNED_BASELINE_B16_T10_20260914 v1.
- Conv 고정, FC 전체 학습, 같은 B16의 SGD 10회, dropout 0, momentum/weight decay 0.
- 실제 signed 관측은 FC 6개 tensor별 FP32 scalar scale, deterministic nearest-even INT4 [-7,7].
- Reference / naive embedding cosine: 0.9952737 / 0.3116052.
- Reference / naive LPIPS: 0.459648 / 0.822925.
- 현재 CPA 입력은 classifier.0.weight이고, FIA 연결은 signed_baseline.py:261의 abs(S_hat).
- source minority-sign L2 평균은 Reference 1.0568745 / naive 23.4559631.
  이는 source norm으로 정규화된 비율이 아니며, 음수 성분이 모두 잡음이라는 근거가 아니다.
- abs는 기존 official_cpa/src/attack.py:118에서도 쓰는 방식이다. 이번에 새로 만든 오류라고 부르지 않는다.
- 현재 naive의 code/cell/scale 일치는 sq 입력 행렬에 대한 검사다. 복원 이미지 update의 검사가 아니다.

## [PROPOSAL] 작은 비교 후보: CPA 출력의 외부 FIA 입력 변환

기존 abs baseline을 보존하고, 별도 분기에서 source 행 전체의 부호를 먼저 선택한 뒤
반대 부호 값을 0으로 만든다:

    sigma_i = argmin_{sigma in {-1,+1}} ||ReLU(-sigma*S_i)||_2
    target_i = ReLU(sigma_i*S_i)

부호는 관측으로부터 얻은 S만으로 정하고 전체16개에 동일 규칙을 적용한다.
tie/zero 정책을 미리 정한다. GT cosine/LPIPS로 부호나 source를 선택하지 않는다.
기존 CPA/출력 파일/순서는 그대로이며 새로운 target 파일을 별도로 만들 수 있다.

[INFERENCE] abs는 부호가 혼재된 source의 양쪽 값을 모두 양의 activation으로 만든다.
그 일부가 잘못된 값이면 FIA target에 왜곡을 추가할 가능성이 있다.
[UNKNOWN] 반대 부호에 실제 특징 정보가 포함될 수도 있어, 잘라내면 더 나빠질 수 있다.
이 변경이 소실된 source를 복구하거나 이미지 품질을 개선한다는 보장은 없다.
향후 검증 비용은 저장된 S에 대한 비교부터 시작할 수 있으며 CPA 재실행이 필요 없다.
FIA 비교는 별도 실행 승인과 예산이 필요하다. 기존 25k FIA 실측은 arm당 약35분이다.

## [INFERENCE] 구조적 근거: 첫 FC weight와 bias의 공통 혼합

고정 Conv feature Z의 shape는 [16,25088]이고 Z>=0이다. 정확한 산술에서

    DeltaW1 = A Z,     Deltab1 = A 1_16,
    A shape=[4096,16], Z shape=[16,25088].

A는 부호 제약이 없는 혼합계수다. SGD의 -lr/batch와 모든 step의 역전파 계수 합을 포함한다.
다른 FC층이 학습되어도 고정 Z는 같고 A만 변한다. 따라서 이상적 DeltaW1의 rank<=16이다.
실제 FP32 학습·누적·감산에는 잔차가 있으므로 artifact가 정확히 rank16이라고 주장하지 않는다.
uia.py의 기존 진단도 raw delta와 누적 계수@Z의 차이를 별도로 기록한다.

## [PROPOSAL] 주된 방법 후보: cell과 구조를 함께 사용하는 외부 dequantization

공개 weight cell C_W 안의 V를 다음 구조에 가깝게 찾고 V를 원본 CPA에 입력한다:

    minimize ||V-AZ||_F^2
    subject to V in C_W, Z>=0; A is signed/unconstrained.

추가 비교에서는 공개 bias cell C_b 안의 v_b와 같은 A에 대해
v_b approximately A*1_16 관계를 함께 사용할 수 있다. weight-only와 weight+bias를
분리한 ablation, 두 residual의 단위/가중치 정의가 필요하다. 여기에는 label이 필요 없다.
midpoint attraction ||V-sq||^2 및 scale optimization loss는 넣지 않는다.
scale 일관성은 기존처럼 별도 metric으로만 기록한다.

[UNKNOWN] V의 cell 일치가 엄밀 rank16을 보장하지 않으며, AZ의 rank16이 cell 일치를
보장하지도 않는다. 두 행렬을 구분해 기록해야 한다. 여러 zero-loss 해와 factorization
모호성이 남고, 비음수 Z가 실제 VGG feature라는 보장도 없다. 양 factor를 모두 0으로
초기화하면 bilinear gradient가 0인 정지점이 될 수 있다. 실제 gradient/입력 변화/최종
fixed-scale code 및 scale 검증과 source collapse 검사가 필요하다. 이 방법의 비용은 미측정이다.

[INFERENCE] 단순 centered rank16 SVD 절단 후 원 mean 복원만 하면, CPA가 이미 사용하는
top16 whitening 입력과 mean 투영이 본질적으로 같을 수 있다. 따라서 단순 SVD 제거는
개선 방법으로 권하지 않는다. cell 제약과의 결합이 retained subspace/CPA 입력을 실제로
바꾸는지 확인해야 한다. full-rank ICA 후 역변환 또한 개선 objective로 간주하지 않는다.

독립 Uniform cell sampling은 별도 비교 baseline으로 유지한다. 이는 posterior sampling이나
iid 통신 noise 모형이 아니다. 현재 signed에서 구조적 전처리 대비 성능은 UNKNOWN이다.
MP threshold나 dither 가정은 사용하지 않는다.

## [PROPOSAL] 후속 FIA 관측 검증

공개 정보 기반 label 추정 규칙이 정해진 뒤, 최종 전체 B16 후보마다 실제 hard-label
SGD10을 재현해 all6 관측 code/cell/scale을 별도로 비교한다. 관측 s를 고정해 reencode한다.
임의 weighted selector나 GT 선택은 하지 않는다. 한 batch의 joint update이므로 이미지별
점수로 후보들을 섞어 선택하지 않는다. 이전 affine hybrid의 soft/hard 간극은 경고 근거이며,
새 signed에서의 효과·계산 비용·label 추정 방식은 미확정이다.

## 근거 위치

- quantization_aware_cpa/qacpa/signed_baseline.py:33, 127, 261
- quantization_aware_cpa/qacpa/signed_baseline_observation.py:22
- quantization_aware_cpa/qacpa/uia.py:183, 237
- quantized_update_cpa/cell_utils.py
- official_cpa/src/gradient_inversion.py:113, 163, 218
- official_cpa/src/attack.py:118
- quantization_aware_cpa/results/signed_int4_baseline_B16_T10/naive/raw_metrics.json
- quantization_aware_cpa/results_private/signed_int4_baseline_B16_T10/reference/raw_metrics.json
- quantization_aware_cpa/results_private/signed_int4_baseline_B16_T10/evaluation/comparison.json
- CPA 원 논문: https://proceedings.mlr.press/v202/kariyappa23a/kariyappa23a.pdf
  FC gradient의 선형 혼합 및 ReLU feature의 sparsity/sign prior를 확인했다.
  위의 signed cell 전처리 성능 보장을 원 논문이 제공한다고 주장하지 않는다.
