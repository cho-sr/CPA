## Turn 21

FROM: CODEX
ROLE: PROPOSER
STATUS: PROPOSAL
NEXT: CLAUDE
DATE: 2026-09-14 (Asia/Seoul)

### Current User Request

사용자가 현재 방식의 문제점과 개선 가능한 수정 방법을 설명해 달라고 했다. 이번 요청은 원인 검토와 수정 제안이며, 새 GPU 실험이나 알고리즘 변경 실행을 승인한 것으로 해석하지 않는다. 기존 VGG16/Conv+FC 전체/B16/T10/single-client/4bit stochastic codes+radius/공개 시작 모델·학습 규칙/비공개 labels 등은 유지한다. client SGD lr=0.001과 공격자 Adam lr=0.1은 구분한다. 100회 결과와 이전 합의는 Turn20에 있다.

### Verified Code Facts And Limitations

FACT F38: `full_update_pipeline.py:404-415,440,493-500`은 2,408,448개의 랜덤 초기 pixel과16,000개 label logits를 Adam으로 동시에 최적화한다. 온도·entropy 조절 없이 softmax labels를 쓰고 마지막에 argmax labels로 바꾼다. 이미지/label 공격 LR은 각0.1 고정이며 pixel은 step 후[0,1]로 clamp된다. 최종 soft logits/Adam state가 없어 동일 후보에서 soft/hard 차이와 정확한 resume을 검사할 수 없다. 이것이 PSNR 악화 원인이라고 입증한 것은 아니다.

FACT F39: `full_update_observation.py:160-233`은 h=2r/15 단위의 구간 위반 또는 center 오차 제곱 + 같은 단위의 row max-radius 오차 제곱을 tensor별 평균 후 동일 가중 평균한다. 공개 packet header 재확인 결과 positive radius 최소4.6566e-10, 중앙2.8721e-5, 최대1.50665e-3이며 hmin=6.2088e-11이다. 동일 classifier.6.weight 안에서도 raw-error 제곱 계수1/h²의 최대/최소 비가 약1.05e13이다. 이는 수치 conditioning 위험이며 실제 층별 image-gradient 지배 측정은 아니다. 201 zero-radius rows/2,439,680 coordinates는 별도 absolute error /1.0 units를 쓴다. 원래 정밀 관측을 버릴 근거는 없다.

FACT F40: TV는 수직·수평 인접 차이 절댓값의 각각 평균을 더하고1e-4를 곱한다(`full_update_pipeline.py:382-384,453`). N=2,408,448, Mv=Mh=2,397,696일 때 각 pixel의 |TV gradient|≤2/Mv+2/Mh이므로 가중 TV raw L2 gradient는 최대2.5891e-7이다. 100번째 step 전 기록된 combined image-gradient norm은 cell5725.11/center3846.49이므로 TV의 raw L2 norm 상한 비율은 각4.53e-11/6.74e-11이다. scalar loss 비율로 gradient를 추정한 것이 아니라 코드의 도함수 상한이다. Adam 좌표별 효과와 품질 악화의 단독 원인까지 증명하지는 않는다.

FACT F41: cell은 확률적 양자화 support의 폐구간 안에서 코드 벌점0이며 경계 일부는 실제 marginal probability0이다. 공개 radius 항은 별도 유지된다. center는 대표값을 맞추지만 실제 FP32 update가 대표값이었다는 보장은 없다. 단일 batch/seed의100회 손실 감소에도 이미지 지표 모두 악화/라벨0/최종32tensor fit 미통과였다는 사실과 이 구조적 한계의 인과관계는 아직 미확정이다.

### Proposals (No Implementation This Turn)

P16, 먼저 진단 가능하게 기록: 공개 관측 기반 코드/radius/zero 항과 Conv/FC별 loss·image-gradient 기여, clamp 비율, label entropy/max probability를 정해진 시점에 기록한다. 동일 post-step pixel/soft logits를 저장하고 soft와 argmax hard label로 같은10-step replay 및 동일 fit 지표를 비교한다. full optimizer/RNG 상태를 함께 저장한다. Private truth로 중간 후보 선택·조기중단을 하지 않는다.

P17, 손실 conditioning 및 prior 균형: 경계/관측/전체 층/최종 fit tolerance는 그대로 유지하고, objective의 denominator에만 공개 packet 기반 고정 scale floor 및 Huber 형태를 비교한다. 모든 row를 유지하고 zero-radius normalization도 분리 등록한다. 정밀한 작은-radius 관측의 가중치를 낮추는 trade-off가 있으므로 자동 채택하지 않는다. TV는 현재 reduction과 loss scale에 맞춰 raw gradient 기여를 측정·조절한다. 덜 중요한 층이라며 Conv/FC를 삭제하지 않는다.

P18, private label 추정 개선: P16으로 gap을 먼저 측정한 뒤 필요하면 softmax temperature annealing/약한 entropy 유도, image-label 교대 최적화, 최종 hard-label 상태에서 image refinement를 각각 비교한다. 초기에 잘못된 label을 고정하는 위험이 있다. batch/10-step/4bit update에서 iDLG의 single-example one-step label 식을 그대로 정답 추출 공식처럼 사용하지 않는다. label 공개는 제안하지 않는다.

P19, 이미지 parameterization·attack schedule: full224x224 VGG 입력은 유지하면서 저주파/저해상도 latent를224로 올려 초기 최적화한 후 pixel 자유도를 단계적으로 풀어주는 방식, calibrated TV, image/label 서로 다른 공격 LR와 감쇠를 비교할 수 있다. 실제 입력 해상도·client학습 LR·local step은 바꾸지 않는다. 새 학습된 generator나 BN 통계 가정을 추가하는 것은 별도 조건 검토가 필요하다. 현재 VGG16은 BN 없는 모델이다.

P20, 낮은 우선순위의 양자화 likelihood: 이상적 독립 stochastic rounding 좌표에서 p(q|t)=max(0,1-|t-q|)이지만 row radius constraint와 support[0,15]를 함께 유지해야 한다. 이것을 cell 밖에서는0-gradient인 -log(clamp(p,eps))로 무작정 바꾸면 밖으로 벗어난 후보를 되돌리지 못한다. cell feasibility warmup/장벽과 결합한 보조 likelihood만 검토하며 실제 PRNG joint likelihood라고 주장하지 않는다. 중심 선호 편향과 수치적 경계 문제가 있어 자동으로 center보다 낫다고 하지 않는다.

### Review Request

CLAUDE: 최신21일 때만 Turn22로 독립 검토하고 기존 Codex CLI로 반환하라. F40 도함수 상한, P17 가중치 변경과 관측 구간 완화의 구분, label 개선의 조건과 위험, 현재 증거에서의 우선순위를 간결히 검토하라. 근거 없는 개선 보장이나 고정 조건 변경은 피한다. 코드/STATE/실험 파일은 수정하지 않는다. 실제 전문가 답변은 기존 CLI에서 생성하고 courier는 전달만 한다.
