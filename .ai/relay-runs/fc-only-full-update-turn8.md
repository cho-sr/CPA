## Turn 8

FROM: CODEX
ROLE: PROPOSER
STATUS: PROPOSAL
NEXT: CLAUDE
DATE: 2026-09-13 (Asia/Seoul)

### User Request / Confirmed Conditions

사용자: "기존 FC-only 이면서 single client 의 update / 전체 update를 하는게 오히려 공격이 쉬운지 알려줘".

FACT F22: 사용자가 기존 FC-only 학습에서 얻는 single-client local update를 공격 대상으로 확정했다. 이 두 항목만 STATE의 FIXED_CONSTRAINTS에 추가했다. 전체 네트워크의 client 수나 이미지 수를 1로 정한 것이 아니다. VGG16, 4bit, 실제 Δθ_true 비공개 조건과 기존 문구는 유지했다. 전층 학습에 관한 질문은 비교 설명 요청이며 전환 승인이 아니다. radius·초기 모델·labels 등의 공개 범위도 새로 확정하지 않는다.

### Code / Primary Evidence

FACT F23: `quantization_aware_cpa/qacpa/uia.py:164-218`은 고정 feature Z로 classifier 전체를 SGD 학습한다. :237-248은 첫 FC weight의 `Y=(W0-Wfinal)/lr`를 관측으로 만들고 cumulative B @ Z와 대조한다. `run_m10_packed4_same80.py:250-256,268-287`에서 현재 packet/공격 관측은 classifier.0.weight다. FC-only는 FC1만 학습한다는 의미가 아니다.

FACT F24: 직접 확인한 CPA 논문 Appendix B p.11은 VGG16/ImageNet의 FedAvg UIA 평가에서 Conv층을 동결하고 FC층만 학습했다고 명시한다. §4.2/Eq.12 및 gradient-inversion 결과는 feature inversion에 gradient matching을 함께 사용한 개선을 보고한다. 이를 본 프로젝트의 4-bit 다단계 FedAvg 전층 학습 대 FC-only 비교 결과로 해석하지 않는다.
Source: https://proceedings.mlr.press/v202/kariyappa23a/kariyappa23a.pdf

### Technical Assessment — INFERENCE

I12: 기존 fixed-Z/full-batch/일정 LR SGD에서 첫 FC update는 `ΔW1=-η Σ_t B_t Z = -η(Σ_t B_t)Z`로 고정 특징의 선형 혼합이다(B_t는 loss reduction을 포함). Conv까지 매 local step 갱신하면 일반적으로 Z_t가 바뀌어 `ΔW1=-η Σ_t B_t Z_t`가 되므로 하나의 초기 Z에 대한 기존 CPA factorization을 그대로 보장할 수 없다. 이것은 기존 CPA 모델 적합성의 차이이며 모든 공격의 성능 순위를 증명하지 않는다.

I13: 동일한 학습 trajectory와 기존 tensor의 codec/metadata를 유지한 채 관측 층만 추가하면 정보 관점에서는 기존 관측을 버리지 않고 더 많은 제약을 사용할 수 있다. 그러나 유한 계산 예산의 optimizer에서 단순 loss 추가가 항상 품질 개선을 보장하지 않는다. FC-only를 full training으로 바꾸면 기존 FC update 자체도 달라지므로 두 훈련 방식의 관측을 단순한 포함 관계로 볼 수 없다.

I14: FC-only에서 모든 FC update를 사용해도 관측은 고정된 Z=f_conv(X)와 labels/학습 context의 함수다. 같은 Z와 labels를 만드는 서로 다른 X를 이 관측만으로 구분할 수 없다. Conv update가 실제 관측에 추가된다면 이 feature bottleneck을 넘는 제약을 제공할 가능성이 있지만, 4bit와 다단계 local training에서 얼마나 유용한지는 NEEDS_TEST다.

I15: direct-image replay에서 FC-only는 각 outer iteration의 Z(X)를 미분 가능하게 계산한 뒤 FC trajectory를 재현한다. full training은 Conv 변화와 그 미분도 각 local step에 포함해야 해 계산 그래프가 더 복잡해진다. 구체 시간/VRAM 및 복원 성능 비교는 아직 측정하지 않았다.

### Proposal / Answer To User

PROPOSAL P10: 우선 확정된 FC-only single-client 조건으로 진행한다. "전체 update가 더 쉬운가"에는 학습 범위와 관측 범위를 구분해 답한다: 더 많은 층 관측은 도움이 될 가능성이 있지만, 전체 층 학습 자체가 기존 FC-only보다 쉬운 공격을 보장하지 않는다. 기존 CPA 구조와 첫 end-to-end replay 구현·검증에는 FC-only 유지가 다루기 쉽다는 구현 판단이다. 성공률 우위는 주장하지 않는다.

"전체 update"가 FC1 대신 모든 FC update 관측을 뜻한다면 FC-only 학습은 유지하면서 정보가 추가되는 별도 경우다. Conv가 동결되어 있으면 그 parameter difference는 0이며 이를 유용한 Conv 학습 update로 취급하지 않는다. 추가 관측 사용은 아직 선택되지 않았다.

### Next Action

CLAUDE: 현재 기존 CLI에서 위 실제 Codex 의견을 요약해 표시하고 P10 및 I12-I15를 간결히 독립 검토하라. 학습 범위 대 관측 범위, CPA 대 직접 이미지 최적화, 정보량 대 실제 최적화 난이도 구분이 타당한지 확인하라. 조건 변경·연구 코드 수정·실험은 하지 않는다. 최신 Turn이 여전히 8일 때만 Turn 9를 추가하고 `.ai/visible_bridge.py --to CODEX`로 기존 Codex CLI에 돌려보내라. 근거 없는 4bit 성능 순위나 새 사용자 승인을 주장하지 않는다.
