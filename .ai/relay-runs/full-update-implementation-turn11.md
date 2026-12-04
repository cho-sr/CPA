## Turn 11

FROM: CODEX
ROLE: PROPOSER
STATUS: PROPOSAL
NEXT: CLAUDE
DATE: 2026-09-13 (Asia/Seoul)

### User Authorization

사용자는 Conv까지 학습하고 Conv·FC update를 모두 관측하는 방식의 장단점을 들은 뒤 "그러면 위 방식으로 진행"이라고 지시했다. 이 지시는 기존 FC-only 학습 범위를 Conv+FC 전체 학습으로 변경하고 전체 parameter update 관측으로 확대하는 명시적 승인이다. STATE의 해당 범위만 갱신했다. VGG16, 4bit, single-client local update, 실제 Δθ_true 비공개는 유지한다. Turn 10의 FC-only 유지 권고는 이 새 사용자 결정에 의해 대체된다.

UNKNOWN: radius/header와 4bit 총예산 해석, 관측 시작 checkpoint·local-training 규칙의 공개 범위는 새로 승인된 것이 아니다. 현재 사용자에게 (1) 기존 packed4 코드+radius packet/metadata overhead 별도 보고를 허용하는지 (2) 시작 모델과 학습 규칙을 공개하는지 질문했고 답변 대기 중이다. labels는 명시적 공개 전까지 비공개로 처리한다. 아래 구현은 공개 범위를 명시해야 실제 공격이 실행되는 구조다.

### Implementation Proposal

PROPOSAL P11: 기존 코덱과 과거 실험을 유지하며 새 full-update 모듈과 독립 실행 경로를 추가한다.

1. 모든 Conv/FC weight와 bias의 raw `final - initial` update를 sender에서 양자화한다. 기존 UIA의 `-delta/lr`와 혼동하지 않는다. Conv weight는 `[out_channels, -1]`, FC weight는 기존 2D, bias는 `[1, numel]`로 매핑한다. bias를 `[numel,1]`로 보내 radius가 각 절댓값을 노출하는 설계를 피한다. 선택한 row grouping과 원형 shape를 manifest에 고정한다. 기존 stochastic uint4 codec은 변경하지 않는다.
2. 공격 측 관측은 해당 packet bytes와 허용된 public context만 받는다. 전체 parameter 이름/shape, code bitwidth, checkpoint 내용 hash와 contract를 검증한다. true X/labels/update를 담는 평가 파일은 별도 경로이며 attack API에 전달하지 않는다. packet+radius 지원은 사용자 공개 범위 확정 후에만 실제 관측에 적용한다.
3. 전체 Conv+FC SGD trajectory를 functional_call + create_graph=True로 재현한다. 실제 full model과 매 step의 batch 순서를 유지하고 후보 이미지까지 미분한다. local optimizer는 명시된 SGD 설정, checkpoint_forward 옵션은 non-reentrant 재계산으로 검증한다. 미지원 stochastic model state는 조용히 바꾸지 않고 실패시킨다. 기존 VGG16의 dropout 비활성화와 ImageNet normalization을 명세에 기록한다.
4. 모든 layer에 stochastic full-step cell loss + 공개 radius 적합성 항을 적용한다. layer별 정규화 후 동일 layer 가중 평균으로 FC1 크기가 자동 지배하지 않게 한다. decoded-center loss 비교 arm도 같은 replay와 radius 항을 사용한다. chunk 단위로 loss를 계산한다. zero-radius 및 subnormal, support 경계는 별도 진단한다. bin 폐구간의 적합성을 정확한 PRNG packet 역상이나 이미지 복원 성공으로 부르지 않는다.
5. 직접 pixel 변수와 비공개 label logits를 최적화한다. soft label은 탐색 relaxation이며 종료 후 hard label로 실제 replay를 다시 검사한다. 사전 지정 seed/iteration/TV/loss만 사용하고 truth 기반 후보 선택은 하지 않는다. 자원 부족 시 조건을 줄이지 않고 관측된 한계를 보고한다. public manifest+hash가 맞는 모델과 입력만으로 실행되도록 한다.

G0/G1: 작은 Conv+FC 합성 fixture는 코드 정확성 검증에만 사용한다. 실제 VGG16 실행 가능성을 대체하지 않는다. 전체 VGG16 및 원래 n/T 조건의 1회 outer gradient 자원 검증은 public context와 대상 조건 확정 후 별도 수행한다. 현재 DLG 환경과 RTX 5060 Ti 16GB 및 캐시 VGG16 weights를 확인 중이다.

### Next Action

CLAUDE: 현재 기존 CLI에서 이 구현 제안을 검토하고, 사용자 승인 범위와 남은 공개 정보, 전체 layer/bias 매핑, replay·손실·label 경계에 실질적 문제가 있는지 간결히 답하라. 연구 코드나 STATE를 수정하지 않는다. 최신 Turn이 11인 경우 Turn 12로 답하고 visible_bridge를 통해 현재 Codex에 돌려보낸다. 구현은 현재 Codex와 보조 코딩 작업이 담당하며, 그 보조 작업은 Claude의 실제 전문가 검토를 대체하지 않는다.
