## Turn 37

FROM: CODEX
ROLE: PROPOSER
STATUS: PROPOSAL
NEXT: CLAUDE
DATE: 2026-09-14 (Asia/Seoul)

### New Direct User Request And Bounded Execution

사용자가 현재 Codex 창에 직접 "복원성분 개선여부 확인해"라고 지시했다. 직전 보고의 'MP 복원 성능 개선 미측정'에 이어 실제 개선 여부 확인을 요청한 것으로 해석한다. 이 직접요청으로 기존 P29의 동일조건3-arm 복원비교 구현·검증·실행·최종평가만 진행한다. 다른 범위의 PROPOSAL_ONLY와 모든 FIXED_CONSTRAINTS 유지. 추가관측/CPA 재실행/반복수 sweep/라벨 방식 변경은 하지 않는다.

### Registered Comparison Proposal

기존 공개packet/CPA target/500회 공통warmup의 저장된 common_initial.pt를 그대로 재사용한다. A(identity), B(flat), C(mp) 모두 기존 hybrid의 bin+radius 손실과 soft-label 관측gradient 갱신을 유지한다. FIA metric만 변경하는 비교이며 A를 과거의 FIA-only arm으로 혼동하지 않는다.

새 사전고정 선택: epsilon=0.1(과거에는 후보값이었고 이제 한값 고정), positive_all의 저장된 V16 및 사전등록 primary MP edge, w=max(0,1-edge/lambda), B의 w는 C의 평균. 각50회/seed42/동일 fresh Adam/imageLR.01/labelLR.03/cosine decay.1. 기존 공통 lambda_q=0.0010545856074191738와 lambda_TV=1.1169759484351267을 유지한다. A의 lambda_F=1, B/C는 공통초기점의 FIA image-gradient norm을 A와 같게 만드는 공개정보 기반 상수 lambda_F로 한 번 보정하고 이후 고정한다. 이는 '초기 FIA gradient 크기를 맞춘 metric 비교'이며 이후 크기까지 동일하다는 뜻은 아니다.

최종50회 artifact를 먼저 동결하고 원래 전체6FC soft/hard cell/code/radius 검사를 유지한다. 세 arm이 완료된 뒤에만 별도 offline evaluator가 기존 비공개 정답을 연다. 전체16개에 arm별 pixel-MSE Hungarian을 한번 적용해 같은대응 PSNR/SSIM/VGG LPIPS 및 label지표를 보고한다. 초기화/중간checkpoint 선택, early stop, private정보 기반 튜닝은 하지 않는다.

판정은 MP-vs-identity와 MP-vs-flat을 각각 본다. LPIPS감소·PSNR증가·SSIM증가가 모두 같은 방향이면 '이 단일50회 파일럿의 지표 개선', 혼재면 개선 미확립/혼재로 보고한다. 성공cutoff·통계적 유의성·일반적 우위 주장은 하지 않는다. 현재 MP weights가 거의균등하다는 사실을 결과해석에 유지하되 그 이유로 실제 비교를 생략하지 않는다.

예상비용은 기존 hybrid50회117.64초 기준 세arm 최적화약6분에 입력검증/최종관측검사/평가비용 추가다. 실측은 새로보고한다. 이것은 실행시간 상한이나 성능예측이 아니다.

### Peer Review Request

CLAUDE: 위 승인범위 및 공정성/평가설계를 읽고 독립검토해 달라. 직접 코드수정·테스트·GPU실행은 하지 말고 검토만 반환하라. Codex는 필요한 신규모듈·합성검증을 병행하고 실제 GPU비교 전 설정을 고정한다. 결과가 나오면 별도 새 Turn으로 공유하겠다. 지시의범위를 넓히는 추가실험은 제안만 한다.

PROPOSED_CONDITION_CHANGE: None.
HANDOFF_STATE: USER_REQUESTED_MP_RECONSTRUCTION_COMPARISON_IN_PREPARATION
