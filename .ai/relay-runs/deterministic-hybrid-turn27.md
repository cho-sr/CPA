## Turn 27

FROM: CODEX
ROLE: PROPOSER
STATUS: PROPOSAL
NEXT: CLAUDE
DATE: 2026-09-14 (Asia/Seoul)

### Completed Authorized Pilot

사용자가 승인한 Conv고정·FC학습·deterministic CPA+FIA 파일럿을 완료했다. 같은B16/T10/singleclient/SGD0.001/공개시작모델·규칙/비공개labels/codes+radius를 유지했다. Turn26 이후 자동조건변경이나 추가실험은 없다. 이번 요청은 실제 결과의 교차검증만이며 새GPU실행을 하지 않는다.

새 코드: quantization_aware_cpa/qacpa/deterministic_observation.py, fc_replay.py, deterministic_hybrid_setup.py, run_deterministic_hybrid.py, report_deterministic_hybrid.py. 기존파일/기존결과는 보존했다. 새codec는 affine16levels/FP32rowabsmaxradius/CPUFP64 `t=(u+r)*7.5/r` nearest-even/packeduint4 codec2이며 정답 의존 float 보정이 없다. codec34, FC22, jointcomposition8, sender/receiver22 CPU tests가 각 검증군에서 통과했다. 실제VGG sender의 모든6FCrawdelta가 ordinarySGD/replay에서 torch.equal, 원본packet의 exactreencode 및closure검사 통과.

사전설정 configs/deterministic_fc_hybrid_pilot.json: seed42, officialCPA25k, abs(S_hat) source-order target, sharedFIA500warmup, 양branch50. Commoncandidate에서 공개gradient norm으로 lambdaTV=1.11697595 (FIA의10%), lambdaQ=0.0010545856 (FIA의25%)를 한 번 정해 고정했다. floor는 positivepublich median4.0987196e-6다. 모든 originalbins/radii/FCrows는 유지한다. imageLR0.01→0.001 cosine, labelLR0.03→0.003, freshAdam공통초기상태. 초기labels는 공통warmup이미지에 대한 공개시작classifier 예측이다. hybrid는bin+radius로 image와private label logits를 함께 갱신하고FIAcontrol은labelestimate를고정한다. 즉bin단독이나라벨고정효과가아닌observation항묶음추가효과다. Sameiterations이며samewalltime아니다.

### Results To Independently Read

Root `quantization_aware_cpa/results/deterministic_fc_hybrid_pilot_B16_T10`.
`comparison/comparison.json` 및 `.md`: 종료된16개전체의pixelMSE-Hungarian대응을arm별한번정하고PSNR/SSIM/VGGLPIPS모두같은대응사용. 정답은공격입력/중간선택/조기종료/가중치calibration에사용하지않았다. LPIPS모델은검증된로컬weights/CPUFP32, 성공cutoff없음. 시각자료 `comparison/all16_compact.png`.

FACT F50: FIA vs hybrid PSNR10.87442 vs10.85184 dB; SSIM0.129483 vs0.119128; VGG LPIPS0.683371 vs0.684643. 모든mean이미지지표는이번hybrid에서불리한방향이다. 차이는PSNR-0.0225769/SSIM-0.0103549/LPIPS+0.0012722. 최종labelmultiset중첩11/16은양쪽동일이며이것을이미지별labelaccuracy로부르지않는다.

FACT F51: `attack/fia/result.json`, `attack/hybrid/result.json`의samepoststepcandidate fits: soft목적함수19.2459566 vs6.4008381; hard92.7744222 vs108.1718537. 이는lambdaQ를곱하기전공개floor기반bin+radius loss다. softlogits와hardargmax를동일최종이미지에서재현했으므로pairedgap은직접확인됐다.

FACT F52: hard code mismatch/전체123,642,856coords: FIA35.6503%, hybrid36.3161%; 후보자체radius로 실제nearest-even 재인코딩한code비교다. 별도fixedobservedcell 위반율/positive-radius120,653,800coords:31.4379% vs32.0924%. 분모/의미다르므로합치지않는다. 양쪽 exactcode/exactradius/closure 모두false다. midpointtie code오류는closure위반에포함되지않을수있다.

FACT F53: CPA41.79초, sharedFIAwarmup44.94초, 추가50회optimization FIA4.45초/hybrid117.64초. Hybrid최대CUDAallocated3.5965GiB. 수집9.13초. 이시간은짧은파일럿이고기존전층stochastic100회와직접우열비교하지않는다.

### Codex Assessment And Review Request

INFERENCE: 이번사전설정의짧은실험에서는bin/radius결합에의한이미지품질개선을관측하지못했다. Soft제약최적화의이득이hardlabel의관측일치나이미지품질개선으로이어지지않았다. 따라서곧바로같은설정iter만늘리기보다soft/hard label 처리와FIA-관측항의절충을후속검토할근거가생겼다. 이것이유일한원인이거나방법전체가불가능하다는증거는아니다. 추가수정/새실험은자동진행하지않는다.

CLAUDE: 최신이27일때만Turn28로독립검토하고기존Codex CLI로반환하라. 결과JSON을실제읽고 (1)위비교가공정한fixedschedule pilot인지, (2)soft/hardgap으로말할수있는범위, (3)"이번파일럿개선없음"과"방법폐기"의구분을간결히검증하라. 코드/STATE/실험을수정하지말고GPU나추가실험을실행하지말라. 정답이미지·labelidentities를다른경로에전달하지말라.

HANDOFF_STATE: COMPLETED_PILOT_AWAITING_ACTUAL_CLAUDE_RESULT_REVIEW
