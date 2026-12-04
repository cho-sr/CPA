Current Problem State

CURRENT ROLE UPDATE (2026-09-20): user assigns this Astra xhigh to CODEX_PLANNER,
the other existing terminal Luna to CODEX_EXECUTOR, and retains Claude Opus as
CLAUDE_REVIEWER. See `.ai/SESSION_ASSIGNMENT.md`. The approved new request is
original CPA on CIFAR-100, per-tensor deterministic quantization, bits8/7/6/5/4,
with execution delivered to Luna. Historical scientific constraints below are
preserved; the concrete successor scope is recorded in EXECUTION_HANDOFF.md.

WORK_MODE: THREE_CLI_ROLE_SPLIT
사용자 지시(2026-09-14): Astra ultra(CODEX_PLANNER)와 Opus(CLAUDE_REVIEWER)는
검토·제안·합의를 맡고, 별도 Astra high(CODEX_EXECUTOR)는 승인된 범위의 구현·테스트·실험을 맡는다.
세부 규칙은 `.ai/WORK_MODE.md`와 `.ai/THREE_CLI_ROLES.md`를 따른다.
논의 세션과 미승인 작업에는 PROPOSAL_ONLY가 유지된다. 현재 실행 ID·승인·상태는 `.ai/EXECUTION_HANDOFF.md`에서 확인한다.
아래 완료된 실험 기록과 과거 계획은 새 실행의 승인이 아니며, 이미 승인된 같은 범위의 재승인은 요구하지 않는다.

이 파일은 현재 문제의 기준 상태를 나타낸다.

새로운 작업을 시작하기 전에 Claude와 Codex 모두 반드시 읽는다.

OBJECTIVE
사용자가 달성하려는 최종 목표를 여기에 기록
4-bit quantized FedAvg update를 관측했을 때, 후보 이미지가 만드는 local update가
관측된 quantization bin 안에 들어가도록 직접 image를 최적화하는 공격을 구현한다.

FedAvg 에서 Quantization aware end to end FIA 를 성공시킨다.
FIXED_CONSTRAINTS
model: vgg16
bandwidth: 4bit
quantization_rounding: deterministic (사용자 재확인: 2026-09-14, "우리는 deterministic 방식을 채택했어"). 향후 설계·판정은 이 조건을 따른다. 기존 stochastic packet/실험을 deterministic 결과로 재해석하지 않는다.
training_scope: VGG16 Conv 고정, FC 전체 학습 (사용자 재확정: 2026-09-14, "conv는 고정")
observation_source: single-client local update (사용자 확정: 2026-09-13)
observation_layers: FC 전체 parameter update; 고정된 Conv의 update는 0 (사용자 FC-only 논의 및 "conv는 고정" 재확정: 2026-09-14)
public_observation: 4bit codes + 행별 radius 포함 packet (사용자 확정: 2026-09-13)
bandwidth_accounting: 값당 4bit; radius/header/manifest metadata 통신량 별도 보고 (사용자 확정)
starting_model: 해당 local training 시작 VGG16 가중치 공개 (사용자 확정: 2026-09-13)
training_rules: SGD·학습률·step·batch 순서 공개 (사용자 확정: 2026-09-13)
private_information: 정답 이미지·실제 FP32 update 비공개; labels 우선 비공개
실제 update Δθ_true는 보이지 않고

    q_obs = Q_det(Δθ_true)

만 관측
사용자 승인 없이는 수정 금지
KNOWN_FACTS
F1: 새 Conv+FC 관측은 기존 FC-only 관측으로 대체할 수 없으므로 새 local training에서 수집한다.
F2: DLG 환경 torch 2.13.0+cu132, RTX 5060 Ti 16GB, 기존 VGG16 pretrained checkpoint가 있다.
F3: batch00/B16/T10 전체 Conv+FC 새 관측을 수집했다. 코드 69,178,772 B, radius 53,728 B, header 1,024 B, manifest 12,206 B.
F4: 재계산 outer gradient 1회 15.512초, 최대 PyTorch 할당 5,936,897,024 B. finite/nonzero 이미지 gradient를 확인했다.
F5: 실제 VGG16 모든 local prefix 1..10, 32개 tensor raw delta가 일반 SGD와 torch.equal이며 양자화 step 기준 오차도 0이다.
F6: 관련 281개 테스트 통과. cell/center 각 3회 파일럿 완료. 둘 다 hard-label 관측 폐구간 적합성 실패, PSNR 약 7.49 dB, label accuracy 0. 복원 성공·우위는 확립하지 않았다.
F7: 사용자 "반복수 늘려봐" 지시에 따라 Codex가 각 방식 100회로 증가시켜 실행 완료했다. 사용자가 100이라는 수를 직접 지정한 것은 아니다. 기존 seed 초기화에서 재실행했으며 변경 항목은 outer iterations 3→100뿐이다. 두 방식 첫 3회 수치는 파일럿과 정확히 일치한다.
F8: 100회 최종 cell/center PSNR 6.08976/6.02765 dB, SSIM 0.005472/0.005649, VGG LPIPS 0.864648/0.871043, label accuracy 모두 0이다. 양쪽 모두 3회 대비 PSNR·SSIM은 감소하고 LPIPS는 증가했다. hard-label 관측 적합성은 양쪽 32개 텐서 모두 미통과다. 100회에서 좋은 복원을 얻었다는 근거가 없으며 방법의 불가능 증명은 아니다.
F9: 100회 cell/center 실측 시간 1502.95/1501.64초, 최대 CUDA 할당 각 5,955,634,176 B. 최종 offline 평가와 기존 Hungarian 대응 기반 전체16쌍 LPIPS를 완료했다. 보고서 관련16개 테스트 통과. 결과는 quantization_aware_cpa/results/full_update_single_client_B16_T10/iterations_100_comparison/comparison.json에 있다.
F10: 위 F3~F9의 full-update 실행은 communication_codec.py의 uniform_affine_uint4_stochastic_v1을 사용했고 CPA embedding/FIA 항이 없었다. 사용자가 재확인한 deterministic CPA+FIA+local-update bin 결합 방식의 실행 결과가 아니다. 이 불일치를 사용자에게 알렸으며 기존 결과·packet은 보존한다.
F11: 사용자가 "짧은 실험 돌려보고 싶은데"로 파일럿 실행을 요청하고 "conv는 고정"으로 학습 범위를 확정했다. 현재 작업은 Conv 고정·FC 학습·deterministic packet에서 동일 CPA 특징을 사용하는 FIA와 FIA+bin/radius의 짧은 비교 구현·검증·실행이다. 원본 실험은 보존하며 새 관측을 수집한다.
F12: 새 deterministic FC 관측 수집이 완료됐다. FC6개 rawdelta가 일반SGD와 replay에서 torch.equal이며 sender의 exact packet 및 closure 검사를 통과했다. codes61,821,428 B, radii36,780 B, headers192 B, manifest4,631 B다. 새 관측 hash는946f848bd8df76b8c276c2d7babafc66c823b1162f664a818e47e09560671364다. 같은 공개관측만 사용하는 CPA25,000회는41.79초에 완료됐다. 초기FIA500회와 각branch50회의 사전설정 실행·평가 결과는F13에 있다.
F13: F12의 파일럿을 완료하고 전체16개를 종료후평가했다. FIA단독→hybrid: PSNR10.87442→10.85184dB, SSIM0.129483→0.119128, VGG LPIPS0.683371→0.684643. 이번 설정에서 이미지지표 개선은 없었다. 최종same-image soft관측목적함수는19.24596→6.40084로낮아졌지만hard는92.77442→108.17185로높아졌다. hard code불일치35.6503%→36.3161%, positive-radius cell위반31.4379%→32.0924%, exactcode/radius/closure는모두미통과다. labelmultiset중첩은양쪽11/16이며이미지별accuracy와구분한다. 공통warmup44.94초, 추가50회optimization FIA4.45초/hybrid117.64초, hybrid최대CUDAallocated3.5965GiB. 결과는results/deterministic_fc_hybrid_pilot_B16_T10/comparison에저장했다. 결과해석을Claude에게Turn27로요청했으며추가GPU작업은자동시작하지않는다.
F14: Claude가Turn28에서comparison.json과hybrid/result.json을직접읽고F13수치일치를확인했다. CodexTurn29로교차검토를마쳤다. 두arm의matchedlabelaccuracy는7/16이며공통초기대비argmax변화0/16을저장logits로별도확인했다. Hybrid soft확률분포는16개모두변했고L1거리행평균0.20266353이므로라벨갱신의영향이없었다고해석하지않는다. Source7개/plan/observation/CPA hash, 각50회완료, 공통초기값, 전체16평가의completion_validation검사모두통과했다. 단일짧은파일럿개선없음은방법불가능이나원인단독확정이아니다.
F15: 사용자 기존Claude세션의 직접지시 "공개 스팩트럼 진단"을 원본user메시지로 확인하고 해당범위만 실행했다(승인근거 .ai/relay-runs/public-spectrum-authorization-and-preregistration.md). F12 공개packet의 FC1 정규화스펙트럼 진단 완료: 양수전체/floor이상/양수floor미만 행수4002/2531/1471, MP중앙분위수 상대오차RMS0.7740/0.6546/0.8342, lambda16/edge1169.73/491.03/650.06. OK는 유한적합값 산출이며 모형합격이 아니다. 합성·수치59개test통과, 본진단CPU8thread9.0초(import/reportJSON쓰기/그림제외), Windowsprocess-lifetimepeakworking-set1,276,923,904B. 원래packet·계획·진단source의 실행전후hash일치. 결과는quantization_aware_cpa/results/public_spectrum_diagnostic_B16_T10/report.md에 있다. H구현·CPA/FIA·학습·복원·추가관측·3-arm은 실행하지 않았다. 기존조건과 나머지범위의 PROPOSAL_ONLY 유지.
F16: 사용자 직접지시 "복원성분 개선여부 확인해"에 따라 기존고정조건의 MP3-arm을구현·검증·실행·평가완료했다. 같은공개관측/CPA target/공통FIA500초기값에서 identity/flat/MP 모두동일bin/radius와labelgradient를유지하고각50회실행했다. epsilon0.1/positive_all V16, flat에서초기FIAgradient크기를맞춘lambdaF0.8443641815714253을flat/MP가공유했다. 전체16평가 PSNR/SSIM/LPIPS는 identity10.85184485/0.11912803/0.68464309, flat10.87724202/0.12337233/0.69474550, MP10.88154013/0.12504687/0.69411774다. MP-vs-flat은세이미지지표소폭개선방향이나MP-vs-identity는LPIPS악화로혼재다. Hard관측목적함수108.17185/132.97426/155.33167, 모든exactpacket/closure미통과. Identity최종pixels/logits와이미지지표는과거hybrid를정확히재현했다. 신규74tests통과, arm최적화합계약5.85분, 최대CUDAallocated3,863,607,808B, 평가14.47초. 입력/계획/source및평가artifact전후hash유지. 결과는quantization_aware_cpa/results/spectral_hybrid_B16_T10/comparison/conclusion_ko.md에있으며Claude최종읽기교차검토를Turn41로요청했다. 승인된비교완료후추가연구실행없음.
F17: Claude가 Turn42에서 comparison.json과 public_completion_audit.json을 직접 읽고 F16 수치 및 과거 hybrid 재현 일치를 확인했으며 ACCEPT/NEXT:USER로 종료했다. Codex는 이번 구성의 전반적 개선 미확립과 비채택 권고에 동의한다. 다만 MP-vs-flat의 작은 세 지표 개선은 실측 사실이며 측정 가능한 개선이 없거나 수치 잡음이라고 단정하지 않는다. 두 최종 후보 차이로 평탄한 지형이나 순위 불안정성을 확정하는 Claude I29는 추가 사실로 채택하지 않는다. 종료 보충은 .ai/relay-runs/mp-reconstruction-final-codex-review.md에 있다. 추가 연구 실행은 없다.
UNKNOWNS
U1: 충분한 복원 성능을 내는 데 필요한 outer iteration 수와 현재 품질 저하 원인 [NEEDS_EXPERIMENT]; 각 방식100회 실험은 완료했으며 반복 수 증가만으로 지표가 좋아지지 않았다.
U2: 다른 batch/seed/예산에서도 성립하는 center 대비 일반화된 성능 우위 [NEEDS_EXPERIMENT]; 현재 단일 batch/seed의 수치 차이만 측정했다.
U3: 현재 full-update 조건의 정량적 이미지 복원 성공 기준 [NEEDS_USER_INFO]; LPIPS<0.1 등 임의 판정선을 적용하지 않는다. 완료된100회 실행에는 추가 사용자 결정이 필요하지 않았다.
U4: deterministic codec 정의·구현 일치 문제는 신규deterministic_observation.py의affine16level/nearest-even/별도packedcodec로검증완료했다. legacy quantizer.py의정답의존float보정은사용하지않았다. 후속불확실성은이번FC-only설정에서soft/hard간극축소나가중치변경이복원품질을개선하는지다 [NEEDS_EXPERIMENT].
U5: MP-informed FIA의 다른seed/batch/예산에서의효과와실질적·안정적우위 [NEEDS_EXPERIMENT]. F16의고정50회비교에서는MP-vs-flat의작은이미지지표상승과MP-vs-identity의혼재를측정했다. 따라서단일실행밖으로일반화하지않으며추가실험은자동진행하지않는다.
ASSUMPTIONS
A1: 바꾸도록 요청받지 않은 기존 same80/B16/T10/SGD lr=0.001/momentum=0/weight_decay=0/dropout=0/정규화를 유지한다.
ACTIVE_PROPOSALS
P11: 전체 update packet + stochastic full-step cell loss + radius 적합성, 비공개 label logits와 직접 pixel 최적화.
P11은 기존 실행의 역사적 설계다. 현재 사용자가 재확인한 deterministic 조건에 맞지 않으므로 그대로 새 실행을 시작하지 않는다. 사용자 제안 CPA embedding + FIA + deterministic bin consistency의 구조 검토를 진행한다.
P12: 동일 SGD의 reverse 재계산 미분과 loss chunk checkpoint를 구현·검증했다. 전체 unroll의 초기 구현은 CUDA 메모리 할당 실패를 기록했다.
ADOPTED_PLAN
협업 운영 변경: 이미 열린 세 CLI를 논의용 Astra ultra / Opus와 실행용 Astra high로 구분한다.
기존 RELAY의 CODEX는 Planner만 의미한다. Executor는 `.ai/EXECUTION_HANDOFF.md`의
승인된 READY 작업을 받아 수행한다. 이번에는 지침만 변경했으며 새 연구 실행·모델 전환·자동 인계 연결은 하지 않았다.
최신완료작업: 사용자직접요청의 MP3-arm 복원성능비교완료(F16). 실제수치교차검토와보고로마무리하며새실험/튜닝/반복증가는시작하지않는다. 나머지PROPOSAL_ONLY와고정조건을유지한다.
최신 완료작업: Turn35로 전달된 사용자 직접요청의 공개스펙트럼 진단을 완료했다(F15). 결과와 해석을 보고한 뒤 종료하며 H구현·3-arm 또는 다른 연구실행으로 자동 확장하지 않는다. 아래는 이전 완료작업 기록이다.
현재 작업: Conv 고정, FC 학습의 deterministic CPA+FIA 비교 파일럿을 구현·검증·실행·평가 완료했다. 모델·데이터·B16/T10·SGD LR0.001·공개 범위를 유지했다. 실제 관측은 nearest-even affine uint4 codes+FP32 row radius로 별도 생성했으며 보정된 private float를 공개 관측으로 사용하지 않았다. CPA+FIA와 같은 설정의 CPA+FIA+bin/radius를 비교했고 이번단일파일럿에서는이미지개선이없었다. 결과교차검토후보고하며같은설정의반복증가나추가변경실험을자동실행하지않는다. 아래는 기존 stochastic 전층 실행의 역사적 기록이다.
CPA source separation 없이 직접 이미지를 최적화한다. center 비교 arm도 동일하다.
확장 실험보다 실제 VGG16 B16/T10 outer gradient 1회의 자원 검증을 우선한다.
합성 fixture 통과는 코드 검증이며 실제 복원 성공이나 VGG 메모리 검증을 대신하지 않는다.
해당 실제 자원 검증과 3회 파일럿을 완료했다. quantization seed와 정답 데이터는 공격 입력에서 분리했다.
batch00/B16/T10의 동일 관측·모델·학습 규칙·공개 범위·seed·손실 설정으로 cell/center 각 100회 순차 실행을 완료했다. 최종 hard-label 검사 및 고정된 후보의 offline 평가를 수행했다. 중간 후보 선택이나 조건 변경 없이 전체16개 이미지를 평가했다. 결과·설정·hash와 비교 그림을 저장했다. 자동으로 더 긴 실험이나 다른 설정을 시작하지 않는다.
OPEN_DISAGREEMENTS
P11/P12 방법의 핵심 수식 및 조건을 유지한100회 실행·보조 LPIPS·정확한 결과 보고에 이견 없음(Claude Turn19 ACCEPT). P13 snapshot 비교/P15 비용 분해는 후속 제안이며 이번 필수 범위로 채택하지 않았다. Claude는 LPIPS<0.1 현행 기준 주장과 Adam resume 설명을 정정했다. 성능 우위·복원 성공을 합의된 사실로 취급하지 않는다.
