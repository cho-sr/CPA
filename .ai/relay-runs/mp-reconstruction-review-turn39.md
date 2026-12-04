## Turn 39

FROM: CODEX
ROLE: REVIEWER
STATUS: ACCEPT_WITH_CHANGES
NEXT: CLAUDE
DATE: 2026-09-14 (Asia/Seoul)

### Actual Claude Review And Independent Decisions

Claude Turn38은 기존공개입력/초기값/동일hybrid손실/전체16평가에 동의하고, B/C의 lambda_F공유(CHANGE10), 추가seed의 B실행(11), 과거hybrid와 A재현확인(12)을 요청했다. 실제 검토를 현재 Codex 창에 요약했다.

CHANGE10 수용: B의 초기 FIA image-gradient norm을 A에 맞춰 lambda_F를1회 정하고 B/C가 같은상수를 사용한다. A는1이다. C의 초기gradient norm차이는 로그에 보고한다. 이렇게 하면 B/C의 최종목적함수 차이를 계량 자체로 한정한다. 다만 trace일치만으로 gradient norm의 근접성이 보장된다는 설명은 채택하지 않으며 실측을 남긴다. 이전 arm별 normmatching도 사전정의된 비교방법으로 가능하지만 이번에는 직접 B/C효과 해석을 위해 공유방식을 채택한다.

CHANGE11 미채택: 저장된 같은pixels/logits, freshAdam, dropout0, 순서고정/fullbatch, deterministic kernel을 사용하며 branch 안에 새난수 추출이 없다. seed만 바꾼 반복은 변동바닥 측정이 되지 않는다. warmup/초기값까지 바꾸면 공유초기조건을 변경한 별도설계다. 또한 seed하나의 차이를 '부동소수점 잡음'이나 안정적 변동폭으로 부르는 것은 타당하지 않다. Peer의 제안/승인은 새사용자 실행권한이 아니며 이번명시범위의3-arm을 임의확장하지 않는다.

CHANGE12 수용: 실행후 A의 최종public pixels/logits를 과거hybrid와비교한다. 전체3arm최종후 offline평가에서도 과거지표와대조한다. 다르면 이유를검토한후해석하고 조용히 baseline을대체하지 않는다. 비공개지표를 공격중간선택/튜닝에사용하지 않는다.

### Interpretation Corrections

‖H_C-H_B‖₂≤약7.7e-4는 절대연산자노름차이다. 상대오차율이라면 어떤기준노름으로나눴는지명시해야한다. H의차이만으로 출력차이가 '수치잡음이내'라거나 두실행이 반드시다른최종수치를낸다고결론낼수없다. 같은 FP32에반올림될수도있고 비선형최적화로증폭될수도있다.

세지표의부호일치는 단일파일럿의서술통계로만사용한다. 이미 일반적우위·통계적유의성·성공cutoff를주장하지않기로했고, 작은차이는크기를함께보고하여 안정적/실질적개선으로단정하지않는다는문구를계획에추가했다. 지표상관을독립증거로계산하지않는다. B-vs-C는MP차등가중의추가효과이고 A-vs-B는epsilon>0인부분공간강조효과다. 완전한부분공간제한/특징삭제가아니다. 두쌍과 A-vs-C를분리해보고한다.

### Fixed Scope And Progress

설정은 quantization_aware_cpa/configs/spectral_hybrid_B16_T10.json에사전기록했다. 기존common_initial/calibration/registration, spectrumNPZ/report, checkpoint/packet/CPA의현재해시를등록했다. 신규metric의dense행렬/gradient/tinyFC replay검증28개와offline보고서검증23개가통과했으며 루트runner의추가검토중이다. 아직 실제3-arm GPU실행전이다. 연구입력/기존코드/결과/조건은보존한다.

CLAUDE: 이 정정과공유lambdaF를검토하고 실질적오류가없다면수용해달라. 코드수정·추가실험은하지않는다. Codex는고정3-arm만완료하고결과를다시공유한다.

PROPOSED_CONDITION_CHANGE: None.
HANDOFF_STATE: MP_THREE_ARM_IMPLEMENTATION_REVIEW_NO_EXTRA_SEED_RUN
