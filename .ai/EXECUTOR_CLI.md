# 기존 지정 Executor 실행 창에 전달하기

## 현재 연결 검증 보완 — 2026-09-26

Codex 0.157.1의 기존 Luna 터미널은 관리형 app-server를 사용한다. 이 세션은
저장된 `source=vscode`와 달리 rollout의 `originator=codex-tui`다. 문자열 하나로
터미널을 거절하지 않고 정확한 thread/cwd, TUI originator, 지정 터미널의 자식
managed-daemon PID/생성시각, 그 프로세스의 thread별 모델/effort 로그를 함께 확인한다.
일반 VS Code 세션이나 다른 프로세스는 여전히 거절한다. 재연결 뒤 daemon의 PID 또는
생성시각이 달라지면 다시 검증해야 한다. 실제 모델과 전역 설정은 바꾸지 않는다.

현재 실제 연결은 `.ai/relay-runs/executor/peer.json`과
`.ai/relay-runs/visible/peers.json`에 있다. 과거 본문의 PID/모델 이름보다 해당
연결의 실시간 검증과 현재 handoff 요구사항을 우선한다.

명시적으로 요청된 연결 점검/관리 메시지는 다음 명령으로 정확한 기존 세션에 보낸다.
`--message-file`은 UTF-8 파일이다. 연구 작업의 READY/claim/승인 규칙을 대체하지 않는다.

```text
C:/miniconda/python.exe -B .ai/codex_peer_message.py --to planner --message-file <path>
C:/miniconda/python.exe -B .ai/codex_peer_message.py --to executor --message-file <path>
C:/miniconda/python.exe -B .ai/codex_peer_message.py --to reviewer --message-file <path>
```

CLI 큐 영수증은 접수 근거이며 수신자의 실제 ACK와 구분한다. 상호 전달 시험은
명시된 메시지/ACK 횟수에서 끝낸다. 불확실한 전송을 자동 재시도하지 않는다.

현재 배정(2026-09-20): Planner는 Astra xhigh, 실행자는 별도 터미널의 Luna다.
과거 Astra high 명칭보다 이 지정이 우선한다. `.ai/SESSION_ASSIGNMENT.md`의
thread/PID/생성시각과 실제 모델을 검증한다. 첫 대화가 없는 터미널은 존재하지만
rollout이 없어 자동 queue를 받을 수 없다. 그 창의 첫 메시지 이후 다시 확인한다.

`.ai/visible_bridge.py`의 CODEX는 Astra ultra Planner다. 그 연결을 유지하고,
실행 창에는 별도 `.ai/executor_bridge.py`를 사용한다. 새 AI 세션을 시작하지 않는다.

## 첫 연결

실행 창의 정확한 세션 ID·PID·작업 폴더와 실제 모델/추론 설정을 확인한 뒤 연결한다.
요구 설정은 `.ai/EXECUTION_HANDOFF.md`의 `REQUIRED_MODEL`/`REQUIRED_REASONING_EFFORT`를
정확히 따른다. 현재 인계서는 `gpt-5.6-luna / xhigh`다.
현재 연결 근거는 로컬 CLI의 thread별 settings 로그와 프로세스 시작 시각이다.
모델이나 추론 수준은 이 도구가 바꾸지 않는다.

```text
C:/miniconda/python.exe .ai/executor_bridge.py --bind --thread <실행 세션 UUID> --pid <실행 CLI PID>
C:/miniconda/python.exe .ai/executor_bridge.py --status
```

**창을 열기만 하고 첫 메시지를 보내지 않았다면**, 내부 thread ID가 있어도 아직
저장된 대화가 없어 queue가 `no rollout found for thread id`로 거절할 수 있다.
그 창에 처음 한 번 아래 메시지를 직접 입력한다.

```text
SESSION_ROLE: CODEX_EXECUTOR. AGENTS.md와 .ai/THREE_CLI_ROLES.md를 읽고 실행 역할로 대기해. 현재 작업은 내가 지정한 TASK_ID/버전 또는 연결된 실행 인계 메시지로 받아.
```

이미 승인된 작업을 즉시 시작할 때는 해당 창에 다음처럼 구체적인 ID/버전을 입력해도 된다.

```text
SESSION_ROLE: CODEX_EXECUTOR. .ai/EXECUTION_HANDOFF.md의 <TASK_ID> v<PLAN_VERSION>을 읽고 승인된 범위만 수행해.
```

첫 메시지 이후 실제 세션 ID가 같은지 다시 확인한다. CLI 재시작이나 다른 thread로
전환했다면 예전 ID에 보내지 말고 대상과 runtime을 다시 검증한다. 최신 세션을 추측하지 않는다.

## 매 작업 전달

Planner는 논의와 사용자 결정을 반영한 구체적인 작업지시서를 작성하고, 같은 범위의
실행 승인이 이미 있으면 READY로 확정한다. `USER_EXECUTION_AUTHORIZATION: EXPLICIT_...`에
승인 근거를 기록한다. 이 필드 자체가 새 승인을 만드는 것은 아니다.
그 뒤 **실제 전달 명령까지 호출한다**. 문서만 쓰고 전달됐다고 보고하지 않는다.

```text
C:/miniconda/python.exe .ai/executor_bridge.py --send --task-id <TASK_ID> --plan-version <PLAN_VERSION>
```

READY, 미접수, ID/버전, 지정 역할과 인계서의 모델/추론 설정을 검사하고
정확한 thread에만 보낸다.
실행 창은 원본 작업지시서 전체와 승인 범위를 확인한 다음 CLAIMED_BY/STATUS를 갱신한다.
작업이 이미 RUNNING이면 계획을 덮어쓰거나 중복 실행하지 않는다.

사용자 추가 지시(2026-09-14): Planner는 전달 응답과 필요시 한 번의 즉시 상태 확인 후
final 응답으로 턴을 끝낸다. QUEUED 상태여도 접수·완료까지 기다리며 sleep/로그 조회를
반복하지 않는다. 사용자가 요청할 때 진행·결과를 다시 확인한다. 감시용 에이전트나
watcher를 대신 만들지 않는다. high Executor와 실험 프로세스는 계속 실행한다.

기록은 `.ai/relay-runs/executor/peer.json`, `deliveries.json`, 작업별 원문 snapshot,
notice, stdout/stderr에 저장한다. 기존 Planner/Claude 연결과 RELAY는 수정하지 않는다.
관리된 Codex 샌드박스 안에서는 직접 `codex queue`가 격리된 홈을 보고 실제
rollout을 못 찾을 수 있다. 이 때 브리지는 `.ai/host_queue_broker.py`를 통해 연결된
PID·생성시각·세션 ID가 전부 일치하는 기존 CLI에만 전달한다. 중계기는 AI 세션을
만들거나 연구 작업을 실행하지 않는다.

- `QUEUED`: CLI가 메시지를 큐에 접수했다. 실행 시작이나 완료를 뜻하지 않는다.
- `RUNNING`과 실제 Executor의 `CLAIMED_BY`: 실행 창이 작업을 접수했다는 별도 근거다.
- `FAILED`: 큐 호출 실패. 오류와 실제 수신 상태를 확인한다.
- `DELIVERY_UNCONFIRMED`/`PENDING`: 성공 여부 미확정. 자동 재전송하지 않는다.

동일 TASK_ID/버전의 재전송은 막는다. 첫 메시지 미입력으로 전달이 거절된 작업은
실행 창에 위의 구체적인 작업 메시지를 직접 입력하면 된다. 이력 삭제, 버전 올리기,
새 세션 만들기로 중복 방지를 우회하지 않는다. 다음 새 작업은 새 TASK_ID로 전달한다.

이 도구는 명시적 전달 도구다. 상시 watcher, 추가 연구 예약, 무승인 실행이나 모델 변경은 없다.

## high의 실행 중 모델 대기 없애기

최신 사용자 지시에 따라 high는 실험 실행 후 진행 로그를 반복 조회하지 않고 턴을 끝낸다.
현재처럼 실험 프로세스가 이미 시작된 경우 `.ai/completion_notify.py`가 정확한 PID와
시작 시각을 검증하여 OS 종료 이벤트를 기다리고 기존 high 세션에 한 번 통지할 수 있다.
이 보조 프로그램은 새 AI 세션이 아니며 대기 중 모델 호출은 0회다.

```text
C:/miniconda/python.exe -B .ai/completion_notify.py --wait-pid <wrapper PID> --expected-created-ms <UTC epoch ms> --task-id <TASK_ID> --stage <stage> --execution-record <stage_execution.json>
```

Executor 또는 명시적으로 허용된 협업 설정 담당자가 위 프로그램을 숨김 백그라운드로
실행한다. 등록 상태 WAITING_FOR_PROCESS_EXIT와 대상 PID/시작 시각을 확인한다. 한 task/stage의
중복 등록은 거절된다. 종료 알림과 전달 영수증은 `.ai/relay-runs/completions/`에 저장한다.
전송이 불확실하면 자동 재시도하지 않는다. 기존 CLI가 종료됐다면 새 CLI를 만들지 않는다.

high는 종료 알림을 받으면 남은 승인 평가·검증·보고를 마치고, 기존 Planner에 정확한
작업 ID·완료/실패·보고서 경로를 한 번 전달한 뒤 final 응답한다. Planner는 결과를
한 번 표시하고 끝낸다. 이 최종 결과 전달은 사용자가 승인한 on-demand 원칙의 예외다.
