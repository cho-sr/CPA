# 세 CLI의 역할: 논의 두 세션, 실행 한 세션

현재 배정 정정 — 2026-09-20: 사용자가 "여기가 아스트라 xhigh고 다른 세션에 루나가 켜져있어 수정해주고 실행은 거기로 넘겨"라고 명시했다.
이 창은 CODEX_PLANNER / Astra xhigh, 별도로 열린 Luna는 CODEX_EXECUTOR,
Claude Opus는 CLAUDE_REVIEWER다. 아래 Astra ultra / Astra high 표기는 과거 배정이다.
현재 세션 식별 및 연결 근거는 `.ai/SESSION_ASSIGNMENT.md`를 따른다.
모델 설정을 임의로 전환하지 않으며 Luna의 실제 effort는 연결 시 확인한다.

사용자 지시(2026-09-14): Codex Astra ultra와 Claude Opus가 논의하고,
논의가 끝난 실험은 이미 열린 별도 Codex Astra high CLI가 수행한다.
이번 변경은 역할·인계 지침 변경이다. 특정 새 연구 실험의 실행 요청은 아니다.

## 역할 선언

각 창에서 첫 작업 전에 아래 SESSION_ROLE 중 하나를 명시하고 그 역할을 유지한다.
창 번호, 가장 최근 세션, PID 순서, 다른 창의 설정으로 역할을 추정하지 않는다.
역할이 지정되지 않은 Codex는 기존 자료 읽기와 사용자 응답까지만 하고,
자동 RELAY 응답이나 연구 실행을 맡지 않는다. 새 창/에이전트를 대신 열지 않는다.

| SESSION_ROLE | 사용자가 지정한 모델/추론 수준 | 맡는 일 |
|---|---|---|
| CODEX_PLANNER | Codex Astra / xhigh | 문제 분석, 실험 설계, Opus와 논의, 작업지시서 작성, 결과 검토 |
| CLAUDE_REVIEWER | Claude Opus | 독립적인 제안·반론·검토, 설계 및 결과의 근거 확인 |
| CODEX_EXECUTOR | Codex Luna / 실제 세션에서 확인 | 인계받은 승인 범위의 구현, 필요한 테스트, 실험, 로그·결과 보고 |

Planner와 Reviewer는 동등한 전문가다. 어느 쪽이든 먼저 방법을 제안할 수 있다.
Executor도 구현상 오류를 지적할 수 있지만 연구 조건이나 합의된 방법을 임의로 바꾸지 않는다.

**이 문서는 모델이나 reasoning effort를 실제로 전환하지 않는다.** 각 CLI의 실제
모델/추론 설정이 위 배정과 맞는지 해당 세션의 설정 화면이나 확인 가능한 메타데이터로
확인한다. 실제 설정을 알 수 없으면 UNKNOWN으로 표시하며 확인했다고 주장하지 않는다.
공유 전역 설정을 바꿔 다른 두 창의 모델까지 덮어쓰지 않는다.

## 실행 범위와 승인

- Planner와 Reviewer는 논의·읽기·협업 기록 작성만 한다. 연구 구현·테스트·학습·복원은
  Executor가 맡는다. 논의 세션이 먼저 실행한 뒤 Executor에게 옮겼다고 보고하지 않는다.
- Executor는 구체적인 작업지시서와 해당 범위의 사용자 실행 승인이 있을 때만 실행한다.
  사용자가 이미 "이 범위를 논의하고 실험해"라고 승인했다면 다시 승인받지 않는다.
- ACCEPT/CONSENSUS만 있고 실행 요청이 없으면 계획을 제시하고 기다린다.
  기존 PROPOSAL_ONLY의 이 조건은 유지된다. 역할 배정 자체를 무제한 실행 승인으로 읽지 않는다.
- FIXED_CONSTRAINTS 변경은 여전히 사용자 명시적 허가가 필요하다. 실행 담당자 변경은
  실험의 모델·관측·데이터·학습·평가 조건 변경을 뜻하지 않는다.
- Executor에게 이미 허용된 구현상의 일반적인 수정, 실패 원인 확인, 필요한 재검증은
  그 범위에서 계속한다. 방법·데이터·평가·예산을 바꾸거나 추가 실험을 늘려야 하면
  근거와 변경 제안을 Planner에게 돌려보낸다. 자동 튜닝이나 추가 seed/arm은 하지 않는다.

## 진행 순서

1. Planner와 Reviewer가 `.ai/PROTOCOL.md`에 따라 논의하고 결론·근거·미확정을 기록한다.
2. Planner가 `.ai/EXECUTION_HANDOFF.md`에 하나의 구체적인 작업을 작성한다.
   작업 ID, 계획 버전, 합의된 Turn, 원래 사용자 실행 요청, 유지 조건, 허용 변경 파일,
   실행 순서/명령, 평가 방법, 시간·메모리 예산, 종료 조건, 결과 경로를 명시한다.
3. 합의 또는 사용자 결정이 남으면 `STATUS: DRAFT` 또는 `AWAITING_USER`다.
   필요한 결정이 끝나고 실행 승인이 확인된 작업만 `STATUS: READY`로 넘긴다.
4. Planner가 `.ai/EXECUTOR_CLI.md`에 따라 기존 실행 창에 실제 전달한다.
   `C:/miniconda/python.exe .ai/executor_bridge.py --send --task-id <ID> --plan-version <N>`을
   호출하고 전달 결과를 확인한다. 문서 변경만으로 대기 중인 CLI가 깨어나지 않는다.
   첫 메시지가 없는 새 창은 먼저 역할 선언을 입력해야 한다. QUEUED와 실제 claim은 구분한다.
   사용자 추가 지시에 따라 Planner는 한 번 확인한 전달 상태를 알리고 final 응답으로
   턴을 끝낸다. 접수·완료를 기다리며 sleep/로그 조회를 반복하지 않는다.
5. Executor는 실제 Luna 설정, 자기 역할, 지정된 작업 ID/버전, 범위·승인,
   기존 결과 및 실행 중인 동일 작업 여부를 확인한다. 그 뒤 `CLAIMED_BY`에 자기 세션을
   기록하고 `STATUS: RUNNING`으로 전환한다. 동일 작업의 실행 담당자는 하나뿐이다.
6. Executor는 인계된 범위의 구현·테스트·실험을 수행하고 실제 결과와 경로를 기록한다.
   성공했을 때만 `COMPLETED`, 미완료·오류는 `FAILED` 또는 `NEEDS_REVIEW`로 명확히 구분한다.
7. 사용자가 결과 검토를 요청하면 Planner와 Reviewer가 저장 결과를 독립적으로 검토하고 정리한다.
   결과가 기대와 다르다는 이유로 추가 실행을 자동 시작하지 않는다.

인계 후 Planner는 사용자가 진행 조회를 요청할 때만 확인한다. 반복 감시를 다른
에이전트나 watcher에 맡기지 않는다. Executor의 승인된 실행·검증·최종 보고는 계속한다.

최신 추가 지시: high도 실험 시작 후 모델 기반 반복 감시를 끝낸다. WORK_MODE.md에 따라
모델 호출 없는 1회 프로세스 종료 알림을 등록하고 final 응답한다. 종료 시 high가
승인된 평가·보고를 마친 뒤 기존 Planner에 결과를 한 번 전달한다. 이 완료 알림은 허용하며
Planner도 결과를 한 번 보여준 뒤 턴을 끝낸다. 실행 프로세스와 실험 조건은 유지한다.

## 기록과 전달 경로

- `.ai/RELAY.md`는 **Planner ↔ Reviewer** 논의 기록이다. 기존 `FROM/NEXT: CODEX`는
  CODEX_PLANNER만 의미하고, `CLAUDE`는 CLAUDE_REVIEWER만 의미한다.
- CODEX_EXECUTOR는 `NEXT: CODEX`를 자기 차례로 처리하지 않는다. RELAY에 Planner 이름으로
  답변하거나 Claude와 별도 자동 논의를 시작하지 않는다. `.ai/STATE.md`의 연구 결론도
  단독 갱신하지 않고 작업 결과를 Planner에게 보고한다.
- 현재 `.ai/visible_bridge.py`와 `.ai/relay.py`는 CODEX/CLAUDE 두 대상만 지원한다.
  `CODEX_EXECUTOR`를 기존 FROM/NEXT 필드나 `--to` 값으로 넣지 않는다.
  기존 bridge의 CODEX 연결은 Planner에게 유지하며 Executor로 바꾸지 않는다.
- Executor 인계는 `.ai/EXECUTION_HANDOFF.md`와 작업별 결과 파일로 분리한다.
  별도 `.ai/executor_bridge.py`가 정확히 연결된 Astra high 세션에 `codex queue`로 전달한다.
  상세 절차와 첫 메시지 없는 창의 제한은 `.ai/EXECUTOR_CLI.md`에 있다.
  Planner가 READY 이후 전달 명령을 호출하며, 상시 폴링·감시나 무승인 자동 실행은 하지 않는다.
- `NEXT: USER` 또는 종료된 논의는 새 자동 토론을 뜻하지 않는다. 과거 Turn의 NEXT는 역사다.
- 세 세션은 같은 작업 폴더를 공유한다. 연구 파일을 쓰는 세션은 해당 작업의 Executor 하나다.
  Planner는 계획 작성, Executor는 RUNNING 이후 상태·결과 작성에 책임을 둔다. RUNNING 작업의
  계획/조건을 다른 창이 덮어쓰지 않는다. 기존 완료 작업은 결과 경로와 함께 보관하고 새 ID를 쓴다.

## 이미 열린 각 창에 한 번 입력할 메시지

Planner:

```text
SESSION_ROLE: CODEX_PLANNER. .ai/THREE_CLI_ROLES.md와 .ai/WORK_MODE.md, AGENTS.md 및 참조 지침을 다시 읽어. 이 창은 Astra xhigh로 Opus와 설계·검토를 맡고, 승인된 실험은 별도로 열린 Luna 실행 창에 작업지시서로 넘겨. 직접 연구 구현·테스트·실험은 하지 마.
```

Reviewer:

```text
SESSION_ROLE: CLAUDE_REVIEWER. .ai/THREE_CLI_ROLES.md와 .ai/WORK_MODE.md, .claude/CLAUDE.md 및 참조 지침을 다시 읽어. 이 Opus 창은 Astra xhigh 논의 창과 제안·검토만 하고, 실제 구현·테스트·실험은 별도 Luna 실행 창에 맡겨.
```

Executor:

```text
SESSION_ROLE: CODEX_EXECUTOR. .ai/THREE_CLI_ROLES.md와 .ai/WORK_MODE.md, AGENTS.md 및 참조 지침을 다시 읽어. 이 창의 실제 Luna 모델과 추론 설정을 확인하고 실행을 전담해. .ai/EXECUTION_HANDOFF.md의 승인된 READY 작업만 받아 수행하고, NEXT: CODEX 토론에는 응답하지 마. READY 작업이 없으면 대기해.
```
