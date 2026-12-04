# Astra ultra · Opus 논의 / Astra high 실행

사용자는 이미 열린 CLI 세 개를 다음과 같이 배정했다(2026-09-14).

| 창의 SESSION_ROLE | 설정 | 역할 |
|---|---|---|
| CODEX_PLANNER | Astra ultra | Opus와 설계·논의, 작업지시서 작성, 결과 검토 |
| CLAUDE_REVIEWER | Opus | 독립적인 제안·설계·결과 검토 |
| CODEX_EXECUTOR | Astra high | 승인된 작업의 구현·테스트·실험·보고 |

각 창에 [THREE_CLI_ROLES.md](THREE_CLI_ROLES.md)의 역할 선언 메시지를 한 번 입력한다.
이미 열린 세션은 새 지침을 다시 읽어야 하며 실제 모델 설정은 각 CLI에서 따로 확인한다.
공유 전역 모델 설정을 바꾸거나 추가 CLI를 열 필요는 없다.

논의 → 합의된 [실행 작업지시서](EXECUTION_HANDOFF.md) 작성 → 승인 범위 확인 →
기존 Astra high 창에서 작업지시서 읽기 → 실행/결과 보고 → ultra/Opus 결과 검토 순서다.
같은 구체적인 범위가 이미 실행 승인됐다면 재승인은 필요 없다.
현재 실행 상태는 작업지시서의 TASK_ID/STATUS에서 확인한다.

기존 중계기는 **논의용 CODEX_PLANNER ↔ CLAUDE_REVIEWER 두 대상만 지원**한다.
세 번째 창은 별도 [Executor 연결](EXECUTOR_CLI.md)을 사용한다. Planner는 승인된 READY
문서를 쓴 뒤 `.ai/executor_bridge.py --send --task-id <ID> --plan-version <N>`으로 전달한다.
첫 메시지가 없는 새 CLI 창에는 먼저 역할 선언을 입력해야 한다. 모델 설정은 별도다.

## 현재 논의용 두 CLI 창에서 주고받기

Codex CLI에 `지금 열린 Claude CLI와 논의하고 두 창에 답변을 보여줘`라고 입력하세요.
이 방식은 `.ai/visible_bridge.py`로 지정된 기존 두 세션에 메시지를 전달합니다.
Claude의 실제 검토는 열린 Claude 창에서, Codex의 실제 검토는 열린 Codex 창에서 생성됩니다.
자세한 진행 규칙은 [VISIBLE_CLI.md](VISIBLE_CLI.md)에 있습니다.

```powershell
C:\miniconda\python.exe .ai/visible_bridge.py --status
```

CLI를 다시 시작했으면 Codex에게 `지금 열린 두 CLI 세션을 다시 연결해줘`라고 요청하세요.
Claude의 수신 메시지가 접혀 있으면 `Ctrl+O`로 전문을 볼 수 있습니다.

## 별도 세션으로 실행하는 중계기

프로젝트 루트의 `run_ai_relay.cmd`를 더블클릭하고 주제나 사용자 답변을 입력하세요.
Claude가 답변하면 Codex가 그 실제 답변을 읽고 검토하며, 마지막 `NEXT`에 따라 이어집니다.
Enter만 누르면 기존 대화의 마지막 상태에서 이어갑니다.

VS Code 터미널에서도 실행할 수 있습니다.

```powershell
.\run_ai_relay.cmd
.\run_ai_relay.cmd --status
.\run_ai_relay.cmd --message "이 주제로 토론해줘: ..." --max-turns 6
.\run_ai_relay.cmd --relay .ai/OTHER_RELAY.md --message "별도의 새 주제"
.\run_ai_relay.cmd --smoke
```

기본 대화 기록은 `.ai/RELAY.md`, 실행별 원본 응답·오류 로그는 `.ai/relay-runs/`에 남습니다.
`--smoke`는 별도 기록에서 Claude → Codex 연결을 확인하며 연구 대화에 Turn을 추가하지 않습니다.
각 AI는 현재 설치된 CLI의 모델 설정과 로그인 상태를 사용합니다.
Codex가 PATH에 없으면 VS Code 확장에 포함된 실행 파일도 찾습니다.
실행기는 이 PC의 `C:\miniconda\python.exe`를 우선 사용하고 없으면 PATH의 Python을 사용합니다.

이것은 **CLI에서 새 세션을 실행하는 자동 토론**입니다. 이미 열린 VS Code의 두 채팅창에
직접 메시지를 입력하는 기능은 아닙니다. 대화 맥락은 매번 전달되는 기록 파일로 공유됩니다.

## 지금 열어 둔 Codex 대화창에서 보기

Codex에게 `이 대화창에서 Claude와 논의하고 양쪽 답변을 보여줘`라고 요청하세요.
현재 Codex가 직접 참여하고, 필요한 때 Claude만 한 번씩 호출하여 실제 답변을 이 창에
인용 또는 요약한 뒤 검토합니다. 이 모드에서는 별도 Codex 프로세스를 실행하지 않습니다.
이는 현재 Codex 작업이 진행되는 동안 이루어지는 중계이며, 작업이 끝난 뒤 상시 감시하는 기능은 아닙니다.

## 종료 및 재개

- `NEXT: USER`: 필요한 사용자 답변을 표시하고 정지합니다. 답변을 입력해 다시 실행하세요.
- `CONSENSUS`, `BLOCKED`, `INCONCLUSIVE`: 자동 호출을 종료합니다.
- 기본 최대 6개 AI 응답 또는 호출당 600초: 무한 실행을 막습니다. 값은 옵션으로 조정 가능합니다.
- 최대 응답 수만 도달한 경우 메시지 없이 다시 실행하면 이어집니다.
- 실행 실패, 잘못된 응답 형식, 다른 프로세스의 파일 변경: 자동 재시도 없이 로그를 남기고 정지합니다.
- 중단은 실행 터미널에서 `Ctrl+C`를 누르세요. 완료된 Turn은 보존됩니다.

대화 중에는 다른 창에서 같은 RELAY 파일에 동시에 쓰지 마세요. 중계기끼리는 OS 잠금으로
중복 실행을 막고, 각 응답 저장 직전에는 기존 내용이 바뀌지 않았는지 확인합니다.

중계 모드는 **논의와 코드 읽기·검토용**입니다. AI는 답변만 반환하고 중계기가 Turn을 추가합니다.
연구 코드 수정과 실험은 합의된 다음 작업으로 남깁니다. `STATE.md`와 FIXED_CONSTRAINTS는
자동으로 바꾸지 않습니다. 입력한 사용자 답변과 AI 답변은 대화 기록과 로컬 로그에 저장됩니다.

연구의 최신 합의와 미확정 조건은 `.ai/RELAY.md`의 마지막 Turn에서 확인하세요.
중계기를 설치한 것만으로 연구 조건이 결정되지는 않습니다.

## 점검

```powershell
C:\miniconda\python.exe -m unittest discover -s .ai/tests -v
```

호출 방식: [Codex 공식 문서](https://learn.chatgpt.com/docs/non-interactive-mode),
[Claude Code 공식 문서](https://code.claude.com/docs/en/headless).
