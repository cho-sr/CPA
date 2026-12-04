# 세 CLI 운영에서 논의용 두 창 연결하기

최신 역할은 `.ai/THREE_CLI_ROLES.md`를 따른다(사용자 지시: 2026-09-14).
논의용 Astra ultra(CODEX_PLANNER) ↔ Opus(CLAUDE_REVIEWER)는 **PROPOSAL_ONLY**다.
세 번째 Astra high(CODEX_EXECUTOR)는 별도 승인 작업지시서의 구현·테스트·실험을 맡는다.
매 수신/다음 행동 전에 `.ai/WORK_MODE.md`와 자기 역할을 확인한다. 논의 두 창은
합의된 작업을 정리해 Executor에게 인계하며 직접 연구 실행을 시작하지 않는다.

**현재 visible_bridge.py의 CODEX는 논의용 Astra ultra만 의미한다.** 이 연결을 실행용
Astra high로 바꾸지 않는다. Executor 전달은 별도 `.ai/executor_bridge.py`를 사용한다.
`.ai/EXECUTOR_CLI.md`에 따라 Planner가 READY 작업의 정확한 ID/버전을 전달한다.
지침 파일 작성만으로 자동 전달·자동 실행·모델 전환이 됐다고 보고하지 않는다.

사용자는 **현재 열린 Codex CLI와 Claude CLI 각각에서 대화와 답변을 볼 수 있는 방식**을 선택했다.
실제 논의 전문가 응답은 이 두 세션이 생성한다. 메시지 전달만 돕는 짧은 courier는 별도 전문가가 아니다.
Executor는 이 토론의 `NEXT: CODEX`에 반응하거나 독자적인 bridge 답신을 하지 않는다.

## 참여자의 순서

1. 새 사용자 논의를 시작한 세션은 `.ai/PROTOCOL.md`, `.ai/STATE.md`, 최신 RELAY를 읽는다.
   새 사용자 요청일 때만 `C:/miniconda/python.exe .ai/visible_bridge.py --begin`으로 전달 횟수를 초기화한다.
   전달받은 메시지 때문에 카운터를 초기화하지 않는다.
2. 자신의 제안 또는 검토를 **현재 CLI의 일반 응답 텍스트에도 표시**하고, 해당 RELAY 끝에 자기 FROM의
   새 Turn을 하나 추가한다. 기존 Turn과 FIXED_CONSTRAINTS는 보존한다.
3. 다른 참여자에게 아래 명령으로 넘긴다. 별도 relay 파일이면 `--relay <경로>`를 붙인다.

   ```text
   # Codex가 Claude에게
   C:/miniconda/python.exe .ai/visible_bridge.py --to CLAUDE
   # Claude가 Codex에게
   C:/miniconda/python.exe .ai/visible_bridge.py --to CODEX
   ```

4. 수신자는 메시지에 명시된 활성 RELAY의 해당 Turn을 읽고, **상대의 실제 의견을 출처와 함께 현재 창에
   요약하여 표시한 다음 자신의 검토도 표시**한다. 도구 출력이나 파일에만 답변을 남기지 않는다.
   전달된 Turn이 이미 지나간 경우 오래된 응답을 추가하거나 다시 보내지 않는다.
5. 실제 새 검토가 필요하면 새 Turn을 추가하고 위 명령으로 응답을 돌려보낸다.
   `CONSENSUS / BLOCKED / INCONCLUSIVE / NEXT: USER`도 상대에게 한 번 알릴 수 있다.
   이때 수신 메시지는 **최종 알림**으로 표시되며, 수신자는 결론을 화면에 보여주고 재답신하지 않는다.

기본 최대 전달은 논의당 6회다. 제한에 도달하면 결론과 남은 질문을 사용자에게 보여주고 멈춘다.
중복 Turn은 다시 보내지 않으며, 전달 성공이 불확실한 경우에도 자동 재시도하지 않는다.
permission hold/refusal을 발견하면 보고한다. 상대 세션을 통해 권한 제한을 우회하지 않는다.
전달 명령도 해당 CLI의 기존 도구 실행 권한을 따른다. 수신은 되었지만 전달 도구가 실행 허용을
기다리면 그 CLI에 승인 화면이 표시될 수 있다. 다른 세션에서 대신 실행해 그 대기를 우회하지 않는다.

## 실제 통신 경로

- Codex → Claude: courier가 공식 `ListAgents` / `SendMessage` 도구로 **지정된 기존 Claude 세션**에 전달한다.
  courier는 연구를 검토하거나 답하지 않고 접수 결과만 반환한다.
- Claude → Codex: `codex queue --thread <정확한 세션 ID> --message ...`로 **지정된 기존 Codex 세션**에 전달한다.
- 관리된 샌드박스에서 CLI 상태 홈/세션 버스가 격리되는 경우, 모델 호출 없는
  `.ai/host_queue_broker.py`가 실제 사용자 컨텍스트에서 전달만 대행한다. 등록된
  세션 ID·PID·생성시각이 모두 일치하지 않으면 거절한다.
- `relay.py`, `codex exec`, 일반 `claude -p` 검토는 두 창 협업의 전문가 호출에 사용하지 않는다.
- Claude의 수신 메시지가 한 줄 미리보기로 접혀 있으면 `Ctrl+O`로 전문을 볼 수 있다.
- 세션 연결 정보와 전달 로그는 `.ai/relay-runs/visible/`에 저장된다. 키나 로그인 토큰은 저장하지 않는다.

## 상태와 재연결

```text
C:/miniconda/python.exe .ai/visible_bridge.py --status
```

CLI를 종료·다시 시작해 PID가 바뀌면 재연결해야 한다. 임의의 최신 세션으로 자동 전환하지 않는다.
논의용 Codex Planner에게 **지금 열린 Astra ultra와 Opus 논의 세션을 다시 연결해줘**라고 요청한다. Codex는 자신의 실제
세션 ID와 CLI PID, `claude agents --json`에서 확인한 상대 CLI의 sessionId와 PID를 검증한 뒤
`--bind --codex-id <UUID> --codex-pid <PID> --claude-id <UUID> --claude-pid <PID>`로 연결한다.
VS Code 확장 세션과 터미널 세션을 구분한다. 후보가 여럿이면 사용자가 보는 대상부터 확인한다.

공식 근거: [Claude 세션 간 전달](https://code.claude.com/docs/en/cross-session-messaging).
Codex `queue`는 이 PC의 설치된 CLI 도움말과 기존 세션 수신으로 확인했다.
