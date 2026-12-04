from pathlib import Path
import os
import subprocess

folder = Path(__file__).resolve().parent
root = folder.parents[2]
prompt = """You are only a message courier for a user-authorized local CLI connection check.
Do not solve the project task. Do not read or edit any files. Do not spawn agents.
Use ListAgents to find the existing interactive Claude session named cpa-74
(session c67f05f9-e874-4288-a574-b58c434b3f7f, PID 25288, CPA workspace).
Use SendMessage exactly once to send that existing session the following message.
Do not send to any other session. Do not change permissions. If delivery is held
or refused, report that exact state and stop. Otherwise report the tool's receipt
and exit; do not wait for a reply or answer the message yourself.

Message:
[CLI 연결 확인 V1] 사용자는 현재 열어 둔 Claude CLI에 메시지가 보이기를 요청했습니다.
이 메시지를 받은 현재 Claude 화면에 Claude 기존 CLI 수신 확인 V1 이라고 한 줄만 표시하고 종료하세요.
파일 수정, 다른 AI 호출, 연구 작업은 하지 마세요. 이 요청은 연결 확인만을 위한 것입니다.
"""
(folder / "prompt.txt").write_text(prompt, encoding="utf-8")
cmd = [str(Path(os.environ["USERPROFILE"]) / ".local/bin/claude.exe"),
       "-p", "--output-format", "stream-json", "--verbose", "--name", "cpa-codex-courier",
       "--tools", "ListAgents,SendMessage", "--allowedTools", "ListAgents,SendMessage",
       "--permission-mode", "dontAsk", "--strict-mcp-config", "--no-session-persistence"]
with (folder / "prompt.txt").open("rb") as stdin, (folder / "stdout.log").open("wb") as stdout, (folder / "stderr.log").open("wb") as stderr:
    result = subprocess.run(cmd, cwd=root, stdin=stdin, stdout=stdout, stderr=stderr,
                            creationflags=subprocess.CREATE_NO_WINDOW, timeout=120)
print(f"courier_exit={result.returncode}; output={folder / 'stdout.log'}")
raise SystemExit(result.returncode)
