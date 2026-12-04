"""Sequential Claude Code / Codex CLI discussion relay (Python standard library)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import glob
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent.parent
STATUSES = {
    "PROPOSAL", "ACCEPT", "ACCEPT_WITH_CHANGES", "REVISE", "NEEDS_TEST",
    "DECISIVE_EXPERIMENT", "BLOCKED", "CONSENSUS", "INCONCLUSIVE",
}
TERMINAL = {"BLOCKED", "CONSENSUS", "INCONCLUSIVE"}
HEADING = re.compile(r"(?m)^(?:##\s+)?Turn\s+(\d+)\s*$")


class RelayError(Exception):
    pass


def outside_fences(text):
    """Keep line positions while ignoring example headers inside code fences."""
    lines, fence = [], None
    for line in text.splitlines(keepends=True):
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            token = marker[1]
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
            lines.append(" " * len(line.rstrip("\r\n")) + "\n")
        elif fence:
            lines.append(" " * len(line.rstrip("\r\n")) + "\n")
        else:
            lines.append(line)
    return "".join(lines)


def latest_turn(text):
    text = text.replace("\r\n", "\n").lstrip("\ufeff")
    matches = list(HEADING.finditer(outside_fences(text)))
    if not matches:
        raise RelayError("대화에 Turn 머리글이 없습니다.")
    match = matches[-1]
    turn_text = text[match.start():].strip()
    header = re.split(r"(?m)^###\s", turn_text, maxsplit=1)[0]
    result = {"number": int(match[1]), "text": turn_text}
    for name in ("FROM", "ROLE", "STATUS", "NEXT"):
        values = re.findall(rf"(?m)^{name}:\s*([^\n]+)$", header)
        if len(values) != 1:
            raise RelayError(f"Turn {result['number']}: {name} 필드가 없거나 중복입니다.")
        result[name] = values[0].strip()
    if result["FROM"] not in {"CODEX", "CLAUDE", "USER"}:
        raise RelayError("FROM은 CODEX / CLAUDE / USER 중 하나여야 합니다.")
    if result["NEXT"] not in {"CODEX", "CLAUDE", "USER"}:
        raise RelayError("NEXT는 CODEX / CLAUDE / USER 중 하나여야 합니다.")
    if result["STATUS"] not in STATUSES:
        raise RelayError(f"알 수 없는 STATUS: {result['STATUS']}")
    return result


def stop_reason(turn):
    if turn["STATUS"] == "CONSENSUS":
        return "합의 완료 (CONSENSUS). 자동 대화를 종료했습니다."
    if turn["STATUS"] in TERMINAL:
        return f"종료 상태: {turn['STATUS']}"
    if turn["NEXT"] == "USER":
        return "사용자 답변 대기 (NEXT: USER)"
    return None


def validate_reply(reply, previous, actor):
    reply = reply.strip()
    if reply.startswith("```") and reply.endswith("```"):
        reply = "\n".join(reply.splitlines()[1:-1]).strip()
    parsed = latest_turn(reply)
    headings = list(HEADING.finditer(outside_fences(reply)))
    if len(headings) != 1 or headings[0].start() != 0:
        raise RelayError("AI 답변에는 새 Turn 하나만 있어야 합니다.")
    if parsed["number"] != previous["number"] + 1 or parsed["FROM"] != actor:
        raise RelayError("AI 답변의 Turn 번호 또는 FROM이 요청과 다릅니다.")
    if parsed["ROLE"] not in {"PROPOSER", "REVIEWER"}:
        raise RelayError("AI의 ROLE은 PROPOSER 또는 REVIEWER여야 합니다.")
    other = "CLAUDE" if actor == "CODEX" else "CODEX"
    if parsed["NEXT"] not in {other, "USER"}:
        raise RelayError("AI가 자신의 차례로 넘겼습니다. 자동 반복을 중단합니다.")
    if parsed["STATUS"] == "CONSENSUS" and previous["FROM"] != other:
        raise RelayError("다른 AI의 의견을 받기 전에는 합의로 종료할 수 없습니다.")
    if not re.search(r"(?m)^###\s+\S", reply):
        raise RelayError("AI 답변에 본문이 없습니다.")
    return reply + "\n"


def append_turn(path, expected, turn_text):
    """Compare immediately before appending; never rewrite existing turns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if stream.read() != expected:
            raise RelayError("실행 중 대화 파일이 변경됐습니다. 덮어쓰지 않고 멈춥니다.")
        stream.seek(0, os.SEEK_END)
        stream.write(("\n\n---\n\n" + turn_text).encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def relay_lock(path):
    """OS lock is released even after a crash; persistent lock file is harmless."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RelayError("이 대화의 중계기가 이미 실행 중입니다.") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def find_cli(actor):
    name = actor.lower()
    resolved = shutil.which(name + (".exe" if os.name == "nt" else ""))
    if resolved:
        return resolved
    user_dir = Path(os.environ.get("USERPROFILE", str(Path.home())))
    if actor == "CLAUDE":
        candidates = [user_dir / ".local/bin/claude.exe"]
    else:
        candidates = [Path(p) for p in glob.glob(str(
            user_dir / ".vscode/extensions/openai.chatgpt-*/bin/windows-x86_64/codex.exe"
        ))]
    candidates = [p for p in candidates if p.is_file()]
    if candidates:
        return str(max(candidates, key=lambda p: p.stat().st_mtime))
    raise RelayError(f"{actor} CLI를 찾지 못했습니다. 설치 및 로그인 후 다시 실행하세요.")


def make_prompt(actor, previous, transcript, smoke=False):
    other = "CLAUDE" if actor == "CODEX" else "CODEX"
    protocol = (ROOT / ".ai/PROTOCOL.md").read_text(encoding="utf-8-sig")
    state = (ROOT / ".ai/STATE.md").read_text(encoding="utf-8-sig")
    return f"""You are {actor}, one participant in the user's Claude/Codex discussion.
The user authorized this sequential CLI relay. Follow the project protocol below.
This invocation is DISCUSSION ONLY: inspect files as needed, but do not edit any
file, run experiments, contact people, launch agents, or invoke another AI CLI.
The relay controller writes your final answer to the transcript after validation.
Read the provided protocol, state and transcript. Use ONLY the LAST Turn for
routing; earlier NEXT fields are history. The active transcript is provided in
full below; do not respond to a different relay discovered in project files.
The research STATE provides constraints, not permission to start a different
task. Respond to the latest user request and the other expert's actual message.
Do not silently change FIXED_CONSTRAINTS or treat assumptions as user decisions.
Return exactly one Markdown turn, with no surrounding code fence or preamble:

## Turn {previous['number'] + 1}

FROM: {actor}
ROLE: PROPOSER or REVIEWER (choose one)
STATUS: one of {', '.join(sorted(STATUSES))}
NEXT: {other} or USER (choose one)

### Review / Proposal
Concise Korean response with conclusions and verifiable evidence, using
FACT / INFERENCE / UNKNOWN / PROPOSAL as appropriate; no private reasoning.

### Next Action
The concrete action for the other expert, or the exact missing user information.

Use NEXT: {other} to continue. Do not invent disagreement to prolong discussion.
Use CONSENSUS only after reviewing the other AI's actual position. USER is not
an AI reviewer. A first response to USER normally proposes and hands off.
If essential user information is missing, use NEXT: USER and state what is
missing. BLOCKED / CONSENSUS / INCONCLUSIVE ends the run. Tests requiring writes
should be proposed for later execution, not run in this discussion invocation.
Keep the response around 300 Korean words or fewer when possible.
{'CONNECTION TEST ONLY: do not use tools or investigate the research task. Claude should propose a brief connection check and hand off to Codex; Codex reviews the actual Claude message and closes this test. Report only what this conversation verifies.' if smoke else ''}

<protocol>
{protocol}
</protocol>
<research_state>
{state}
</research_state>
<active_transcript>
{transcript}
</active_transcript>
"""


def command_for(actor, executable, reply_file):
    if actor == "CODEX":
        return [executable, "exec", "--sandbox", "read-only", "--ephemeral",
                "--color", "never", "-c", 'approval_policy="never"',
                "--output-last-message", str(reply_file), "-"]
    return [executable, "-p", "--output-format", "json", "--tools", "Read,Glob,Grep",
            "--allowedTools", "Read,Glob,Grep", "--permission-mode", "dontAsk",
            "--strict-mcp-config", "--no-session-persistence"]


def stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
    else:
        import signal
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def invoke(actor, executable, prompt, run_dir, number, timeout):
    prefix = run_dir / f"turn-{number}-{actor.lower()}"
    reply_file = prefix.with_suffix(".md")
    prompt_file = prefix.with_suffix(".prompt.txt")
    stdout_file = prefix.with_suffix(".stdout.log")
    stderr_file = prefix.with_suffix(".stderr.log")
    prompt_file.write_text(prompt, encoding="utf-8")
    command = command_for(actor, executable, reply_file)
    with prompt_file.open("rb") as stdin, stdout_file.open("wb") as stdout, stderr_file.open("wb") as stderr:
        process = subprocess.Popen(
            command, cwd=ROOT, stdin=stdin, stdout=stdout, stderr=stderr,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )
        started, next_notice = time.monotonic(), 20
        try:
            while True:
                try:
                    code = process.wait(timeout=min(2, timeout))
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - started
                    if elapsed >= timeout:
                        raise RelayError(f"{actor}: {timeout}초 제한에 도달했습니다. 로그: {prefix}")
                    if elapsed >= next_notice:
                        print(f"  {actor} 응답 대기 중 ({int(elapsed)}초)...", flush=True)
                        next_notice += 20
        except BaseException:
            stop_process(process)
            raise
    if code != 0:
        raise RelayError(f"{actor} 실행 실패 (exit {code}). 로그: {stdout_file}, {stderr_file}")
    if actor == "CODEX":
        if not reply_file.is_file():
            raise RelayError(f"Codex 최종 응답 파일이 없습니다. 로그: {stderr_file}")
        return reply_file.read_text(encoding="utf-8-sig")
    try:
        envelope = json.loads(stdout_file.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise RelayError(f"Claude JSON 응답을 읽을 수 없습니다. 로그: {stdout_file}") from exc
    if envelope.get("is_error") or envelope.get("subtype") != "success":
        raise RelayError(f"Claude 요청 실패. 로그: {stdout_file}")
    reply = envelope.get("result", "")
    if not isinstance(reply, str) or not reply.strip():
        raise RelayError(f"Claude 답변이 비어 있습니다. 로그: {stdout_file}")
    reply_file.write_text(reply, encoding="utf-8")
    return reply


def read_bytes(path):
    return path.read_bytes() if path.exists() else b""


def show_status(path):
    previous = latest_turn(read_bytes(path).decode("utf-8-sig"))
    print(f"대화: {path}\nTurn {previous['number']} | {previous['FROM']} | "
          f"{previous['STATUS']} | NEXT: {previous['NEXT']}")
    print(stop_reason(previous) or f"다음 실행: {previous['NEXT']}")
    if stop_reason(previous):
        action = re.split(r"(?m)^### Next Action\s*$", previous["text"], maxsplit=1)
        if len(action) == 2:
            print(action[1].strip())
    return previous


def run(args):
    path = Path(args.relay).resolve()
    if args.status:
        show_status(path)
        return 0
    if args.interactive:
        if path.exists():
            show_status(path)
        print("\n새 주제나 사용자 답변을 입력하세요. Enter만 누르면 현재 대화를 이어갑니다.")
        args.message = input("> ").strip() or None
    if args.smoke:
        path = ROOT / ".ai/relay-runs" / datetime.now().strftime("connection-%Y%m%d-%H%M%S-%f") / "RELAY.md"
        args.message = ("자동 중계 연결 확인용 요청입니다. 연구 논의와 분리하여, "
                        "Claude가 짧은 연결 확인 제안을 하고 Codex가 그 실제 답변을 검토하세요. "
                        "파일 수정이나 실험은 하지 마세요. 연구 성공을 주장하지 마세요.")
        args.first = "CLAUDE"
        args.max_turns = 2
    with relay_lock(path.with_suffix(path.suffix + ".lock")):
        before = read_bytes(path)
        if not args.message and not before:
            raise RelayError("대화가 없습니다. --message로 주제를 지정하세요.")
        if not args.message:
            previous = latest_turn(before.decode("utf-8-sig"))
            if stop_reason(previous):
                show_status(path)
                return 0
        # Resolve both CLIs before recording a new user message.
        executables = {actor: find_cli(actor) for actor in ("CODEX", "CLAUDE")}
        if args.message:
            number = latest_turn(before.decode("utf-8-sig"))["number"] + 1 if before else 1
            quoted = "\n".join("> " + line for line in args.message.splitlines())
            seed = (f"## Turn {number}\n\nFROM: USER\nROLE: USER\nSTATUS: PROPOSAL\n"
                    f"NEXT: {args.first}\n\n### User Message\n\n{quoted}\n")
            append_turn(path, before, seed)
        run_dir = ROOT / ".ai/relay-runs" / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
        run_dir.mkdir(parents=True)
        print(f"대화 기록: {path}\n실행 로그: {run_dir}", flush=True)
        for _ in range(args.max_turns):
            before = path.read_bytes()
            transcript = before.decode("utf-8-sig")
            previous = latest_turn(transcript)
            if stop_reason(previous):
                show_status(path)
                return 0
            actor = previous["NEXT"]
            print(f"\n[{actor}] Turn {previous['number'] + 1} 실행 중...", flush=True)
            prompt = make_prompt(actor, previous, transcript, args.smoke)
            state_before = (ROOT / ".ai/STATE.md").read_bytes()
            reply = invoke(actor, executables[actor], prompt, run_dir,
                           previous["number"] + 1, args.timeout)
            if (ROOT / ".ai/STATE.md").read_bytes() != state_before:
                raise RelayError("STATE.md 변경을 감지했습니다. 기록을 덮어쓰지 않고 멈춥니다.")
            reply = validate_reply(reply, previous, actor)
            append_turn(path, before, reply)
            print("\n" + reply, flush=True)
        last = show_status(path)
        if not stop_reason(last):
            print(f"최대 {args.max_turns}개 AI 응답에 도달했습니다. 다시 실행하면 이어집니다.")
        return 0


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Claude ↔ Codex 자동 토론 중계기")
    parser.add_argument("--relay", default=str(ROOT / ".ai/RELAY.md"), help="대화 기록 파일")
    parser.add_argument("--message", help="새 주제 또는 사용자 답변을 추가하고 실행")
    parser.add_argument("--first", choices=["CLAUDE", "CODEX"], default="CLAUDE")
    parser.add_argument("--max-turns", type=int, default=6, help="이번 실행의 최대 AI 응답 수")
    parser.add_argument("--timeout", type=int, default=600, help="각 AI 호출 제한 시간(초)")
    parser.add_argument("--status", action="store_true", help="상태만 확인; AI 호출 없음")
    parser.add_argument("--interactive", action="store_true", help="시작 시 주제 입력")
    parser.add_argument("--smoke", action="store_true", help="별도 파일에서 실제 CLI 왕복 확인")
    args = parser.parse_args(argv)
    if args.max_turns < 1 or args.timeout < 1:
        parser.error("--max-turns와 --timeout은 양수여야 합니다.")
    if args.status and (args.message or args.interactive or args.smoke):
        parser.error("--status는 실행 옵션과 함께 사용할 수 없습니다.")
    if args.smoke and (args.message or args.interactive):
        parser.error("--smoke는 --message / --interactive와 함께 사용할 수 없습니다.")
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\n사용자가 중단했습니다. 완료된 Turn은 보존됩니다.", file=sys.stderr)
        return 130
    except (RelayError, OSError, UnicodeError) as exc:
        print(f"\n중계 중단: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
