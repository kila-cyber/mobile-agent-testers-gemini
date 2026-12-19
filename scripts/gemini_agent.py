"""Runs a tester with the Gemini API instead of Claude Code (model input `gemini` or `gemini:<model>`).

Usage: python3 scripts/gemini_agent.py --prompt TEXT --allowed "$ALLOWED" [--model gemini-4-hydrogen]
           [--max-turns 400] [--system-prompt-file SYSTEM_PROMPT.md] [--events results/agent-events.jsonl]

Security & tool boundaries built from the same `--allowedTools` string as the Claude agent ($ALLOWED):
- Bash(<command>:*) entries are the only commands the Bash tool may execute. Commands are split with
  shlex (no shell=True, no pipes, chaining, redirections, `$`, or backticks). Repository scripts are
  matched against their full resolved paths under the repository root.
- `adb` is narrowed to sub-commands that act on the phone (`shell`, `exec-out`, `logcat`, `devices`).
- `sleep` is allowed with a bounded numeric duration (<= 60s); `ls` and `mkdir` are allowed only on
  paths inside the granted Write() directories.
- Read() grants are the only files/folders the Read tool may open (PNG/JPG/WEBP files are returned as
  native multimodal images so Gemini sees every screenshot).
- Write() and Edit() grants are the only directories the Write/Edit tools may modify.
- Child processes never receive API keys, tokens, or secrets (GEMINI_*, GOOGLE_*, NOT_FOR_COMMANDS).

stdout gets one JSON object shaped like `claude -p --output-format json` (subtype, num_turns, usage,
modelUsage, result), so scripts/agent_status.py, scripts/map_stats.py and scripts/ecr_trace.py read
Gemini runs identically to Claude Code runs.
"""
import argparse
import base64
import fnmatch
import json
import mimetypes
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from codex_agent import NOT_FOR_COMMANDS, grants

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "gemini-4-hydrogen"
ADB_ALLOWED = ("shell", "exec-out", "logcat", "devices")
REFUSED_TOKENS = (">", "<", "|", ";", "&&", "||", "$", "`")
IMAGE_EXTS = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MAX_TEXT_BYTES = 120_000
MAX_CMD_OUTPUT = 24_000
CMD_TIMEOUT_S = 120

TOOLS = [
    {
        "type": "function",
        "name": "Bash",
        "description": (
            "Run one allowed phone/tool command (no pipes, chaining, redirections, or shell variables). "
            "Use the exact commands listed in the brief."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Single command to run from the repository root."},
            },
            "required": ["command"],
        },
    },
    {
        "type": "function",
        "name": "Read",
        "description": (
            "Read a text file (briefs, personas.json, reports) or view a screenshot image (.png/.jpg) "
            "from an allowed path."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Relative path under the repository root."},
            },
            "required": ["file_path"],
        },
    },
    {
        "type": "function",
        "name": "Write",
        "description": "Create or overwrite a text file under results/<persona>/.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Relative path under results/."},
                "content": {"type": "string", "description": "Full text content to write."},
            },
            "required": ["file_path", "content"],
        },
    },
    {
        "type": "function",
        "name": "Edit",
        "description": "Replace an exact substring in an existing text file under results/<persona>/.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Relative path under results/."},
                "old_string": {"type": "string", "description": "Exact text to replace."},
                "new_string": {"type": "string", "description": "Replacement text."},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
]


def _resolve_in_root(raw_path: str, root: Path) -> Path | None:
    if not raw_path or "\x00" in raw_path:
        return None
    p = Path(raw_path)
    candidate = p.resolve() if p.is_absolute() else (root / p).resolve()
    if not candidate.is_relative_to(root):
        return None
    return candidate


def _path_in_grants(target: Path, grant_paths: list[str], root: Path) -> bool:
    for g in grant_paths:
        base = (root / g).resolve()
        if target == base or target.is_relative_to(base):
            return True
    return False


def _clean_env() -> dict[str, str]:
    blocked = [*NOT_FOR_COMMANDS, "GEMINI_*", "GOOGLE_*"]
    return {
        k: v
        for k, v in os.environ.items()
        if not any(fnmatch.fnmatchcase(k.upper(), pat) for pat in blocked)
    }


def _match_command(tokens: list[str], allowed_prefixes: list[list[str]], writes: list[str], root: Path) -> list[str] | None:
    if not tokens:
        return None
    # Allow bounded sleep
    if tokens[0] == "sleep":
        if len(tokens) == 2:
            try:
                secs = float(tokens[1])
                if 0 <= secs <= 60:
                    return ["sleep", str(secs)]
            except ValueError:
                return None
        return None
    # Allow ls / mkdir strictly inside write grants
    if tokens[0] in ("ls", "mkdir"):
        flags = [t for t in tokens[1:] if t.startswith("-")]
        paths = [t for t in tokens[1:] if not t.startswith("-")]
        if not paths:
            return None
        resolved_paths = []
        for raw in paths:
            rp = _resolve_in_root(raw, root)
            if rp is None or not _path_in_grants(rp, writes, root):
                return None
            resolved_paths.append(str(rp))
        return [tokens[0], *flags, *resolved_paths]

    # Normalize relative script paths in argv against root before matching prefixes
    normalized = list(tokens)
    for i, t in enumerate(normalized):
        if "/" in t and not t.startswith(("/", "-", "~")) and ".." not in Path(t).parts:
            cand = (root / t).resolve()
            if cand.is_relative_to(root) and cand.exists():
                normalized[i] = str(cand)

    for prefix in allowed_prefixes:
        if len(normalized) >= len(prefix) and normalized[: len(prefix)] == prefix:
            if prefix == ["adb"]:
                if len(normalized) < 2 or normalized[1] not in ADB_ALLOWED:
                    return None
            return normalized
    return None


def exec_bash(command: str, allowed_prefixes: list[list[str]], writes: list[str], root: Path, env: dict[str, str]) -> tuple[str, bool]:
    if not isinstance(command, str) or not command.strip():
        return "Refused: empty command.", True
    for bad in REFUSED_TOKENS:
        if bad in command:
            return (
                f"Refused: shell operator '{bad}' is not allowed. Run one plain command per Bash call "
                "(e.g. use `adb logcat -d -t 40` instead of piping to tail).",
                True,
            )
    try:
        tokens = shlex.split(command)
    except ValueError as exc:
        return f"Refused: invalid command quoting ({exc}).", True
    argv = _match_command(tokens, allowed_prefixes, writes, root)
    if argv is None:
        return f"Refused: command not in allowed list: {command}", True
    try:
        proc = subprocess.run(
            argv,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=CMD_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return f"Command timed out after {CMD_TIMEOUT_S}s: {command}", True
    except OSError as exc:
        return f"Failed to execute command: {exc}", True
    out = proc.stdout or ""
    err = proc.stderr or ""
    combined = out + (("\n[stderr]\n" + err) if err.strip() else "")
    if len(combined) > MAX_CMD_OUTPUT:
        combined = combined[:MAX_CMD_OUTPUT] + "\n...[truncated]..."
    if proc.returncode != 0:
        return f"Exit code {proc.returncode}:\n{combined}".strip(), True
    return combined.strip() or "(ok)", False


def exec_read(file_path: str, reads: list[str], writes: list[str], root: Path) -> tuple[str | list[dict], bool]:
    target = _resolve_in_root(file_path, root)
    if target is None or not _path_in_grants(target, reads + writes, root):
        return f"Refused: path not in Read/Write grants: {file_path}", True
    if not target.exists():
        return f"File not found: {file_path}", True
    if target.is_dir():
        entries = sorted(p.name for p in target.iterdir())
        return "\n".join(entries) or "(empty directory)", False
    ext = target.suffix.lower()
    if ext in IMAGE_EXTS:
        mime = IMAGE_EXTS[ext]
        data = base64.b64encode(target.read_bytes()).decode("ascii")
        return [
            {"type": "image", "mime_type": mime, "data": data},
            {"type": "text", "text": f"Loaded screenshot image: {file_path} ({mime})"},
        ], False
    mime_guess, _ = mimetypes.guess_type(str(target))
    if mime_guess and mime_guess.startswith("image/"):
        data = base64.b64encode(target.read_bytes()).decode("ascii")
        return [
            {"type": "image", "mime_type": mime_guess, "data": data},
            {"type": "text", "text": f"Loaded image: {file_path} ({mime_guess})"},
        ], False
    raw = target.read_bytes()
    if len(raw) > MAX_TEXT_BYTES:
        text = raw[:MAX_TEXT_BYTES].decode("utf-8", errors="replace") + "\n...[truncated]..."
    else:
        text = raw.decode("utf-8", errors="replace")
    return text, False


def exec_write(file_path: str, content: str, writes: list[str], root: Path) -> tuple[str, bool]:
    target = _resolve_in_root(file_path, root)
    if target is None or not _path_in_grants(target, writes, root):
        return f"Refused: path not in Write grants: {file_path}", True
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {file_path}", False


def exec_edit(file_path: str, old_string: str, new_string: str, writes: list[str], root: Path) -> tuple[str, bool]:
    target = _resolve_in_root(file_path, root)
    if target is None or not _path_in_grants(target, writes, root):
        return f"Refused: path not in Edit grants: {file_path}", True
    if not target.is_file():
        return f"File not found: {file_path}", True
    text = target.read_text(encoding="utf-8", errors="replace")
    if old_string not in text:
        return f"old_string not found in {file_path}", True
    updated = text.replace(old_string, new_string, 1)
    target.write_text(updated, encoding="utf-8")
    return f"Updated {file_path}", False


def _create_with_retry(client, **kwargs):
    delay = 3.0
    for attempt in range(6):
        try:
            return client.interactions.create(**kwargs)
        except Exception as exc:
            msg = str(exc)
            transient = any(code in msg for code in ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "overloaded"))
            if not transient or attempt == 5:
                raise
            time.sleep(min(delay, 45.0))
            delay *= 2.0


def _extract_usage(interaction, usage: dict[str, int]) -> None:
    u = getattr(interaction, "usage", None)
    if not u:
        return
    in_tok = getattr(u, "total_input_tokens", None) or getattr(u, "input_tokens", None) or 0
    out_tok = getattr(u, "total_output_tokens", None) or getattr(u, "output_tokens", None) or 0
    cached = getattr(u, "total_cached_tokens", None) or getattr(u, "cached_tokens", None) or 0
    thought = getattr(u, "total_thought_tokens", None) or getattr(u, "thought_tokens", None) or 0
    for k, val in (
        ("input_tokens", in_tok),
        ("output_tokens", out_tok + thought),
        ("cache_read_input_tokens", cached),
    ):
        if isinstance(val, int) and not isinstance(val, bool):
            usage[k] += val


def run(args, out=sys.stdout):
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY") or ""
    if not api_key:
        raise SystemExit("gemini_agent: GEMINI_API_KEY is empty")
    model = args.model or DEFAULT_MODEL
    root = Path.cwd().resolve()
    commands, reads, writes = grants(args.allowed, root, skip={"sleep", "ls", "mkdir"}, who="gemini_agent")
    if not writes:
        raise SystemExit("gemini_agent: no Write() grant in --allowed: the agent could not write its report")
    for w in writes:
        (root / w).mkdir(parents=True, exist_ok=True)

    system = Path(args.system_prompt_file).read_text(encoding="utf-8") if args.system_prompt_file else ""
    env = _clean_env()
    client = genai.Client(api_key=api_key, http_options={"timeout": 180_000})

    events_file = open(args.events, "w", encoding="utf-8") if args.events else None
    usage = {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}
    turns = 0
    last_text = ""
    failure = ""
    stopped = False
    start = time.time()

    def log_event(obj: dict) -> None:
        if events_file:
            events_file.write(json.dumps(obj, ensure_ascii=False) + "\n")
            events_file.flush()

    try:
        next_input = args.prompt
        prev_id = None

        while True:
            req = {
                "model": model,
                "input": next_input,
                "system_instruction": system,
                "tools": TOOLS,
            }
            if prev_id:
                req["previous_interaction_id"] = prev_id

            interaction = _create_with_retry(client, **req)
            prev_id = getattr(interaction, "id", None)
            _extract_usage(interaction, usage)

            text = getattr(interaction, "output_text", None)
            if text:
                last_text = text
                log_event({"type": "text", "text": text})

            calls = [
                step for step in (getattr(interaction, "steps", None) or [])
                if getattr(step, "type", None) == "function_call"
            ]
            if not calls:
                break

            results_payload = []
            for call in calls:
                if args.max_turns and turns >= args.max_turns:
                    stopped = True
                    break
                turns += 1
                name = getattr(call, "name", "")
                call_id = getattr(call, "id", "")
                arguments = getattr(call, "arguments", None) or {}
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except ValueError:
                        arguments = {}
                log_event({"type": "tool_use", "turn": turns, "name": name, "arguments": arguments})

                if name == "Bash":
                    res, is_err = exec_bash(arguments.get("command", ""), commands, writes, root, env)
                elif name == "Read":
                    res, is_err = exec_read(arguments.get("file_path", ""), reads, writes, root)
                elif name == "Write":
                    res, is_err = exec_write(arguments.get("file_path", ""), arguments.get("content", ""), writes, root)
                elif name == "Edit":
                    res, is_err = exec_edit(
                        arguments.get("file_path", ""),
                        arguments.get("old_string", ""),
                        arguments.get("new_string", ""),
                        writes,
                        root,
                    )
                else:
                    res, is_err = f"Unknown tool: {name}", True

                log_event({
                    "type": "tool_result",
                    "turn": turns,
                    "name": name,
                    "is_error": is_err,
                    "summary": res if isinstance(res, str) else "[multimodal image result]",
                })
                results_payload.append({
                    "type": "function_result",
                    "call_id": call_id,
                    "name": name,
                    "result": res,
                    "is_error": is_err,
                })

            if stopped:
                break
            next_input = results_payload

    except Exception as exc:
        failure = f"Gemini API error: {exc}"
        sys.stderr.write(failure + "\n")
        log_event({"type": "error", "error": failure})
    finally:
        if events_file:
            events_file.close()

    if stopped:
        subtype = "error_max_turns"
    elif not failure and (turns > 0 or last_text):
        subtype = "success"
    else:
        subtype = "error"

    result = {
        "type": "result",
        "agent": "gemini",
        "subtype": subtype,
        "is_error": subtype != "success",
        "num_turns": turns,
        "duration_ms": int((time.time() - start) * 1000),
        "result": failure or last_text or "Gemini ended with no output",
        "usage": usage,
        "modelUsage": {
            model: {
                "inputTokens": usage["input_tokens"],
                "outputTokens": usage["output_tokens"],
                "cacheReadInputTokens": usage["cache_read_input_tokens"],
                "cacheCreationInputTokens": usage["cache_creation_input_tokens"],
            }
        },
    }
    out.write(json.dumps(result) + "\n")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model id (default: gemini-4-hydrogen)")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--allowed", required=True, help="the Claude Code --allowedTools string of the run")
    ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--system-prompt-file", default=str(ROOT / "SYSTEM_PROMPT.md"))
    ap.add_argument("--events", help="where Gemini agent events go (JSONL)")
    result = run(ap.parse_args(argv))
    return 0 if result["subtype"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())

