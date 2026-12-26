"""agent_tools.py - the Agent worker's hands: real local tools.

The execution worker drives the desktop (launch/click/key/type). The AGENT worker
does the real work a coding assistant does: writes code, runs commands, reads and
writes files, looks things up. This module is the pure tool layer - every tool is a
plain function `fn(**args) -> {"ok": bool, ...}` that AgentWorker dispatches by name.

Safety rails (deliberately strict, this runs unattended on the user's machine):
  * writes are refused on system / protected directories (Windows, Program Files,
    Users profile roots, the .workbuddy personal-data folders, ...);
  * `run_cmd` is capped by a wall-clock timeout and its output is truncated;
  * file reads/writes are size-capped so one bad tool call cannot fill memory;
  * every tool returns ok/why so the model can see the failure and recover.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

# --------------------------------------------------------------------------- limits

MAX_WRITE_BYTES = 2 * 1024 * 1024      # 2 MiB per write_file call
MAX_READ_BYTES = 256 * 1024            # 256 KiB per read_file call
CMD_TIMEOUT_S = 120                    # wall-clock cap for run_cmd
OUTPUT_CAP = 8000                      # chars kept from stdout/stderr (head+tail)
URL_TIMEOUT_S = 20


# --------------------------------------------------------------------------- guards

def _home() -> Path:
    return Path(os.path.expanduser("~"))


def _norm(path: str) -> Path:
    """Expand ~ and %VAR%, make absolute, without resolving symlinks (a dangling path
    must still be checkable against the deny list).

    The model often writes Windows paths with environment variables (%USERPROFILE%,
    %TEMP%, ...); expanding them here means every file tool sees the real path instead of a
    literal "%USERPROFILE%\\Desktop" that never exists. expandvars leaves unknown %...% alone.
    """
    p = Path(os.path.expandvars(str(path))).expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    return p


def _protected(p: Path) -> bool:
    """True when `p` is inside a system / protected directory.

    Case-insensitive because Windows paths are. Checked against the real path AND
    the raw path, so a symlink cannot smuggle a write into a protected tree.

    The user's own profile root (C:\\Users\\<name>) is protected, but its subfolders
    (Desktop, Documents, Temp, ...) are NOT: the agent legitimately works there.
    Only the profile root itself and the personal `.workbuddy` data folders are
    refused; everything else under the profile is fair game.
    """
    candidates = {p}
    try:
        candidates.add(p.resolve())
    except OSError:
        pass
    home = _home().resolve()
    win = Path(os.environ.get("SystemRoot", r"C:\Windows")).resolve()
    prog = [x for x in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")) if x]
    prefixes: list[Path] = [win, Path("C:\\Windows"), Path("C:\\Program Files"),
                            Path("C:\\Program Files (x86)"), Path("C:\\ProgramData")]
    prefixes += [Path(x) for x in prog]
    for c in candidates:
        cs = str(c).lower().replace("/", "\\")
        for pre in prefixes:
            ps = str(pre).lower().replace("/", "\\") + "\\"
            if cs.startswith(ps):
                return True
        # the user profile ROOT itself (not its subfolders)
        hs = str(home).lower().replace("/", "\\")
        if cs == hs:
            return True
        # personal .workbuddy data folders (never write there)
        if "\\.workbuddy\\" in cs + "\\" and "workspace" not in cs.lower():
            return True
    return False


def _write_target_ok(path: str) -> tuple[bool, str]:
    """Guard for write/append: must be absolute-or-home path, and not protected."""
    p = _norm(path)
    if _protected(p):
        return False, f"refusing to write into a protected path: {p}"
    return True, ""


def _cap(text: str, limit: int = OUTPUT_CAP) -> str:
    """Head + tail of a long output, so the model sees both the start (errors
    usually appear early) and the end (results usually appear last)."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n...[{len(text) - limit} chars truncated]...\n" + text[-half:]


def _run(cmd: str, *, shell: str = "cmd", timeout: int = CMD_TIMEOUT_S, cwd: str | None = None) -> dict:
    """Run a shell command, capture output, enforce the timeout. Never raises."""
    try:
        proc = subprocess.run(
            cmd, shell=shell, capture_output=True, text=True, timeout=timeout,
            cwd=cwd or str(Path.cwd()), errors="replace",
        )
        out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
        return {"ok": proc.returncode == 0, "returncode": proc.returncode,
                "output": _cap(out.strip())}
    except subprocess.TimeoutExpired as e:
        partial = ""
        try:
            partial = ((e.output or b"").decode("utf-8", "replace")
                       + ((e.stderr or b"").decode("utf-8", "replace")))
        except Exception:
            pass
        return {"ok": False, "returncode": -1,
                "output": f"TIMEOUT after {timeout}s\n" + _cap(partial.strip())}
    except Exception as e:  # noqa: BLE001 - tool layer must never crash the worker
        return {"ok": False, "returncode": -1, "output": f"error: {e}"}


# --------------------------------------------------------------------------- file tools


def read_file(path: str, max_bytes: int = MAX_READ_BYTES) -> dict:
    """Read a text file (capped). Binary files are reported, not dumped."""
    p = _norm(path)
    try:
        size = p.stat().st_size
        with p.open("rb") as f:
            data = f.read(int(max_bytes))
        if b"\x00" in data[:4096]:
            return {"ok": False, "why": f"{p} looks binary ({size} bytes)", "size": size}
        text = data.decode("utf-8", "replace")
        note = ""
        if size > len(data):
            note = f"[file is {size} bytes; showing first {len(data)}]"
        return {"ok": True, "path": str(p), "size": size, "content": _cap(text), "note": note}
    except FileNotFoundError:
        return {"ok": False, "why": f"no such file: {p}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"read failed: {e}"}


def write_file(path: str, content: str, append: bool = False) -> dict:
    """Create/overwrite (or append to) a text file. UTF-8, protected paths refused."""
    ok, why = _write_target_ok(path)
    if not ok:
        return {"ok": False, "why": why}
    p = _norm(path)
    try:
        if len(content.encode("utf-8")) > MAX_WRITE_BYTES:
            return {"ok": False, "why": f"content exceeds {MAX_WRITE_BYTES} bytes"}
        p.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with p.open(mode, encoding="utf-8", newline="") as f:
            f.write(content)
        return {"ok": True, "path": str(p), "bytes": len(content.encode("utf-8")),
                "mode": "append" if append else "write"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"write failed: {e}"}


def list_dir(path: str = ".", pattern: str = "*", limit: int = 200) -> dict:
    """List a directory's entries (optionally glob-filtered)."""
    p = _norm(path)
    try:
        entries = []
        for child in sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
            if not (child.match(pattern) if pattern != "*" else True):
                continue
            kind = "dir" if child.is_dir() else "file"
            try:
                size = child.stat().st_size if kind == "file" else 0
            except OSError:
                size = -1
            entries.append({"name": child.name, "kind": kind, "size": size})
            if len(entries) >= limit:
                break
        return {"ok": True, "path": str(p), "entries": entries,
                "truncated": len(entries) >= limit}
    except FileNotFoundError:
        return {"ok": False, "why": f"no such directory: {p}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"list failed: {e}"}


def search_file(root: str, pattern: str, limit: int = 50) -> dict:
    """Recursively find files matching a glob pattern (e.g. *.py, report*.docx)."""
    p = _norm(root)
    if not p.is_dir():
        return {"ok": False, "why": f"not a directory: {p}"}
    hits: list[str] = []
    try:
        for hit in p.rglob(pattern):
            # skip noisy dirs so the search stays fast and the list readable
            parts = {x.lower() for x in hit.parts}
            if parts & {".git", "node_modules", "__pycache__", ".venv", "venv",
                        "$recycle.bin", "system volume information"}:
                continue
            hits.append(str(hit))
            if len(hits) >= limit:
                break
        return {"ok": True, "root": str(p), "pattern": pattern, "matches": hits,
                "truncated": len(hits) >= limit}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"search failed: {e}"}


# --------------------------------------------------------------------------- command tools


def run_cmd(command: str, shell: str = "cmd", timeout: int = CMD_TIMEOUT_S,
            cwd: str | None = None) -> dict:
    """Run a shell command. shell='cmd' (default) or 'powershell'."""
    if not command or not command.strip():
        return {"ok": False, "why": "empty command"}
    if shell not in ("cmd", "powershell"):
        return {"ok": False, "why": "shell must be 'cmd' or 'powershell'"}
    try:
        timeout = max(1, min(int(timeout), 600))
    except (TypeError, ValueError):
        timeout = CMD_TIMEOUT_S
    if shell == "powershell":
        # -NoProfile -NonInteractive: never wait for input, never load user profile
        full = f"powershell -NoProfile -NonInteractive -Command {command}"
    else:
        full = command
    return _run(full, shell="cmd", timeout=timeout, cwd=cwd)


def open_path(path: str) -> dict:
    """Open a file/folder/URL with the system default handler (like double-click)."""
    p = str(path)
    try:
        if re.match(r"^https?://", p):
            os.startfile(p)  # noqa: S606 - deliberate: open in default browser
        else:
            os.startfile(str(_norm(p)))  # noqa: S606
        return {"ok": True, "opened": p}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"open failed: {e}"}


# --------------------------------------------------------------------------- network tools


def http_get(url: str, max_chars: int = 6000) -> dict:
    """GET a URL, return the body (text, capped). For fetching docs/APIs."""
    try:
        req = urllib.request.Request(str(url), headers={"User-Agent": "Lively-Agent/1.0"})
        with urllib.request.urlopen(req, timeout=URL_TIMEOUT_S) as resp:
            ctype = resp.headers.get("Content-Type", "")
            data = resp.read(400_000)
        if "json" in ctype or str(url).endswith(".json"):
            body = data.decode("utf-8", "replace")
        else:
            body = data.decode("utf-8", "replace")
        return {"ok": True, "url": url, "status": 200, "content_type": ctype,
                "content": _cap(body, max_chars)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"GET failed: {e}"}


# --------------------------------------------------------------------------- dispatch table

TOOLS: dict[str, callable] = {
    "read_file": read_file,
    "write_file": write_file,
    "list_dir": list_dir,
    "search_file": search_file,
    "run_cmd": run_cmd,
    "open_path": open_path,
    "http_get": http_get,
}


def dispatch(name: str, args: dict | None) -> dict:
    """Run one tool by name. Unknown name -> ok=False with the tool list."""
    fn = TOOLS.get(name)
    if fn is None:
        return {"ok": False, "why": f"unknown tool '{name}'; available: {', '.join(sorted(TOOLS))}"}
    try:
        return fn(**(args or {}))
    except TypeError as e:
        return {"ok": False, "why": f"bad arguments for {name}: {e}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"{name} crashed: {e}"}


if __name__ == "__main__":  # manual smoke test: python agent_tools.py
    print(dispatch("run_cmd", {"command": "echo hello from agent_tools"}))
    print(dispatch("write_file", {"path": str(Path.cwd() / "_agent_tools_tmp.txt"), "content": "tmp"}))
    print(dispatch("read_file", {"path": str(Path.cwd() / "_agent_tools_tmp.txt")}))
    print(dispatch("write_file", {"path": r"C:\Windows\evil.txt", "content": "x"}))  # must refuse