"""engine.py - the engine client: how the orchestration layer talks to basalt.

Two implementations behind one interface:
  * BasaltEngine - real HTTP calls to a running basalt serve (OpenAI-compatible
    /v1/chat/completions). Supports streaming and session pinning (the engine's
    conversation cache reuses the prompt prefix across turns, which is what makes
    the shared timeline cheap: each branch's next turn only prefills the delta).
  * MockEngine - deterministic, offline, for tests. Returns scripted or rule-based
    replies so the whole loop can be exercised without a GPU.

The interface is deliberately small: `chat(messages, ...) -> EngineReply`. Streaming
is exposed as a generator of deltas for callers that want it (the dialogue branch
speaks as soon as the first token arrives).
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Callable, Iterator

# Context budget: engine runs max-context 262144; Lively compacts a request's
# messages once they reach 70% of that budget (keeps the latest, summarizes history).
MAX_CONTEXT_TOKENS = int(os.environ.get("LIVELY_MAX_CONTEXT", "262144"))
COMPACT_AT = float(os.environ.get("LIVELY_COMPACT_AT", "0.70"))


def _session_headers(session: str | None = None, extra: dict | None = None) -> dict:
    h = {"Content-Type": "application/json"}
    if session:
        h["x-session-id"] = str(session)
        h["x-session-conversations"] = "1"
    if extra:
        h.update(extra)
    return h



def estimate_tokens(messages: list[dict]) -> int:
    """Conservative token estimate for chat messages (CJK ~1 token per char? use 2 chars/token)."""
    total = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        total += len(str(part.get("text") or "")) // 2
                    elif part.get("type") == "image_url":
                        total += 256
        else:
            total += len(str(c or "")) // 2
        total += 4
    return total


def compact_messages(messages: list[dict], *, max_tokens: int, ratio: float = COMPACT_AT, cap_tokens: int | None = None) -> tuple[list[dict], dict | None]:
    """Compact `messages` when they exceed `ratio` of max_tokens.

    Keeps every system message and the newest user/assistant turn; older history is
    collapsed into one short summary note. Returns (messages, info) where info is None
    when no compaction was needed.
    """
    est = estimate_tokens(messages)
    limit = int(min(max_tokens, cap_tokens) * ratio) if cap_tokens else int(max_tokens * ratio)
    if est <= limit:
        return messages, None
    system = [m for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]
    keep = rest[-2:] if len(rest) > 2 else rest
    old = rest[:-2] if len(rest) > 2 else []
    head_budget = max(400, limit - estimate_tokens(system + keep) - 64)
    chunks = []
    for m in old:
        txt = str(m.get("content") or "").replace("\n", " ")[:120]
        chunks.append(f"{m.get('role', '?')}:{txt}")
    summary = " ".join(chunks)
    if len(summary) > head_budget * 2:
        summary = summary[-head_budget * 2:]
    out = list(system)
    if summary:
        out.append({"role": "system", "content": "[历史摘要/已压缩] " + summary})
    out.extend(keep)
    return out, {"before_tokens": est, "after_tokens": estimate_tokens(out),
                 "limit": limit, "ratio": ratio, "dropped": len(old)}


@dataclass(slots=True)
class EngineReply:
    """One reply from the engine."""

    text: str  # the assistant's visible output
    reasoning: str = ""  # the model's thinking (reasoning_content), if any
    finish: str = ""  # stop / length / ...
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0  # wall time of the call
    raw: dict = field(default_factory=dict)  # the full JSON, for debugging


class EngineClient:
    """Base interface. Implementations: BasaltEngine, MockEngine."""

    def chat(self, messages: list[dict], *, model: str = "", max_tokens: int = 256,
             temperature: float = 0.1, session: str | None = None,
             stream: bool = False, image_b64: str | None = None,
             reasoning_effort: str | None = None, enable_thinking: bool | None = None) -> EngineReply | Iterator[str]:
        raise NotImplementedError

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- basalt


class BasaltEngine(EngineClient):
    """Talks to a running basalt serve over HTTP (OpenAI-compatible).

    `base_url` is like "http://127.0.0.1:8080". `session` maps to basalt's conversation
    cache: passing the same session id across calls lets the engine reuse the prompt
    prefix (KV cache hit), so each turn only prefills the new events.

    Image input: pass `image_b64` (base64 PNG, no data: prefix) and it is injected as a
    `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` content
    block ahead of the last message's text - basalt's VLM path encodes it via the
    sidecar encoder. `reasoning_effort` ("low"/"medium"/"high") and `enable_thinking`
    (False) control the model's thinking budget, mirroring the Skydive client.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8080", *, timeout: float = 60.0) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        # In-flight calls keyed by session: cancel() can now abort ONE branch's call
        # (e.g. the chat brain's answer) without killing the other branches (the task
        # brain's ongoing TFT thinking) - the single shared handle used to nuke every
        # in-flight call at once.
        self._active: dict[str, dict] = {}
        self._active_lock = threading.Lock()
        self.last_compaction: dict | None = None  # info when 70% context compaction fired
        # live sessions (basalt /v1/live/*): session -> {"rid", "resp", "handle", "done", "frames"}
        self._live: dict[str, dict] = {}
        self._live_lock = threading.Lock()

    # -- live sessions (the streaming "watch while it acts" path) -----------------

    def live_start(self, messages: list[dict], *, session: str | None = None,
                   max_tokens: int = 512, image_b64: str | None = None,
                   temperature: float = 0.1, enable_thinking: bool | None = None,
                   reasoning_effort: str | None = None) -> dict:
        """Open a streaming live session (basalt /v1/live/start, SSE) and return IMMEDIATELY.

        The SSE stream is consumed on a background thread, so the caller gets the handle while the reply is
        still generating: frames posted meanwhile (live_post_frame) steer the running reply (the engine stops
        at its own pace, appends the frame after the tokens written so far, and continues - a changed
        condition, not a restart), and the router can inject a USER utterance into the in-flight session
        (the "changed condition, not a restart" path). The reply is drained by live_consume(), which waits
        for the done event the stream thread sets when the SSE ends.

        Returns a handle dict: {"rid", "session", "frames" (list of {"text","ts"} the caller appends to),
        "done" (Event set when the reply ends), "cancelled", "_rec"}."""
        msgs = messages
        if image_b64:
            content = [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_b64}},
                {"type": "text", "text": messages[-1]["content"]},
            ]
            msgs = messages[:-1] + [{"role": messages[-1]["role"], "content": content}]
        body: dict = {"messages": msgs, "max_tokens": max_tokens, "temperature": temperature, "stream": True}
        if session:
            body["session"] = session
        if enable_thinking is False:
            body["enable_thinking"] = False
        elif reasoning_effort or enable_thinking is None:
            body["reasoning_effort"] = reasoning_effort or "low"
        req = urllib.request.Request(
            f"{self._base}/v1/live/start",
            data=json.dumps(body).encode("utf-8"),
            headers=_session_headers(session),
        )
        key = session or f"__live_{int(time.monotonic() * 1000)}__"
        handle = {"cancelled": False}
        done = threading.Event()
        rec = {"rid": None, "resp": None, "handle": handle, "done": done,
               "frames": [], "text": [], "reasoning": [], "finish": ""}
        with self._live_lock:
            self._live[key] = rec

        def stream():
            """Consume the SSE reply on a background thread: append text/reasoning as they arrive, set done
            when the stream ends. Frames the caller appends to rec["frames"] while this runs are picked up by
            the engine's own injection path (basalt reads them mid-generation); this thread only records the
            reply."""
            try:
                resp = urllib.request.urlopen(req, timeout=self._timeout)
            except Exception:
                with self._live_lock:
                    if self._live.get(key) is rec:
                        self._live.pop(key, None)
                done.set()
                return
            rec["resp"] = resp
            try:
                for raw in resp:
                    if handle["cancelled"]:
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        d = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    typ = d.get("type")
                    if typ == "live_start":
                        rec["rid"] = d.get("request_id")
                    elif typ == "event":
                        kind = d.get("kind")
                        text = d.get("text") or ""
                        if kind == "content" and text:
                            rec["text"].append(text)
                        elif kind == "reasoning" and text:
                            rec["reasoning"].append(text)
                    elif typ == "done":
                        rec["finish"] = d.get("finish", "")
            finally:
                try:
                    resp.close()
                except Exception:
                    pass
                done.set()
                with self._live_lock:
                    if self._live.get(key) is rec:
                        self._live.pop(key, None)

        threading.Thread(target=stream, name=f"live-{key}", daemon=True).start()
        return {"rid": None, "session": key, "frames": rec["frames"], "done": done,
                "cancelled": handle["cancelled"], "_rec": rec}

    def live_post_frame(self, handle: dict, text: str, ts: float | None = None,
                        image: str | None = None) -> None:
        """Post a condition update to the RUNNING live session (basalt /v1/live/frame).

        The engine injects it mid-generation: it stops at its own pace, appends the frame after the tokens
        written so far, and the reply continues - the model sees the new condition on its next action
        instead of being restarted. The frame is also appended to handle["frames"] (the session's local
        queue, used by the mock and for callers that batch frames). `image` is a data: URL of the frame's
        pixels: the engine encodes it and shows the model the new screen, not just a description of it."""
        if not text and not image:
            return
        ts = ts if ts is not None else time.time()
        try:
            handle["frames"].append({"text": text, "ts": ts, "image": image})
        except Exception:
            pass
        # send it to the engine so a RUNNING session actually picks it up mid-generation
        sess = handle.get("session")
        if not sess:
            return
        try:
            frame = {"text": text or "", "ts": ts}
            if image:
                frame["image"] = image
            body = {"frames": [frame], "session": sess, "max_age_s": 0}
            req = urllib.request.Request(
                f"{self._base}/v1/live/frame",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=5).close()
        except Exception:
            pass                                   # a dead/finished session: the frame is simply dropped

    def live_consume(self, handle: dict, on_delta: Callable[[str], None] | None = None,
                     on_reasoning: Callable[[str], None] | None = None,
                     timeout: float = 0.0) -> EngineReply:
        """Block until the live session ends (its SSE stream drains), then return the full reply. Frames
        posted meanwhile steer the reply; the returned text is everything the model wrote across all passes."""
        rec = handle.get("_rec")
        if rec is None:
            return EngineReply(text="", finish="no_session")
        if timeout > 0:
            rec["done"].wait(timeout)
        else:
            rec["done"].wait()
        return EngineReply(text="".join(rec["text"]), reasoning="".join(rec["reasoning"]),
                           finish=rec["finish"] or ("cancelled" if handle.get("cancelled") else "stop"),
                           latency_s=0.0)

    def live_available(self) -> bool:
        """True when the engine exposes the /v1/live/* routes (basalt >= the live-service build)."""
        try:
            req = urllib.request.Request(f"{self._base}/v1/live/frame",
                                         data=json.dumps({"frames": []}).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=2) as resp:
                return resp.status < 500
        except urllib.error.HTTPError as e:
            return e.code != 404          # 409/400 = route exists, no frames / bad body
        except Exception:
            return False

    def cancel(self, scope: str | None = None) -> None:
        """Abort in-flight call(s). scope=None aborts ALL (legacy); a session id aborts
        just that branch's call, so a user interrupt never kills another brain's work."""
        with self._active_lock:
            if scope is None:
                targets = list(self._active.values())
            else:
                h = self._active.get(scope)
                targets = [h] if h else []
            for h in targets:
                h["cancelled"] = True

    def chat_stream(self, messages: list[dict], *, on_delta: Callable[[str], None] | None = None,
                    on_reasoning: Callable[[str], None] | None = None,
                    max_tokens: int = 256, temperature: float = 0.1, session: str | None = None,
                    image_b64: str | None = None, reasoning_effort: str | None = None) -> EngineReply:
        """Stream both visible text and thinking (reasoning_content) as they arrive.

        `on_delta` fires on the first text token (TTS starts speaking immediately),
        `on_reasoning` fires on thinking deltas (the console shows live thinking).
        Returns the complete EngineReply so the caller can store both text and reasoning.
        """
        msgs = messages
        if image_b64:
            content = [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_b64}},
                {"type": "text", "text": messages[-1]["content"]},
            ]
            msgs = messages[:-1] + [{"role": messages[-1]["role"], "content": content}]
        msgs, comp = compact_messages(msgs, max_tokens=MAX_CONTEXT_TOKENS)
        if comp:
            self.last_compaction = comp
        body: dict = {"messages": msgs, "max_tokens": max_tokens,
                      "temperature": temperature, "stream": True}
        if session:
            body["session"] = session
        if reasoning_effort is None:
            reasoning_effort = "low"
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        req = urllib.request.Request(
            f"{self._base}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=_session_headers(session),
        )
        t0 = time.monotonic()
        key = session or "__stream__"
        handle = {"cancelled": False}
        with self._active_lock:
            self._active[key] = handle
        out: list[str] = []
        reason: list[str] = []
        finish = ""
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                for raw in resp:
                    if handle["cancelled"]:
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        d = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    for ch in d.get("choices", []):
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
                        delta = ch.get("delta", {}) or {}
                        rc = delta.get("reasoning_content")
                        if rc:
                            reason.append(rc)
                            if on_reasoning:
                                on_reasoning(rc)
                        piece = delta.get("content")
                        if piece:
                            out.append(piece)
                            if on_delta:
                                on_delta(piece)
            return EngineReply(text="".join(out), reasoning="".join(reason), finish=finish,
                               latency_s=time.monotonic() - t0)
        finally:
            with self._active_lock:
                if self._active.get(key) is handle:
                    self._active.pop(key, None)

    def chat(self, messages: list[dict], *, model: str = "", max_tokens: int = 256,
             temperature: float = 0.1, session: str | None = None,
             stream: bool = False, image_b64: str | None = None,
             reasoning_effort: str | None = None, enable_thinking: bool | None = None) -> EngineReply | Iterator[str]:
        msgs = messages
        if image_b64:
            content = [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_b64}},
                {"type": "text", "text": messages[-1]["content"]},
            ]
            msgs = messages[:-1] + [{"role": messages[-1]["role"], "content": content}]
        msgs, comp = compact_messages(msgs, max_tokens=MAX_CONTEXT_TOKENS)
        if comp:
            self.last_compaction = comp
        body: dict = {
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        # Never send "model": "" - basalt treats an empty string as a literal model
        # name and returns 404 model_not_found. Omitting it uses the loaded model.
        if model:
            body["model"] = model
        if session:
            body["session"] = session
        # Thinking stays on (user requirement), with low effort so it doesn't eat the
        # entire max_tokens budget on short structured replies.
        if enable_thinking is False:
            body["enable_thinking"] = False
        elif reasoning_effort or enable_thinking is None:
            body["reasoning_effort"] = reasoning_effort or "low"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        if stream:
            return self._stream(req, t0, session)
        key = session or "__chat__"
        handle = {"cancelled": False}
        with self._active_lock:
            self._active[key] = handle
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            return self._parse(d, t0)
        finally:
            with self._active_lock:
                if self._active.get(key) is handle:
                    self._active.pop(key, None)

    def _stream(self, req: urllib.request.Request, t0: float,
                session: str | None = None) -> Iterator[str]:
        """Yield text deltas as they arrive (SSE). The dialogue branch uses this to speak
        the first token as soon as it exists. Honors cancel(scope) mid-stream."""
        key = session or "__stream__"
        handle = {"cancelled": False}
        with self._active_lock:
            self._active[key] = handle
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                for raw in resp:
                    if handle["cancelled"]:
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        return
                    try:
                        d = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    for ch in d.get("choices", []):
                        delta = ch.get("delta", {})
                        piece = delta.get("content")
                        if piece:
                            yield piece
        finally:
            with self._active_lock:
                if self._active.get(key) is handle:
                    self._active.pop(key, None)

    def _parse(self, d: dict, t0: float) -> EngineReply:
        choice = (d.get("choices") or [{}])[0]
        msg = choice.get("message", {})
        usage = d.get("usage", {})
        return EngineReply(
            text=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or "",
            finish=choice.get("finish_reason", ""),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_s=time.monotonic() - t0,
            raw=d,
        )


# --------------------------------------------------------------------------- mock


class MockEngine(EngineClient):
    """Deterministic offline engine for tests and development.

    `responder` is a callable: (messages, session) -> (text, reasoning). If None, a
    default rule-based responder is used that echoes the last user message - enough to
    exercise the loop end to end.
    """

    def __init__(self, responder=None, *, latency: float = 0.0) -> None:
        self._responder = responder or _default_responder
        self._latency = latency
        self.calls: list[dict] = []  # record of every chat() for assertions
        self._active: dict[str, dict] = {}
        self._active_lock = threading.Lock()
        # live sessions (mirrors BasaltEngine.live_*): session -> {"rec", "handle", "done", "frames"}
        self._live: dict[str, dict] = {}
        self._live_lock = threading.Lock()

    # -- live sessions (offline mock of the /v1/live/* path) ----------------------

    def live_start(self, messages: list[dict], *, session: str | None = None,
                   max_tokens: int = 512, image_b64: str | None = None,
                   temperature: float = 0.1, enable_thinking: bool | None = None,
                   reasoning_effort: str | None = None) -> dict:
        """Open a mock live session: streams the responder's text in small pieces so a caller can post frames
        mid-generation and see them steer the reply (the mock re-renders the reply with any frames posted so
        far, like basalt's inject_update). Returns the same handle shape as BasaltEngine.live_start."""
        text, reasoning = self._responder(messages, session)
        key = session or f"__live_{int(time.monotonic() * 1000)}__"
        handle = {"cancelled": False}
        done = threading.Event()
        rec = {"rid": None, "resp": None, "handle": handle, "done": done,
               "frames": [], "text": [], "reasoning": [], "finish": ""}
        with self._live_lock:
            self._live[key] = rec

        def stream():
            n = len(text)
            step = max(1, n // 24)          # ~24 pieces, enough granularity to interleave frames
            i = 0
            while i < n and not handle["cancelled"]:
                piece = text[i:i + step]
                i += step
                rec["text"].append(piece)
                if rec["frames"]:
                    # a frame arrived mid-generation: the mock appends it as a visible note, mirroring
                    # basalt (frame becomes a new user turn after the tokens written so far)
                    f = rec["frames"].pop(0)
                    rec["text"].append(f"\n[frame ts={f.get('ts')}] {f.get('text')}")
                time.sleep(0.01)
            if not handle["cancelled"]:
                rec["finish"] = "stop"
            done.set()

        threading.Thread(target=stream, daemon=True).start()
        return {"rid": None, "session": key, "frames": rec["frames"], "done": done,
                "cancelled": handle["cancelled"], "_rec": rec}

    def live_post_frame(self, handle: dict, text: str, ts: float | None = None,
                        image: str | None = None) -> None:
        if not text and not image:
            return
        try:
            handle["frames"].append({"text": text, "ts": ts if ts is not None else time.time(),
                                     "image": image})
        except Exception:
            pass

    def live_consume(self, handle: dict, on_delta: Callable[[str], None] | None = None,
                     on_reasoning: Callable[[str], None] | None = None,
                     timeout: float = 0.0) -> EngineReply:
        rec = handle.get("_rec")
        if rec is None:
            return EngineReply(text="", finish="no_session")
        rec["done"].wait(timeout if timeout > 0 else None)
        return EngineReply(text="".join(rec["text"]), reasoning="".join(rec["reasoning"]),
                           finish=rec["finish"] or ("cancelled" if handle.get("cancelled") else "stop"),
                           latency_s=self._latency)

    def live_available(self) -> bool:
        return True

    def cancel(self, scope: str | None = None) -> None:
        """Abort in-flight call(s) by session scope (mirrors BasaltEngine)."""
        with self._active_lock:
            if scope is None:
                targets = list(self._active.values())
            else:
                h = self._active.get(scope)
                targets = [h] if h else []
            for h in targets:
                h["cancelled"] = True

    def chat(self, messages: list[dict], *, model: str = "", max_tokens: int = 256,
             temperature: float = 0.1, session: str | None = None,
             stream: bool = False, image_b64: str | None = None,
             reasoning_effort: str | None = None, enable_thinking: bool | None = None) -> EngineReply | Iterator[str]:
        self.calls.append({"messages": messages, "session": session, "max_tokens": max_tokens,
                           "has_image": image_b64 is not None})
        key = session or "__chat__"
        handle = {"cancelled": False}
        with self._active_lock:
            self._active[key] = handle
        try:
            if self._latency:
                # sleep in small steps so cancel() can abort mid-wait
                deadline = time.monotonic() + self._latency
                while time.monotonic() < deadline:
                    if handle["cancelled"]:
                        return EngineReply(text="", reasoning="", finish="cancelled",
                                           latency_s=self._latency)
                    time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
            text, reasoning = self._responder(messages, session)
            if handle["cancelled"]:
                return EngineReply(text="", reasoning="", finish="cancelled",
                                   latency_s=self._latency)
            if stream:
                def gen():
                    for ch in text:
                        if handle["cancelled"]:
                            return
                        yield ch
                return gen()
            return EngineReply(
                text=text,
                reasoning=reasoning,
                finish="stop",
                prompt_tokens=sum(len(m.get("content", "")) // 4 for m in messages),
                completion_tokens=len(text) // 4,
                latency_s=self._latency,
            )
        finally:
            with self._active_lock:
                if self._active.get(key) is handle:
                    self._active.pop(key, None)


    def chat_stream(self, messages: list[dict], *, on_delta: Callable[[str], None] | None = None,
                    on_reasoning: Callable[[str], None] | None = None,
                    max_tokens: int = 256, temperature: float = 0.1, session: str | None = None,
                    image_b64: str | None = None, reasoning_effort: str | None = None) -> EngineReply:
        self.calls.append({"messages": messages, "session": session, "max_tokens": max_tokens,
                           "has_image": image_b64 is not None, "stream": True})
        key = session or "__stream__"
        handle = {"cancelled": False}
        with self._active_lock:
            self._active[key] = handle
        try:
            if self._latency:
                deadline = time.monotonic() + self._latency
                while time.monotonic() < deadline:
                    if handle["cancelled"]:
                        return EngineReply(text="", reasoning="", finish="cancelled",
                                           latency_s=self._latency)
                    time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
            text, reasoning = self._responder(messages, session)
            if handle["cancelled"]:
                return EngineReply(text="", reasoning="", finish="cancelled",
                                   latency_s=self._latency)
            if on_reasoning and reasoning:
                on_reasoning(reasoning)
            if on_delta and text:
                on_delta(text)
            return EngineReply(text=text, reasoning=reasoning, finish="stop",
                               prompt_tokens=sum(len(m.get("content", "")) // 4 for m in messages),
                               completion_tokens=len(text) // 4, latency_s=self._latency)
        finally:
            with self._active_lock:
                if self._active.get(key) is handle:
                    self._active.pop(key, None)


def _default_responder(messages: list[dict], session: str | None) -> tuple[str, str]:
    """Echo a short marker. Deliberately contains NO JSON, so _parse_json_action in the
    workers won't mistake a timeline-snapshot fragment for a model decision. Real
    responses come from BasaltEngine (or a test-supplied responder that returns proper
    JSON for the structured workers)."""
    last = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last = m.get("content", "")
            break
    # take only the trailing question, not the whole prompt (which contains snapshot JSON)
    tail = last.splitlines()[-1] if last else ""
    return f"[mock] {tail[:80]}", "[mock thinking]"