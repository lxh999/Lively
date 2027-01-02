#!/usr/bin/env python
"""Phase5 offline mock benchmark for core/fast_loop.py.

This script intentionally:
  * starts only a loopback HTTP SSE mock on an ephemeral port;
  * instantiates FastLoop with a fake vision source and no board executor;
  * does not contact :8080/:8081 or any real Basalt/Lively process;
  * writes only tft_pc_agent/runs/phase5_* artifacts.

The latency numbers below are synthetic mock timings.  They are NOT a real 4B
inference benchmark and must not be reported as cycles_per_min acceptance.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "core"
RUN_DIR = ROOT / "tft_pc_agent" / "runs" / "phase5_20270102"
sys.path.insert(0, str(CORE))

# Avoid importing the optional local Reflex engine during the isolated test.
sys.modules.setdefault(
    "reflex",
    types.SimpleNamespace(
        ReflexEngine=type(
            "ReflexEngine",
            (),
            {
                "__init__": lambda self, *a, **k: None,
                "set_scope": lambda self, *a, **k: None,
                "status": lambda self: {"count": 0},
            },
        )
    ),
)

os.environ["LIVELY_FASTLOOP_URL"] = "http://127.0.0.1:0"

import fast_loop as fl  # noqa: E402

# The test never probes the real TFT driver.
fl._tft_driver_holds_mouse = lambda: False  # type: ignore[assignment]


class FakeVision:
    def jpeg_bytes(self, quality: int = 78, max_side: int = 640):
        return b"\xff\xd8\xff\xe0fake-jpeg", (640, 480), 1.2


class FakeApp:
    vision = FakeVision()
    tl = None


TOKEN_RE = re.compile(r"\s+|[A-Za-z]+|\d+(?:\.\d+)?|[^\sA-Za-z0-9]")


def tokenize(text: str) -> list[str]:
    """Deterministic lexical proxy, NOT a real BPE tokenizer.

    BPE may split digits/punctuation, so a real model can use more tokens than
    this counter.  Results therefore validate parser/early-stop behavior and
    relative truncation, not exact token budgets.
    """
    return TOKEN_RE.findall(text)


def make_samples(rng: random.Random, count: int) -> list[dict]:
    samples: list[dict] = []
    for i in range(count):
        x = rng.randint(1, 99) / 100
        y = rng.randint(1, 99) / 100
        x2 = rng.randint(1, 99) / 100
        y2 = rng.randint(1, 99) / 100
        key = rng.choice(["e", "d", "f", "enter", "esc", "space", "ctrl+s"])
        kind = i % 8
        if kind == 0:
            text, expected = f"C {x:.2f} {y:.2f}", 1
        elif kind == 1:
            text, expected = f"R {x:.2f} {y:.2f}", 1
        elif kind == 2:
            text, expected = f"M {x:.2f} {y:.2f}", 1
        elif kind == 3:
            text, expected = f"K {key}", 1
        elif kind == 4:
            text, expected = f"T {x:.2f} {y:.2f} {x2:.2f} {y2:.2f}", 1
        elif kind == 5:
            text, expected = f"C {x:.2f} {y:.2f}; K {key}", 2
        elif kind == 6:
            # Flat args are supported by FastLoop._normalize and keep the
            # JSON fallback compact; nested {"args": {...}} is also accepted.
            text = json.dumps(
                {"action": "click", "x": round(x, 2), "y": round(y, 2)},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            expected = 1
        else:
            text = json.dumps(
                [
                    {"action": "click", "x": round(x, 2), "y": round(y, 2)},
                    {"action": "key", "keys": key},
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            expected = 2
        samples.append({"text": text, "expected": expected, "tokens": len(tokenize(text))})
    return samples


class Phase5Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # silence test server
        return

    def _send_sse(self, chunks: list[str], delay: float = 0.0, max_tokens: int | None = None):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for chunk in chunks:
                payload = {
                    "id": "chatcmpl-phase5",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": chunk}}],
                }
                self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
                if delay:
                    time.sleep(delay)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Client intentionally closed after early completion.
            return
        except OSError:
            return

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/v1/models"):
            body = json.dumps(
                {"object": "list", "data": [{"id": "phase5-mock-4b", "object": "model"}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):  # noqa: N802
        if not self.path.startswith("/v1/chat/completions"):
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            request = json.loads(raw.decode("utf-8"))
        except Exception:
            request = {}
        state = self.server.phase5  # type: ignore[attr-defined]
        state["last_request"] = request
        mode = state.get("mode", "early")

        if mode == "slow":
            time.sleep(float(state.get("slow_delay_s", 0.3)))
            self._send_sse(["C 0.50 0.50"], 0.0)
            return

        if mode == "truncate":
            text = str(state.get("truncate_text", ""))
            tokens = tokenize(text)
            budget = int(request.get("max_tokens") or state.get("budget") or 16)
            self._send_sse(tokens[:budget], 0.0005)
            return

        # early: emit a long stream after the first complete action.  The
        # production client should close the socket before all chunks arrive.
        chunks = tokenize(str(state.get("early_text", "C 0.50 0.50; K e; M 0.2 0.3")))
        self._send_sse(chunks, float(state.get("chunk_delay_s", 0.02)))


class VirtualClock:
    def __init__(self, start: float = 0.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def record_cycle(
    loop: fl.FastLoop,
    clock: VirtualClock,
    total_ms: float,
    *,
    timeout: bool = False,
) -> None:
    clock.advance(total_ms / 1000.0)
    if timeout:
        loop.timeouts += 1
        loop.timeouts_total += 1
        loop.cycles += 1
        loop.cycles_total += 1
        loop._record_timeout_cycle_locked(total_ms)  # type: ignore[attr-defined]
        loop.hist.append(
            {
                "t": round(clock.t, 3),
                "decision_ms": round(total_ms, 1),
                "ttft_ms": None,
                "exec_ms": 0.0,
                "total_ms": round(total_ms, 1),
                "n": 0,
                "ok": False,
                "suppressed": False,
                "timeout": True,
            }
        )
    else:
        loop.cycles += 1
        loop.cycles_total += 1
        loop._record_completed_cycle_locked(total_ms)  # type: ignore[attr-defined]
        loop.hist.append(
            {
                "t": round(clock.t, 3),
                "decision_ms": round(total_ms, 1),
                "ttft_ms": round(total_ms * 0.6, 1),
                "exec_ms": 1.0,
                "total_ms": round(total_ms, 1),
                "n": 1,
                "ok": True,
                "suppressed": False,
                "timeout": False,
            }
        )


def run_early_stop(loop: fl.FastLoop, server: ThreadingHTTPServer) -> dict:
    server.phase5.update(
        {
            "mode": "early",
            "early_text": "C 0.50 0.50; K e; M 0.20 0.30",
            "chunk_delay_s": 0.03,
        }
    )
    cfg = {
        "max_tokens": 48,
        "max_actions": 1,
        "temperature": 0.1,
        "deadline_ms": 2000,
        "image_max_side": 256,
    }
    loop.plan_epoch = 1
    started = time.perf_counter()
    actions, decision_ms, ttft_ms, raw = loop._decide(  # type: ignore[attr-defined]
        "phase5-mock-4b", cfg, "无", "", ep=1
    )
    elapsed = (time.perf_counter() - started) * 1000.0
    request = server.phase5.get("last_request", {})
    return {
        "elapsed_ms": round(elapsed, 1),
        "decision_ms_returned": round(decision_ms, 1),
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "raw": raw,
        "parsed_actions": actions,
        "action_count": len(actions),
        "request_stop": request.get("stop"),
        "request_stream": request.get("stream"),
        "request_enable_thinking": (
            (request.get("chat_template_kwargs") or {}).get("enable_thinking")
        ),
        # 11 lexical chunks * 30ms is ~330ms; first complete C action is around
        # 3 chunks.  Generous upper bound still proves no wait for [DONE].
        "passed": bool(actions and elapsed < 260.0),
    }


def run_multibyte_sse() -> dict:
    # Split a UTF-8 multibyte Chinese character across arbitrary SSE chunks.
    line = b'data: {"choices":[{"delta":{"content":"\xe4\xb8\xad"}}]}\n\n'
    split_at = 18
    chunks = [line[:split_at], line[split_at:]]
    lines = list(fl._sse_data_lines(chunks))  # type: ignore[attr-defined]
    text = ""
    for raw_line in lines:
        if raw_line.startswith(b"data:"):
            payload = json.loads(raw_line[5:].strip())
            text += payload["choices"][0]["delta"].get("content", "")
    return {"decoded": text, "passed": text == "中" and len(lines) == 1}


def run_truncation(loop: fl.FastLoop, server: ThreadingHTTPServer) -> list[dict]:
    rng = random.Random(20270102)
    samples = make_samples(rng, 20)
    budgets = [4, 8, 12, 16, 24, 32, 48]
    rows: list[dict] = []
    for budget in budgets:
        complete = 0
        parseable = 0
        token_counts = []
        for sample in samples:
            server.phase5.update(
                {
                    "mode": "truncate",
                    "truncate_text": sample["text"],
                    "budget": budget,
                }
            )
            cfg = {
                "max_tokens": budget,
                "max_actions": sample["expected"],
                "temperature": 0.0,
                "deadline_ms": 2000,
                "image_max_side": 256,
            }
            actions, _ms, _ttft, raw = loop._decide(  # type: ignore[attr-defined]
                "phase5-mock-4b", cfg, "无", "", ep=1
            )
            expected = sample["expected"]
            if len(actions) >= expected:
                parseable += 1
            if fl.FastLoop._is_complete_action_output(raw, expected):  # type: ignore[attr-defined]
                complete += 1
            token_counts.append(sample["tokens"])
        rows.append(
            {
                "max_tokens_proxy": budget,
                "samples": len(samples),
                "structural_complete": complete,
                "structural_complete_rate": round(complete / len(samples), 4),
                "parser_action_complete": parseable,
                "parser_action_complete_rate": round(parseable / len(samples), 4),
                "truncated_rate_by_parser": round(1 - parseable / len(samples), 4),
                "median_full_lexical_tokens": sorted(token_counts)[len(token_counts) // 2],
                "max_full_lexical_tokens": max(token_counts),
            }
        )
    return rows


def run_timeout(loop: fl.FastLoop, server: ThreadingHTTPServer) -> dict:
    server.phase5.update({"mode": "slow", "slow_delay_s": 0.3})
    cfg = {
        "max_tokens": 48,
        "max_actions": 1,
        "temperature": 0.1,
        "deadline_ms": 80,
        "image_max_side": 256,
    }
    started = time.perf_counter()
    timed_out = False
    error = ""
    try:
        loop._decide("phase5-mock-4b", cfg, "无", "", ep=1)  # type: ignore[attr-defined]
    except fl._DecideTimeout as e:  # type: ignore[attr-defined]
        timed_out = True
        error = str(e)
    elapsed = (time.perf_counter() - started) * 1000.0
    return {"timed_out": timed_out, "elapsed_ms": round(elapsed, 1), "error": error}


def run_window_and_latency(loop: fl.FastLoop) -> dict:
    # ---- exact partial-window denominator + timeout exclusion ----
    clock = VirtualClock(0.0)
    original = fl.time.monotonic
    fl.time.monotonic = clock  # type: ignore[assignment]
    try:
        loop.started_at = time.time() - 1.0
        loop.started_mono = 0.0
        loop.cycles = 0
        loop.cycles_total = 0
        loop.completed_cycles_total = 0
        loop.timeouts = 0
        loop.timeouts_total = 0
        loop.hist.clear()
        loop._valid_cycle_win.clear()  # type: ignore[attr-defined]
        loop._timeout_win.clear()  # type: ignore[attr-defined]
        for _ in range(5):
            record_cycle(loop, clock, 100.0)
        record_cycle(loop, clock, 500.0, timeout=True)
        partial = loop.status()

        # ---- sliding 60s expiry and recent-window counting ----
        clock.t = 0.0
        loop.started_mono = 0.0
        loop.cycles = 0
        loop.cycles_total = 0
        loop.completed_cycles_total = 0
        loop.timeouts = 0
        loop.timeouts_total = 0
        loop.hist.clear()
        loop._valid_cycle_win.clear()  # type: ignore[attr-defined]
        loop._timeout_win.clear()  # type: ignore[attr-defined]
        for i in range(10):
            record_cycle(loop, clock, 100.0)
        clock.t = 61_000.0
        expired = loop.status()

        for _ in range(3):
            record_cycle(loop, clock, 100.0)
        record_cycle(loop, clock, 500.0, timeout=True)
        recent = loop.status()

        # ---- 600 synthetic rounds, uniform 60..140ms, two 500ms timeouts ----
        clock.t = 0.0
        loop.started_mono = 0.0
        loop.cycles = 0
        loop.cycles_total = 0
        loop.completed_cycles_total = 0
        loop.timeouts = 0
        loop.timeouts_total = 0
        loop.hist.clear()
        loop._valid_cycle_win.clear()  # type: ignore[attr-defined]
        loop._timeout_win.clear()  # type: ignore[attr-defined]
        rng = random.Random(20270102)
        latencies: list[float] = []
        timeout_indexes = {123, 489}
        for i in range(600):
            if i in timeout_indexes:
                record_cycle(loop, clock, 500.0, timeout=True)
            else:
                ms = rng.uniform(60.0, 140.0)
                latencies.append(ms)
                record_cycle(loop, clock, ms)
        profile = loop.status()
    finally:
        fl.time.monotonic = original  # type: ignore[assignment]

    p50 = fl._percentile(latencies, 0.50)  # type: ignore[attr-defined]
    p95 = fl._percentile(latencies, 0.95)  # type: ignore[attr-defined]
    p99 = fl._percentile(latencies, 0.99)  # type: ignore[attr-defined]
    median = sorted(latencies)[len(latencies) // 2]

    return {
        "partial_1s": {
            "valid_completed": partial["completed_cycles_total"],
            "cycles_total": partial["cycles_total"],
            "timeouts": partial["timeouts"],
            "cycles_per_min": partial["cycles_per_min"],
            "timeouts_per_min": partial["timeouts_per_min"],
            "window_s": partial["cycle_window_s"],
            "passed": (
                partial["completed_cycles_total"] == 5
                and partial["cycles_total"] == 6
                and partial["timeouts"] == 1
                and partial["cycles_per_min"] == 300.0
                and partial["timeouts_per_min"] == 60.0
            ),
        },
        "window_expiry": {
            "elapsed_s": 61.0,
            "cumulative_cycles": expired["cycles_total"],
            "valid_in_window": expired["valid_cycles_in_window"],
            "cycles_per_min": expired["cycles_per_min"],
            "passed": expired["valid_cycles_in_window"] == 0 and expired["cycles_per_min"] == 0.0,
        },
        "recent_60s": {
            "valid_in_window": recent["valid_cycles_in_window"],
            "timeouts_in_window": recent["timeouts_in_window"],
            "cycles_per_min": recent["cycles_per_min"],
            "timeouts_per_min": recent["timeouts_per_min"],
            "passed": (
                recent["valid_cycles_in_window"] == 3
                and recent["timeouts_in_window"] == 1
                and recent["cycles_per_min"] == 3.0
                and recent["timeouts_per_min"] == 1.0
            ),
        },
        "latency_profile": {
            "synthetic_completed_rounds": len(latencies),
            "synthetic_timeouts": 2,
            "virtual_elapsed_s": round(clock.t, 2),
            "cycles_per_min": profile["cycles_per_min"],
            "valid_cycles_in_window": profile["valid_cycles_in_window"],
            "timeouts_per_min": profile["timeouts_per_min"],
            "timeout_rate_pct": profile["timeout_rate"],
            "p50_ms": round(p50, 1),
            "p95_ms": round(p95, 1),
            "p99_ms": round(p99, 1),
            "median_ms": round(median, 1),
            "status_total_ms": profile["total_ms"],
            "status_p50_ms": profile["p50_total_ms"],
            "status_p95_ms": profile["p95_total_ms"],
            "status_p99_ms": profile["p99_total_ms"],
            "steady_rate_by_median_period_per_min": round(60000.0 / median, 1),
            "note": "Synthetic 60-140ms uniform latency and two 500ms timeout deadlines; not measured on 4B hardware.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(RUN_DIR / "phase5_mock_result.json"),
        help="JSON result path; default is tft_pc_agent/runs/phase5_20270102/phase5_mock_result.json",
    )
    args = parser.parse_args()

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Phase5Handler)
    server.daemon_threads = True
    server.phase5 = {"mode": "early"}  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    os.environ["LIVELY_FASTLOOP_URL"] = url

    loop = fl.FastLoop(FakeApp(), basalt_url=url)
    loop._model = "phase5-mock-4b"  # avoid /v1/models resolution
    loop._url = url

    result = {
        "schema": "phase5-mock-bench/v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mock_url": url,
        "real_engine_used": False,
        "real_inference_accepted": False,
        "early_stop": {},
        "multibyte_sse": {},
        "truncation": [],
        "window_stats": {},
    }
    try:
        result["multibyte_sse"] = run_multibyte_sse()
        result["early_stop"] = run_early_stop(loop, server)
        result["truncation"] = run_truncation(loop, server)
        result["timeout"] = run_timeout(loop, server)
        result["window_stats"] = run_window_and_latency(loop)
    finally:
        server.shutdown()
        server.server_close()

    checks = [
        result["multibyte_sse"]["passed"],
        result["early_stop"]["passed"],
        result["timeout"]["timed_out"],
        result["window_stats"]["partial_1s"]["passed"],
        result["window_stats"]["window_expiry"]["passed"],
        result["window_stats"]["recent_60s"]["passed"],
    ]
    result["all_logic_checks_passed"] = all(checks)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nWROTE {out_path}")
    return 0 if result["all_logic_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
