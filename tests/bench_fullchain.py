"""Full-chain FastLoop benchmark with BOTH engines resident (4B :8081 + 35B :8080).

Prerequisites:
- Start both basalt engines first (e.g. via START-LIVELY.cmd, 4B first then 35B), or set
  FAST_MODEL_URL / SLOW_MODEL_URL env vars to match your running engines.
- Run with Lively's Python venv (needs dxcam, numpy, pillow):
      python tests/bench_fullchain.py
  Results are written to tests/_bench_fullchain_result.json.

Safety guarantees:
- LIVELY_BOARD_URL is redirected to a local HTTP stub on 127.0.0.1 that ONLY records
  payloads and returns {"success": True}; no command reaches a physical board.
- executor_desktop's SendInput / keybd_event / mouse_event / _click / _key are wrapped with
  a tripwire that counts and raises if ANY local desktop injection is attempted.
- Runs the REAL ScreenPerception + VisionBridge + FastLoop + console2 HTTP /fastloop handler
  on an isolated local port (default 15003).
"""
import ctypes
import json
import os
import statistics
import sys
import threading
import time
import types
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CORE = os.environ.get("LIVELY_CORE_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STUB_PORT = int(os.environ.get("BENCH_STUB_PORT", "18080"))
CONSOLE_PORT = int(os.environ.get("BENCH_CONSOLE_PORT", "15003"))

os.environ["LIVELY_BOARD_URL"] = f"http://127.0.0.1:{STUB_PORT}"
sys.path.insert(0, CORE)

# ---------------- board HTTP stub ----------------
writes = []
writes_lock = threading.Lock()


class BoardStub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"content": ""}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        t_recv = time.time()
        info = {"t": t_recv, "bytes": len(raw), "ncmd": 0, "types": []}
        try:
            doc = json.loads(raw.decode("utf-8"))
            if doc.get("filename") == "tft_cmd.txt":
                payload = json.loads(doc.get("content") or "{}")
                cmds = payload.get("cmds") or []
                info["ncmd"] = len(cmds)
                info["types"] = [c.get("type") for c in cmds[:4]]
        except Exception as e:
            info["err"] = str(e)
        with writes_lock:
            writes.append(info)
        body = json.dumps({"success": True}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


stub_srv = ThreadingHTTPServer(("127.0.0.1", STUB_PORT), BoardStub)
threading.Thread(target=stub_srv.serve_forever, daemon=True).start()

import executor_desktop as _ed  # noqa: E402
import console2  # noqa: E402
from fast_loop import FastLoop  # noqa: E402

# ---------------- local input tripwire ----------------
local_inject_attempts = []


def _tripwire(name):
    def _guard(*a, **kw):
        local_inject_attempts.append((time.time(), name))
        raise RuntimeError(f"LOCAL INPUT TRIPWIRE: {name} attempted during benchmark!")
    return _guard


for fn in ("SendInput", "keybd_event", "mouse_event"):
    if hasattr(_ed._u, fn):
        setattr(_ed._u, fn, _tripwire(fn))
_ed._click = _tripwire("executor_desktop._click")
_ed._key = _tripwire("executor_desktop._key")


def get_cursor():
    from ctypes import wintypes as wt
    pt = wt.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return (int(pt.x), int(pt.y))


def pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q / 100.0 * (len(s) - 1)))))
    return round(s[idx], 1)


def summarize(vals):
    if not vals:
        return {}
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), 1),
        "median": round(statistics.median(vals), 1),
        "p90": pct(vals, 90),
        "p95": pct(vals, 95),
        "p99": pct(vals, 99),
        "min": round(min(vals), 1),
        "max": round(max(vals), 1),
    }


def http_json(method, url, payload=None, timeout=15):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


from perception import ScreenPerception  # noqa: E402
from vision_bridge import VisionBridge  # noqa: E402

perc = ScreenPerception(target_fps=30.0, diff_threshold=0.25)
perc.start()
time.sleep(1.5)
print("[perception] started, latest frame present:", perc.latest() is not None,
      "stats:", perc.stats, flush=True)

app = types.SimpleNamespace(fast_loop=None, perception=perc)
app.vision = VisionBridge(perc.latest, max_age_s=2.0, max_side=0, source_series=perc.ring)
fl = FastLoop(app, basalt_url="http://127.0.0.1:8081")
app.fast_loop = fl
console_srv = console2.serve(app, open_browser=False, port=CONSOLE_PORT)
BASE = f"http://127.0.0.1:{CONSOLE_PORT}"

GOAL = ("云顶之弈「棱彩音乐盛典」全程驾驶，本局运营「艾希 + 露露」体系（艾希主C输出，露露辅助/凑羁绊）。"
        "优先在商店锁定艾希、露露及羁绊同伴，尽快艾希升2星；散件合攻速/AD装给艾希。经济优先攒到50金再D牌。"
        "看到场上还有蓝色奖励球就右键点它收干净，任何弹窗立刻点掉不卡流程。")
POLICY = "【收球】场上奖励球用 right click 右键点球拾取，左键无效；艾希优先2星，露露凑羁绊。D刷新/F买经验/E卖牌。攒够50金再D。"

fl.config(dry_run=False)
results = {
    "meta": {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "chain": "real ScreenPerception(30fps dxcam) -> VisionBridge.jpeg_bytes(640px q78) -> 4B :8081 stream VLM -> DSL parse/normalize -> click cooldown -> _ed.board_batch -> HTTP POST /api/algorithm/script/save -> local board stub",
        "console": f"real console2.serve on :{CONSOLE_PORT}",
        "board_stub": f"127.0.0.1:{STUB_PORT} (records write, returns success immediately, no HID execution)",
        "physical_board_192_168_1_152": "offline (ping 100% loss verified before run)",
        "interval_ms": 150,
        "image_max_side": 640,
        "dry_run": False,
    },
    "cursor_start": get_cursor(),
}
print("[meta] board stub + console HTTP ready", flush=True)

# ---- T1: direct board_batch RTT ----
t1 = []
for i in range(200):
    t0 = time.perf_counter()
    r = _ed.board_batch([{"action": "click", "args": {"x": 0.42, "y": 0.63}}], verify=False)
    t1.append((time.perf_counter() - t0) * 1000.0)
    assert r.get("ok"), f"T1 board_batch failed: {r}"
results["T1_board_batch_http_ms"] = summarize(t1)
print("[T1] board_batch RTT:", results["T1_board_batch_http_ms"], flush=True)

# ---- T2: local geometric command via real HTTP /fastloop (loop not running) ----
t2_http, t2_c2a, t2_board = [], [], []
local_texts = ["按d", "点击右下角", "移动到左上角"]
for i in range(90):
    txt = local_texts[i % len(local_texts)]
    t0 = time.perf_counter()
    r = http_json("POST", BASE + "/fastloop", {"op": "submit", "text": txt})
    t2_http.append((time.perf_counter() - t0) * 1000.0)
    assert r.get("ok") and r.get("mode") == "local", f"T2 unexpected: {r}"
    t2_c2a.append(r["cmd_to_action_ms"])
    t2_board.append(r["board_ms"])
results["T2_local_via_http_idle"] = {
    "http_rtt_ms": summarize(t2_http),
    "cmd_to_action_ms": summarize(t2_c2a),
    "board_ms": summarize(t2_board),
}
print("[T2] local idle http_rtt median:", results["T2_local_via_http_idle"]["http_rtt_ms"]["median"], flush=True)


def run_vlm_phase(name, duration_s):
    with fl._lock:
        fl.hist = []
        c0 = fl.cycles
        s0 = fl.clicks_suppressed
        e0 = fl.errors
        d0 = fl.dropped_stale
    with writes_lock:
        w0 = len(writes)
    http_json("POST", BASE + "/fastloop", {
        "op": "start", "goal": GOAL, "policy": POLICY, "goal_locked": True,
        "dry_run": False, "keep_alive": True, "interval_ms": 150, "image_max_side": 640,
        "max_tokens": 48, "think": False, "temperature": 0.1, "basalt_url": "http://127.0.0.1:8081",
    })
    t_start = time.monotonic()
    time.sleep(duration_s)
    t_end = time.monotonic()
    st = http_json("GET", BASE + "/fastloop")
    http_json("POST", BASE + "/fastloop", {"op": "config", "keep_alive": False})
    with fl._lock:
        snap = list(fl.hist)
    with writes_lock:
        w1 = len(writes)
    dt = t_end - t_start
    decs = [h["decision_ms"] for h in snap]
    exs = [h["exec_ms"] for h in snap if not h.get("suppressed") and h.get("exec_ms")]
    tots = [h["total_ms"] for h in snap]
    ttfts = [h["ttft_ms"] for h in snap if h.get("ttft_ms")]
    out = {
        "window_s": round(dt, 2),
        "cycles_delta": len(snap),  # hist cleared per phase; start() may reset fl.cycles
        "cycles_per_s": round(len(snap) / dt, 2),
        "hist_samples": len(snap),
        "board_writes_received": w1 - w0,
        "board_writes_per_s": round((w1 - w0) / dt, 2),
        "decision_ms": summarize(decs),
        "exec_ms_non_suppressed": summarize(exs),
        "total_ms": summarize(tots),
        "ttft_ms": summarize(ttfts),
        "pct_total_under_500ms": round(100.0 * sum(1 for x in tots if x < 500) / len(tots), 1) if tots else None,
        "pct_total_under_300ms": round(100.0 * sum(1 for x in tots if x < 300) / len(tots), 1) if tots else None,
        "n_zero_action_cycles": sum(1 for h in snap if h["n"] == 0),
        "cycles_with_actions": sum(1 for h in snap if h["n"] > 0),
        "clicks_suppressed_delta": st["clicks_suppressed"] - s0,
        "errors_delta": st["errors"] - e0,
        "last_error": st["last_error"],
        "dropped_stale_delta": st["dropped_stale"] - d0,
            }
    results[name] = out
    print(f"[{name}] cycles={out['cycles_delta']} hz={out['cycles_per_s']} "
          f"dec_med={out['decision_ms'].get('median')} tot_med={out['total_ms'].get('median')} "
          f"tot_p95={out['total_ms'].get('p95')} <500ms={out['pct_total_under_500ms']}% "
          f"supp={out['clicks_suppressed_delta']} err={out['errors_delta']}", flush=True)


# Warmup 5s so model resolution / stream path warm
http_json("POST", BASE + "/fastloop", {
    "op": "start", "goal": GOAL, "policy": POLICY, "goal_locked": True,
    "dry_run": False, "keep_alive": True, "interval_ms": 150, "image_max_side": 640,
    "max_tokens": 48, "think": False, "basalt_url": "http://127.0.0.1:8081",
})
time.sleep(6)
http_json("POST", BASE + "/fastloop", {"op": "stop"})
time.sleep(1.0)

# ---- T3: VLM full chain, 35B resident but idle ----
run_vlm_phase("T3_vlm_fullchain_35b_idle", 30.0)
time.sleep(1.5)

# ---- 35B background load generator ----
load_stop = threading.Event()
load_stats = {"requests_done": 0, "errors": 0, "completion_tokens": 0, "lat_ms": []}
load_lock = threading.Lock()
MODEL_35B = json.loads(urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=5).read())["data"][0]["id"]


def load_worker(wid):
    prompt = (f"[worker {wid}] 你是《云顶之弈》职业教练。请详细分析「艾希+露露」棱彩音乐盛典体系的运营节奏，"
              "包括1-5阶段升人口时机、装备合成优先级（羊刀、飓风、无尽、破防者）、D牌 economics、"
              "常见羁绊取舍与对位站位细节，给出可执行的分步骤建议。")
    while not load_stop.is_set():
        body = json.dumps({
            "model": MODEL_35B,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 220, "temperature": 0.7, "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=body,
                                     method="POST", headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=120).read())
            dt = (time.perf_counter() - t0) * 1000.0
            ct = int((r.get("usage") or {}).get("completion_tokens") or 0)
            with load_lock:
                load_stats["requests_done"] += 1
                load_stats["completion_tokens"] += ct
                load_stats["lat_ms"].append(dt)
        except Exception as e:
            with load_lock:
                load_stats["errors"] += 1


# GPU monitor thread
gpu_samples = []
gpu_stop = threading.Event()


def gpu_mon():
    import subprocess
    while not gpu_stop.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                text=True).strip()
            m, u, p = [float(x.strip()) for x in out.split(",")]
            gpu_samples.append((time.time(), m, u, p))
        except Exception:
            pass
        gpu_stop.wait(1.0)


gm_t = threading.Thread(target=gpu_mon, daemon=True)
gm_t.start()

for w in range(2):
    threading.Thread(target=load_worker, args=(w,), daemon=True).start()
print("[load] started 2 concurrent 35B clients", flush=True)
time.sleep(3)
ls_mark = (load_stats["requests_done"], load_stats["completion_tokens"], time.monotonic())

# ---- T4: VLM full chain under 35B heavy load ----
run_vlm_phase("T4_vlm_fullchain_35b_under_load", 35.0)
ls_now = (load_stats["requests_done"], load_stats["completion_tokens"], time.monotonic())
ldt = ls_now[2] - ls_mark[2]
results["T4_35b_load_generator"] = {
    "concurrency": 2,
    "max_tokens": 220,
    "requests_completed_in_t4": ls_now[0] - ls_mark[0],
    "completion_tokens_in_t4": ls_now[1] - ls_mark[1],
    "completion_tok_per_s": round((ls_now[1] - ls_mark[1]) / ldt, 1),
    "req_latency_ms": summarize(list(load_stats["lat_ms"])),
    "errors": load_stats["errors"],
}

# ---- T5: control plane + local/semantic interrupts while VLM + 35B load running ----
t5 = {}
get_lats = []
for _ in range(80):
    t0 = time.perf_counter()
    http_json("GET", BASE + "/fastloop")
    get_lats.append((time.perf_counter() - t0) * 1000.0)
t5["GET_status_http_ms"] = summarize(get_lats)

cfg_lats = []
for i in range(20):
    t0 = time.perf_counter()
    http_json("POST", BASE + "/fastloop", {"op": "config", "interval_ms": 150 + (i % 2)})
    cfg_lats.append((time.perf_counter() - t0) * 1000.0)
http_json("POST", BASE + "/fastloop", {"op": "config", "interval_ms": 150})
t5["POST_config_http_ms"] = summarize(cfg_lats)

loc_lats, loc_c2a = [], []
for i in range(40):
    t0 = time.perf_counter()
    r = http_json("POST", BASE + "/fastloop", {"op": "submit", "text": local_texts[i % 3]})
    loc_lats.append((time.perf_counter() - t0) * 1000.0)
    if r.get("cmd_to_action_ms") is not None:
        loc_c2a.append(r["cmd_to_action_ms"])
    time.sleep(0.35)
t5["local_submit_during_loop_http_ms"] = summarize(loc_lats)
t5["local_submit_during_loop_cmd_to_action_ms"] = summarize(loc_c2a)

sem_rtts, dropped0, sem0 = [], fl.dropped_stale, len(fl.semantic_hist)
for txt in ["先看看商店有没有艾希", "优先收掉棋盘左边的球", "如果人口够就F买一次经验"] * 4:
    t0 = time.perf_counter()
    r = http_json("POST", BASE + "/fastloop", {"op": "submit", "text": txt})
    sem_rtts.append((time.perf_counter() - t0) * 1000.0)
    assert r.get("mode") == "vlm-async", f"semantic submit returned {r}"
    time.sleep(1.5)
t5["semantic_submit_ack_http_ms"] = summarize(sem_rtts)
with fl._lock:
    sem_new = fl.semantic_hist[sem0:]
t5["semantic_submit_to_dispatch_ms"] = summarize(sem_new)
t5["dropped_stale_during_semantic_submits"] = fl.dropped_stale - dropped0

estop_lats = []
for _ in range(10):
    t0 = time.perf_counter()
    r = http_json("POST", BASE + "/fastloop", {"op": "estop"})
    estop_lats.append((time.perf_counter() - t0) * 1000.0)
    assert r.get("ok")
    time.sleep(1.0)
t5["estop_http_ms"] = summarize(estop_lats)

# ---- T6: stop cleanly and verify zero post-stop writes ----
with writes_lock:
    w_before_stop = len(writes)
t0 = time.perf_counter()
r_stop = http_json("POST", BASE + "/fastloop", {"op": "stop"})
stop_ms = (time.perf_counter() - t0) * 1000.0
with writes_lock:
    w_at_stop_return = len(writes)
time.sleep(1.5)
with writes_lock:
    w_after_1_5s = len(writes)
t5["stop_http_ms"] = round(stop_ms, 1)
t5["writes_after_stop_return_1_5s"] = w_after_1_5s - w_at_stop_return
results["T5_T6_control_and_interrupt_under_load"] = t5

# stop load & gpu monitor
load_stop.set()
gpu_stop.set()
time.sleep(2)
results["gpu_during_load"] = {
    "max_mem_used_mib": max(int(g[1]) for g in gpu_samples) if gpu_samples else None,
    "max_gpu_util_pct": max(int(g[2]) for g in gpu_samples) if gpu_samples else None,
    "mean_gpu_util_pct": round(statistics.mean(g[2] for g in gpu_samples), 1) if gpu_samples else None,
    "max_power_w": max(g[3] for g in gpu_samples) if gpu_samples else None,
}
results["safety"] = {
    "local_inject_attempts": len(local_inject_attempts),
    "cursor_end": get_cursor(),
    "cursor_delta": [results["cursor_start"][0] - get_cursor()[0], results["cursor_start"][1] - get_cursor()[1]],
}
results["meta"]["total_board_writes_recorded"] = len(writes)

with open(os.path.join(OUT_DIR, "_bench_fullchain_result.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

console_srv.shutdown()
try:
    perc.stop()
except Exception:
    pass
print(json.dumps(results["safety"], ensure_ascii=False), flush=True)
print("SAVED _bench_fullchain_result.json", flush=True)
