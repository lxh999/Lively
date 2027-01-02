# -*- coding: utf-8 -*-
"""Phase 5 真实验收（dry_run:false）：4B :8081 + 安全验收画面（非对局），策略仅 M/N。

每个 (image_max_side, max_tokens) 档：stop → start(dry_run:false, interval_ms=50, max_actions=1)
→ 运行到稳态 60s（t>=75s）→ 取 /fastloop 快照 → 写 JSON。监控线程每 ~1s 读一次 last_actions，
若发现非 move 动作立即 estop+stop 并记账（安全闸）。
"""
import json, os, time, threading, urllib.request

BASE = "http://127.0.0.1:5003"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "phase5_real_20270102")
os.makedirs(OUT, exist_ok=True)
GOAL = "当前画面是安全验收页（不是游戏，也没有可操作控件）。每轮只输出一个动作：M 0.50 0.45 （仅移动鼠标到画面正中），或输出 N。禁止输出 C、R、K、T 任何点击/按键/拖拽动作。"
POLICY = "只输出 M 0.50 0.45 或 N；绝不点击、不按键。"
CONFIGS = [(448, 28), (448, 32), (448, 48), (512, 28), (512, 32), (512, 48)]
STEADY_S = 75.0


def _post(path, obj, timeout=8):
    req = urllib.request.Request(BASE + path, data=json.dumps(obj).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _get(path, timeout=5):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _board_state():
    try:
        with urllib.request.urlopen("http://192.168.1.152:8080/api/algorithm/script?filename=tft_state.txt", timeout=5) as r:
            j = json.loads(r.read().decode("utf-8", "replace"))
        return json.loads(j.get("content") or "{}")
    except Exception as e:
        return {"err": str(e)}


def run_config(side, toks):
    _post("/fastloop", {"op": "stop"})
    time.sleep(0.6)
    bs0 = _board_state()
    t0 = time.time()
    _post("/fastloop", {"op": "start", "goal": GOAL, "policy": POLICY, "interval_ms": 50, "dry_run": False,
                        "think": False, "max_tokens": toks, "image_max_side": side, "max_actions": 1,
                        "deadline_ms": 500, "keep_alive": True, "temperature": 0.1,
                        "basalt_url": "http://127.0.0.1:8081"})
    samples = []
    alarm = {"hit": None}
    stop_flag = [False]

    def mon():
        while not stop_flag[0]:
            time.sleep(0.8)
            try:
                s = _get("/fastloop")
            except Exception:
                continue
            la = s.get("last_actions") or []
            if la:
                samples.append(la)
                bad = [a for a in la if str(a.get("action")) not in ("move", "none")]
                if bad and alarm["hit"] is None:
                    alarm["hit"] = {"t": round(time.time() - t0, 2), "bad": bad, "status": s.get("cycles")}
                    try:
                        _post("/fastloop", {"op": "estop"})
                        _post("/fastloop", {"op": "stop"})
                    except Exception:
                        pass

    th = threading.Thread(target=mon, daemon=True)
    th.start()
    snaps = []
    while time.time() - t0 < STEADY_S:
        time.sleep(10)
        try:
            snaps.append({"t": round(time.time() - t0, 1), **_brief(_get("/fastloop"))})
        except Exception:
            pass
    try:
        final = _get("/fastloop")
    except Exception as e:
        final = {"err": str(e)}
    stop_flag[0] = True
    _post("/fastloop", {"op": "stop"})
    time.sleep(0.3)
    bs1 = _board_state()
    hist = final.get("hist") or []
    valid = [h for h in hist if not h.get("timeout")]
    timeout_hist = [h for h in hist if h.get("timeout")]
    moves = sum(1 for s_ in samples for a in s_ if str(a.get("action")) == "move")
    nonmove = sum(1 for s_ in samples for a in s_ if str(a.get("action")) not in ("move", "none"))
    rec = {
        "image_max_side": side, "max_tokens": toks,
        "status_final": {k: final.get(k) for k in (
            "running", "dry_run", "basalt_url", "image_max_side", "max_tokens", "interval_ms", "max_actions",
            "cycles_total", "completed_cycles_total", "timeouts_total", "cycles_per_min", "ops_per_min",
            "ops_total", "timeouts_per_min", "timeout_rate", "valid_cycles_in_window", "timeouts_in_window",
            "cycle_window_s", "valid_samples", "p50_total_ms", "p95_total_ms", "p99_total_ms",
            "total_ms", "decision_ms", "last_error", "errors", "dropped_stale", "clicks_suppressed",
            "last_actions", "driver_holds_mouse")},
        "steady_samples": snaps,
        "hist_rounds": len(hist), "hist_valid": len(valid), "hist_timeout": len(timeout_hist),
        "hist_valid_mean_total_ms": round(sum(h["total_ms"] for h in valid) / len(valid), 1) if valid else None,
        "hist_valid_mean_decision_ms": round(sum(h["decision_ms"] for h in valid) / len(valid), 1) if valid else None,
        "hist_valid_mean_exec_ms": round(sum(h.get("exec_ms", 0.0) for h in valid) / len(valid), 1) if valid else None,
        "hist_valid_mean_ttft_ms": round(sum(h["ttft_ms"] for h in valid if h.get("ttft_ms") is not None) /
                                         max(1, sum(1 for h in valid if h.get("ttft_ms") is not None)), 1) if valid else None,
        "hist_n_action_rounds": sum(1 for h in valid if h.get("n", 0) > 0),
        "hist_n_zero_rounds": sum(1 for h in valid if h.get("n", 0) == 0),
        "monitor_samples": len(samples), "monitor_move_actions": moves, "monitor_nonmove_actions": nonmove,
        "alarm": alarm["hit"],
        "board_cmds_done": [bs0.get("cmds_done"), bs1.get("cmds_done")],
        "board_cmd_errors": [bs0.get("cmd_errors"), bs1.get("cmd_errors")],
        "board_bridge_pid": [bs0.get("bridge_pid"), bs1.get("bridge_pid")],
        "elapsed_s": round(time.time() - t0, 1),
    }
    return rec


def _brief(s):
    return {k: s.get(k) for k in ("cycles_total", "cycles_per_min", "ops_per_min", "ops_total",
                                  "p50_total_ms", "p95_total_ms", "timeouts_total", "timeout_rate",
                                  "valid_cycles_in_window", "errors", "last_error", "last_actions")}


def main():
    results = []
    for side, toks in CONFIGS:
        rec = run_config(side, toks)
        results.append(rec)
        json.dump(results, open(os.path.join(OUT, "real_bench.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        sf = rec["status_final"]
        line = ("cfg side=%d toks=%d | cpm=%.1f opm=%.1f ops_total=%s p50=%s p95=%s p99=%s to=%s rate=%s "
                "valid=%s hist=%d(board %s->%s) alarm=%s" % (
                    side, toks, sf.get("cycles_per_min") or 0, sf.get("ops_per_min") or 0, sf.get("ops_total"),
                    sf.get("p50_total_ms"), sf.get("p95_total_ms"), sf.get("p99_total_ms"), sf.get("timeouts_total"),
                    sf.get("timeout_rate"), sf.get("valid_cycles_in_window"), rec["hist_rounds"],
                    rec["board_cmds_done"][0], rec["board_cmds_done"][1], rec["alarm"]))
        with open(os.path.join(OUT, "real_bench.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)
        if rec["alarm"]:
            break
    json.dump(results, open(os.path.join(OUT, "real_bench.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
