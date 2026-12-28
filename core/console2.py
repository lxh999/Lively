"""console2.py - Lively's browser console: dialogue + live timeline.

This is the user-facing window: type a message (or speak via the ASR path), see the
model's thinking and reply, and watch the shared timeline / branch activity live.

  * GET  /            -> the console page
  * GET  /events      -> {dialogue, events, fps, status} snapshot (polled each second)
  * POST /talk        -> a typed message -> Orchestrator.note_text() (highest priority USER)
  * POST /voicechat   -> toggle the always-on voice call (MicListener + ASR + TTS)

The chat pane shows ONLY user directives (user_speech) and the model's replies to them
(reply + reasoning_content). Automatic patrol thoughts, actions and driver receipts stay
on the shared timeline on the right - they never clutter the conversation pane.
"""

from __future__ import annotations

import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

PORT = 5003

_PAGE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lively 对话控制台</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#c9d1d9; --muted:#8b949e;
          --blue:#58a6ff; --green:#3fb950; --orange:#d29922; --red:#f85149; --purple:#bc8cff; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font:14px/1.55 -apple-system,"Segoe UI",Roboto,sans-serif; height:100vh; display:flex; flex-direction:column; }
  header { padding:10px 18px; background:var(--panel); border-bottom:1px solid var(--border);
           display:flex; align-items:center; gap:16px; }
  header h1 { font-size:16px; font-weight:600; }
  .stat { font-size:12px; color:var(--muted); }
  .stat b { color:var(--text); }
  .wrap { display:grid; grid-template-columns:1fr 360px; gap:14px; padding:14px 18px; flex:1; min-height:0; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:8px; display:flex; flex-direction:column; min-height:0; overflow:hidden; }
  .panel h2 { font-size:12px; padding:9px 14px; border-bottom:1px solid var(--border);
              color:var(--muted); text-transform:uppercase; letter-spacing:.5px; flex-shrink:0; }
  #chat { flex:1; overflow-y:auto; padding:12px 14px; }
  .msg { margin-bottom:12px; }
  .msg .who { font-size:11px; color:var(--muted); margin-bottom:3px; }
  .msg .bubble { padding:8px 12px; border-radius:8px; max-width:88%; white-space:pre-wrap; word-break:break-word; font-size:13px; }
  .msg.user { text-align:right; }
  .msg.user .bubble { display:inline-block; background:#1f6feb; color:#fff; text-align:left; }
  .msg.model .bubble { background:#21262d; border:1px solid var(--border); }
  .msg.think .bubble { background:rgba(188,140,255,.08); border:1px solid rgba(188,140,255,.25); color:#d2b8ff; font-size:12px; }
  #timeline { flex:1; overflow-y:auto; padding:8px 0; }
  .ev { padding:5px 12px; border-bottom:1px solid rgba(48,54,61,.4); display:flex; gap:8px; align-items:baseline; font-size:11px; }
  .ev .t { color:var(--muted); min-width:62px; font-variant-numeric:tabular-nums; }
  .ev .kind { font-weight:600; min-width:82px; padding:0 5px; border-radius:3px; }
  .ev .data { color:var(--text); word-break:break-all; }
  .k-screen { background:rgba(88,166,255,.15); color:var(--blue); }
  .k-thought { background:rgba(188,140,255,.15); color:var(--purple); }
  .k-action { background:rgba(210,153,34,.15); color:var(--orange); }
  .k-action_result { background:rgba(63,185,80,.15); color:var(--green); }
  .k-reply { background:rgba(63,185,80,.15); color:var(--green); }
  .k-user_speech { background:rgba(248,81,73,.15); color:var(--red); }
  .k-task_state { background:rgba(210,153,34,.15); color:var(--orange); }
  .k-agent_step { background:rgba(88,166,255,.15); color:var(--blue); }
  .k-agent_result { background:rgba(63,185,80,.15); color:var(--green); }
  .k-note, .k-summary, .k-audio { background:rgba(139,148,158,.15); color:var(--muted); }
  .side { padding:10px 14px; border-top:1px solid var(--border); font-size:11px; color:var(--muted); flex-shrink:0; }
  .dot { display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:5px; }
  .dot.on { background:var(--green); } .dot.off { background:var(--red); } .dot.busy { background:var(--orange); }
  .composer { padding:10px 18px; background:var(--panel); border-top:1px solid var(--border); display:flex; gap:8px; }
  #input { flex:1; background:#0d1117; border:1px solid var(--border); border-radius:6px; color:var(--text);
           padding:9px 12px; font:14px inherit; outline:none; }
  #input:focus { border-color:var(--blue); }
  button { background:#21262d; border:1px solid var(--border); color:var(--text); padding:8px 16px;
           border-radius:6px; cursor:pointer; font-size:13px; }
  button:hover { border-color:var(--blue); }
  button.primary { background:#1f6feb; border-color:#1f6feb; color:#fff; }
  button.voice { background:#1f6feb; border-color:#1f6feb; color:#fff; font-weight:600; }
  button.voice.on { background:#7d3a3a; border-color:#f85149; }
  .quick { display:flex; gap:6px; }
  .quick button { padding:5px 9px; font-size:11px; }
</style>
</head>
<body>
<header>
  <h1>Lively 对话控制台</h1>
  <span class="stat">采集 <b id="fps">-</b> fps</span>
  <span class="stat">事件 <b id="evcount">0</b></span>
  <span class="stat" id="branchStat">-</span>
  <span class="stat" id="voiceStat">语聊：未开启</span>
  <div class="quick" style="margin-left:auto">
    <button id="vbtn" class="voice" onclick="toggleVoice()">语聊</button>
    <button onclick="quick('暂停')">暂停</button>
    <button onclick="quick('继续')">继续</button>
    <button onclick="quick('现在在做什么？')">状态</button>
  </div>
</header>
<div class="wrap">
  <div class="panel">
    <h2>对话（指令与回复）</h2>
    <div id="chat"></div>
    <div class="side" id="sideStat">-</div>
  </div>
  <div class="panel">
    <h2>共享时间轴（实时）</h2>
    <div id="timeline"></div>
  </div>
</div>
<div class="composer">
  <input id="input" placeholder="给模型发消息或下指令，回车发送…" autocomplete="off">
  <button class="primary" onclick="send()">发送</button>
</div>
<script>
let lastCount = 0;

function fmt(d) {
  if (typeof d === 'string') return d;
  let s = JSON.stringify(d);
  return s.length > 110 ? s.slice(0, 107) + '...' : s;
}
function addMsg(cls, who, text) {
  const box = document.getElementById('chat');
  const div = document.createElement('div');
  div.className = 'msg ' + cls;
  const w = document.createElement('div'); w.className = 'who'; w.textContent = who;
  const b = document.createElement('div'); b.className = 'bubble'; b.textContent = text;
  div.appendChild(w); div.appendChild(b); box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}
function renderChat(events) {
  // Only user directives and the model's replies belong in the chat pane.
  // Patrol thoughts / actions / receipts stay on the shared timeline (right pane).
  const box = document.getElementById('chat');
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
  box.innerHTML = '';
  for (const e of events) {
    const d = e.data || {};
    if (e.kind === 'user_speech') addMsg('user', '我 · ' + (d.source === 'console' ? '文字' : '语音'), d.text || '');
    else if (e.kind === 'reply') {
      if (d.reasoning) addMsg('think', '模型思考', d.reasoning);
      addMsg('model', 'Lively', d.text || '');
    }
    else if (e.kind === 'task_state') {
      addMsg('think', '任务状态', d.active ? ('任务开始：' + (d.task || '')) : '任务已停止');
    }
  }
  if (atBottom) box.scrollTop = box.scrollHeight;
}
function renderTimeline(events) {
  const box = document.getElementById('timeline');
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  box.innerHTML = '';
  for (const e of events.slice(-150)) {
    const div = document.createElement('div'); div.className = 'ev';
    const t = document.createElement('span'); t.className = 't'; t.textContent = e.t.toFixed(1);
    const k = document.createElement('span'); k.className = 'kind k-' + e.kind; k.textContent = e.kind;
    const d = document.createElement('span'); d.className = 'data'; d.textContent = fmt(e.data);
    div.appendChild(t); div.appendChild(k); div.appendChild(d); box.appendChild(div);
  }
  if (atBottom || events.length !== lastCount) box.scrollTop = box.scrollHeight;
  lastCount = events.length;
  document.getElementById('evcount').textContent = events.length;
}
async function load() {
  try {
    const r = await fetch('/events');
    const d = await r.json();
    const evs = d.events || [];
    renderChat(evs);
    renderTimeline(evs);
    const s = d.status || {};
    document.getElementById('fps').textContent = s.perception ? s.perception.fps : '-';
    const b = s.branches || {};
    const bs = (x) => x ? (x.busy ? '忙' : '闲') : '-';
    document.getElementById('branchStat').textContent =
      '对话1 ' + bs(b.chat1) + ' · 对话2 ' + bs(b.chat2) +
      ' · 协调 ' + bs(b.coord) +
      ' · 工人1 ' + bs(b.worker1) + ' · 工人2 ' + bs(b.worker2) + ' · 工人3 ' + bs(b.worker3);
    document.getElementById('sideStat').innerHTML =
      '<span class="dot ' + (s.tft && s.tft.running ? 'on' : 'off') + '"></span>云顶驱动 ' +
      (s.tft && s.tft.running ? '运行中' : '未运行') +
      ' &nbsp;·&nbsp; 画面变化 ' + (d.last_change != null ? d.last_change + 's 前' : '-');
    const v = s.voicechat || {};
    const vb = document.getElementById('vbtn');
    vb.textContent = (v.active || v.status === 'starting') ? '结束语聊' : '语聊';
    vb.className = (v.active || v.status === 'starting') ? 'voice on' : 'voice';
    const sv = v.services || {};
    document.getElementById('voiceStat').textContent =
      v.status === 'active'
        ? ('通话中 · 电平 ' + (v.energy != null ? v.energy : 0) +
           '（峰 ' + (v.energy_peak || 0) + ' / 门 ' + (v.energy_gate || 0) + '）' +
           (v.mic_alive === false ? ' · 麦克风线程已停' : '') +
           (v.no_signal ? ' · ⚠ 麦克风无信号' : '') +
           (v.muted ? ' · 播报静音中' : ''))
        : v.status === 'starting' ? '语音服务启动中…'
        : v.status === 'error' ? '语聊错误：' + (v.error || '').slice(0, 40)
        : '语聊：未开启（ASR ' + (sv.asr ? '就绪' : '未启') + ' / TTS ' + (sv.tts ? '就绪' : '未启') + '）';
  } catch (e) { console.error(e); }
}
let voiceBusy = false;
async function toggleVoice() {
  if (voiceBusy) return;
  voiceBusy = true;
  try { await fetch('/voicechat', {method:'POST'}); await load(); }
  finally { voiceBusy = false; }
}
async function send() {
  const i = document.getElementById('input');
  const t = i.value.trim();
  if (!t) return;
  i.value = '';
  await fetch('/talk', {method:'POST', body:t});
  load();
}
function quick(t) { document.getElementById('input').value = t; send(); }
document.getElementById('input').addEventListener('keydown', e => { if (e.key === 'Enter') send(); });
load();
setInterval(load, 900);
</script>
</body>
</html>
"""


class ConsoleState:
    """Reads the live system state for the console (called from the HTTP handler thread)."""

    def __init__(self, app) -> None:
        self._app = app

    def snapshot(self) -> dict:
        app = self._app
        timeline = app.timeline if hasattr(app, "timeline") else app.tl
        orch = app.orch if hasattr(app, "orch") else app
        perception = getattr(app, "perception", None)
        events = timeline.all()
        fps = perception.stats.get("fps", 0.0) if perception is not None else None
        last_change = None
        if perception is not None:
            lc = perception.stats.get("last_change_ts", 0.0)
            if lc:
                last_change = round(time.monotonic() - lc, 1)
        branches = {name: {"busy": b.busy, "turns": b.turns}
                    for name, b in orch.router.branches.items()}
        tft = {"running": False}
        try:
            import executor_tft as ET
            tft["running"] = ET.TFTExecutor().available()
        except Exception:
            pass
        # Keep every user directive + reply so patrol/heartbeat events can never push
        # the conversation out of the console view; cap automatic events separately.
        # Task-mode switches (task_state) are important state changes - keep them too.
        dialogue = [e for e in events if e.kind in ("user_speech", "reply", "task_state")]
        auto = [e for e in events
                if e.kind not in ("user_speech", "reply", "screen", "task_state")][-300:]
        recent_screen = [e for e in events if e.kind == "screen"][-60:]
        shown = sorted(dialogue + auto + recent_screen, key=lambda e: e.seq)
        return {
            "events": [{"t": e.t, "kind": e.kind, "data": e.data, "seq": e.seq} for e in shown],
            "now_mono": time.monotonic(),
            "fps": fps,
            "last_change": last_change,
            "status": {
                "perception": {"running": perception is not None, "fps": fps,
                               "frames": perception.stats.get("frames", 0) if perception is not None else 0},
                "trigger": {"threshold": 0.25, "heartbeat": 3.0},
                "branches": branches,
                "tft": tft,
                "voicechat": app.voice_chat.snapshot() if hasattr(app, "voice_chat") else {},
            },
        }


class Handler(BaseHTTPRequestHandler):
    state: ConsoleState = None
    app = None  # for POST /talk

    def log_message(self, *args):
        pass

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/" or path == "/index.html":
            body = _PAGE.encode("utf-8")
            self._reply(200, body, "text/html; charset=utf-8")
        elif path == "/events":
            body = json.dumps(self.state.snapshot(), ensure_ascii=False).encode("utf-8")
            self._reply(200, body, "application/json; charset=utf-8")
        elif path == "/health":
            # minimal liveness probe (the DSH timeline plugin proxies it)
            body = json.dumps({"status": "ok", "service": "lively"}).encode("utf-8")
            self._reply(200, body, "application/json; charset=utf-8")
        elif path == "/frame":
            # Live 30fps perception frame as full-resolution JPEG for DSH's lively_see tool.
            vision = getattr(self.app, "vision", None)
            frame = vision.jpeg_bytes(quality=82) if vision is not None else None
            if frame is None:
                self._reply(503, b'{"ok":false,"why":"no fresh frame available"}', "application/json")
            else:
                data, (w, h), age_ms = frame
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("X-Screen-Width", str(w))
                self.send_header("X-Screen-Height", str(h))
                self.send_header("X-Frame-Age-Ms", str(age_ms))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        elif path == "/fastloop":
            fl = self._fastloop(create=False)
            st = fl.status() if fl is not None else {"running": False, "note": "not started"}
            self._reply(200, json.dumps(st, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        else:
            self._reply(404, b"not found", "text/plain")

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/talk":
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n).decode("utf-8", "replace").strip()
            text, source, branch = raw, "console", ""
            # The browser sends plain text; also accept {"text": ..., "source": ..., "branch": ...} JSON so
            # programmatic callers (and voice relays) cannot double-encode the utterance. A "branch" field is the DSH bridge's delegate path: the task goes straight to that specialist worker instead of through the chat brain.
            if raw.startswith("{"):
                try:
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                        text = obj["text"].strip()
                        source = obj.get("source") or "console"
                        branch = str(obj.get("branch") or "").strip().lower()
                except Exception:
                    pass
            if text and self.app is not None:
                orch = self.app.orch if hasattr(self.app, "orch") else self.app
                orch.note_text(text, source=source, branch=branch)
            # echo only the branch that actually took effect (invalid values are dropped)
            eff_branch = branch if branch in ("worker1", "worker2", "worker3") else None
            body = json.dumps({"ok": True, "branch": eff_branch, "task": text[:160]}, ensure_ascii=False).encode("utf-8")
            self._reply(200, body, "application/json; charset=utf-8")
        elif path == "/voicechat":
            vc = getattr(self.app, "voice_chat", None) if self.app else None
            body = json.dumps(vc.toggle() if vc else {"status": "unavailable"}).encode("utf-8")
            self._reply(200, body, "application/json; charset=utf-8")
        elif path == "/broadcast":
            # Toggle (or set) the TTS broadcast switch. Body {"on": true|false} sets it; empty body toggles.
            vc = getattr(self.app, "voice_chat", None) if self.app else None
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n).decode("utf-8", "replace").strip() if n else ""
            on = None
            if raw.startswith("{"):
                try:
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and "on" in obj:
                        on = bool(obj["on"])
                except Exception:
                    pass
            if vc is None:
                body = json.dumps({"status": "unavailable"}).encode("utf-8")
            elif on is None:
                body = json.dumps(vc.toggle_broadcast()).encode("utf-8")
            else:
                body = json.dumps(vc.set_broadcast(on)).encode("utf-8")
            self._reply(200, body, "application/json; charset=utf-8")
        elif path == "/act":
            # Direct fast-path for the DSH brain: run a batch of desktop/board actions right
            # now without delegating to a worker LLM loop (game decisions are time-sensitive).
            t0 = time.monotonic()
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n).decode("utf-8", "replace").strip() if n else ""
            try:
                obj = json.loads(raw) if raw else {}
            except Exception as e:
                self._reply(400, json.dumps({"ok": False, "why": f"bad JSON: {e}"}).encode("utf-8"), "application/json; charset=utf-8")
                return
            if not isinstance(obj, dict):
                self._reply(400, json.dumps({"ok": False, "why": "body must be a JSON object"}).encode("utf-8"), "application/json; charset=utf-8")
                return
            actions = obj.get("actions")
            if actions is None:
                # single action shorthand: {"action":"click","args":{...}} or {"op":"click","x":..,"y":..}
                if "action" in obj or "op" in obj:
                    actions = [obj]
                else:
                    self._reply(400, json.dumps({"ok": False, "why": "provide actions:[...] or action/op"}).encode("utf-8"), "application/json; charset=utf-8")
                    return
            if not isinstance(actions, list) or not actions:
                self._reply(400, json.dumps({"ok": False, "why": "actions must be a non-empty list"}).encode("utf-8"), "application/json; charset=utf-8")
                return
            dex = getattr(self.app, "desktop_executor", None)
            if dex is None:
                import executor_desktop as _ed
                dex = _ed.DesktopExecutor()
            norm = []
            for a in actions[:30]:
                if not isinstance(a, dict):
                    norm.append(None)
                    continue
                if "action" not in a and "op" in a:
                    rest = {k: v for k, v in a.items() if k != "op"}
                    a = {"action": a["op"], "args": rest.get("args") if isinstance(rest.get("args"), dict) else rest}
                elif "args" not in a:
                    a = {"action": a.get("action"), "args": {k: v for k, v in a.items() if k != "action"}}
                a = dict(a)
                a["action"] = str(a.get("action") or "").strip().lower()
                norm.append(a)
            # 2026-12-27: board batch path — one tft_cmd.txt write for the whole batch instead of
            # N writes + N×2.9MB log downloads (~660 ms/click -> ~120 ms marginal per click on board).
            # Pass {"verify": true} in the body to re-enable per-batch log verification.
            verify = bool(obj.get("verify", False))
            results = []
            try:
                import executor_desktop as _edmod
                bb = _edmod.board_batch([a for a in norm if a is not None], verify=verify)
                bres = list(bb["results"])
            except Exception:
                bres = []
            bi = 0
            for a in norm:
                if a is None:
                    results.append({"ok": False, "why": "action item must be an object"})
                    continue
                r = bres[bi] if bi < len(bres) else None
                bi += 1
                if r is not None and r.get("ok"):
                    name = a["action"]
                    results.append({"action": name, **r, "why": r.get("why") or ("板子批量执行" if name not in ("pause", "delay", "wait") else "停顿已并入板子批次（≤0.5s）")})
                    continue
                # fallback: classic single-action path (handles non-board actions and board failures)
                try:
                    if a["action"] in ("pause", "delay", "wait"):
                        args = a.get("args") or {}
                        secs = float(args.get("secs", args.get("ms", 500) / 1000.0 if "ms" in args else 0.5))
                        secs = min(0.5, max(0.0, secs))
                        time.sleep(secs)
                        results.append({"action": a["action"], "ok": True, "why": f"已停顿 {secs:.2f}s（上限0.5s）"})
                    else:
                        r2 = dex(a)
                        results.append({k: v for k, v in r2.items() if k != "image"})
                except Exception as e:
                    results.append({"action": a.get("action"), "ok": False, "why": f"{type(e).__name__}: {e}"})
            all_ok = all(r.get("ok") for r in results)
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
            # record a compact summary on the shared timeline so lively_timeline reflects it
            try:
                tl = getattr(self.app, "tl", None)
                if tl is not None:
                    brief = "; ".join(f"{r.get('action','?')}:{'ok' if r.get('ok') else 'FAIL'}" for r in results)
                    tl.append("action_result", {"ok": all_ok, "why": f"dsh-brain 直连执行 {len(results)} 步 [{brief}]（{elapsed_ms}ms）", "worker": "dsh-brain"})
            except Exception:
                pass
            body = json.dumps({"ok": all_ok, "count": len(results), "elapsed_ms": elapsed_ms, "results": results}, ensure_ascii=False).encode("utf-8")
            self._reply(200, body, "application/json; charset=utf-8")
        elif path == "/fastloop":
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n).decode("utf-8", "replace").strip() if n else "{}"
            try:
                kw = json.loads(raw) if raw else {}
            except Exception as e:
                self._reply(400, json.dumps({"ok": False, "why": f"bad JSON: {e}"}).encode("utf-8"), "application/json; charset=utf-8")
                return
            if not isinstance(kw, dict):
                kw = {}
            op = str(kw.pop("op", "start")).lower()
            fl = self._fastloop(create=True)
            try:
                if op == "reflex_add":
                    out = fl.reflex_add(kw.get("rule") or kw)
                elif op == "reflex":
                    out = fl.reflex_set(kw.get("rules") or [], scope=kw.get("scope"), replace=bool(kw.get("replace", True)))
                elif op == "reflex_remove":
                    out = fl.roi_reflex.remove_rule(str(kw.get("name") or "")) if getattr(fl, "roi_reflex", None) is not None else {"ok": False}
                elif op == "reflex_clear":
                    out = fl.roi_reflex.clear() if getattr(fl, "roi_reflex", None) is not None else {"ok": True}
                elif op == "stop":
                    out = fl.stop()
                elif op in ("say", "submit"):
                    out = fl.submit(str(kw.get("text") or kw.get("goal") or ""))
                elif op == "estop":
                    out = fl.estop()
                elif op == "config":
                    out = fl.config(**kw)
                else:
                    out = fl.start(**kw)
            except Exception as e:
                out = {"ok": False, "why": f"{type(e).__name__}: {e}"}
            self._reply(200, json.dumps(out, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        else:
            self._reply(404, b"not found", "text/plain")

    def _fastloop(self, create: bool):
        app = self.app
        fl = getattr(app, "fast_loop", None)
        if fl is None and create:
            import fast_loop as _flmod
            fl = _flmod.FastLoop(app)
            app.fast_loop = fl
        return fl

    def _reply(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(app, *, open_browser: bool = True, port: int = PORT) -> ThreadingHTTPServer:
    """Start the console server in a daemon thread. Returns the server.

    `port` defaults to the shared console port (5003); tests pass an isolated port so a
    running Lively instance cannot answer their requests instead.
    """
    Handler.state = ConsoleState(app)
    Handler.app = app
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True, name="lively-console")
    t.start()
    url = f"http://127.0.0.1:{port}"
    print(f"[lively-console] {url}", flush=True)
    if open_browser:
        # ShellExecute can block on Windows; never delay the running system for it.
        threading.Thread(target=lambda: _safe_open(url), daemon=True).start()
    return srv


def _safe_open(url: str) -> None:
    try:
        webbrowser.open(url)
    except Exception:
        pass