r"""Universal HID bridge (board side, runs as QHua algorithm script).

Game-agnostic mouse/keyboard injector. Keeps the original file protocol 100% compatible:
  * tft_cmd.txt : PC writes {"seq":N, "cursor":[cx,cy], "cmds":[...]} via
                  POST /api/algorithm/script/save; this loop polls at 20ms and injects
                  directly into /tmp/rawgadget_mouse_inject.sock (unix DGRAM).
  * tft_state.txt : folded stdin snapshots (throttled disk writes).
  * bridge_log.txt: buffered batch append (never blocks the inject path per-command).

Command types (all generic HID primitives):
  click {x,y,button,settle,hold}  move to physical px (x,y), settle (default 0.02s), press+release
  move {x,y}                      move to physical px (x,y)
  mouse_move {dx,dy}              relative move in physical px
  down/up {button}                button press/release without move
  click_here {count,interval,hold,button}  in-place clicks (default 1, interval>=0.01)
  drag {x1,y1,x2,y2,button,fast}  drag; fast=True uses ~0.27s profile instead of 1.65s
  key/keypress/press/key_down/key_up/up/down, type {text}
  wait {secs}                     capped at 0.5s
  repeat {count,interval,cmds}    replay a generic action chunk up to `count` times (capped)
"""
import json
import os
import socket
import sys
import threading
import time

SD = "/root/KtStudy/scripts/algorithm/"
CMD = SD + "tft_cmd.txt"
ST = SD + "tft_state.txt"
LOG = SD + "bridge_log.txt"
INJECT = "/tmp/rawgadget_mouse_inject.sock"

lock = threading.Lock()
state = {"snaps": 0, "last": None, "updated": 0.0, "cmds_done": 0, "cmd_errors": 0}
_log_lines = []
_log_lock = threading.Lock()


def log(msg):
    line = "%.3f %s\n" % (time.time(), msg)
    with _log_lock:
        _log_lines.append(line)
        if len(_log_lines) > 400:
            del _log_lines[:200]


def _flusher():
    while True:
        time.sleep(1.0)
        with _log_lock:
            if not _log_lines:
                continue
            batch, _log_lines[:] = list(_log_lines), []
        try:
            with open(LOG, "a", encoding="utf-8") as f:
                f.writelines(batch)
        except OSError:
            pass


def _trim_log():
    try:
        if os.path.getsize(LOG) > 3 * 1024 * 1024:
            with open(LOG, "w", encoding="utf-8") as f:
                f.write("%.3f [log rotated by bridge v2]\n" % time.time())
    except OSError:
        pass


def dump_state(force=False):
    now = time.time()
    with lock:
        last_w = state.get("_last_state_write", 0.0)
        if not force and now - last_w < 0.2:
            return
        state["_last_state_write"] = now
        snap = {k: v for k, v in state.items() if not k.startswith("_")}
    try:
        with open(ST, "w", encoding="utf-8") as f:
            json.dump(snap, f, ensure_ascii=False)
    except OSError:
        pass


def reader():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        with lock:
            state["snaps"] += 1
            try:
                state["last"] = json.loads(line)
            except Exception:
                state["last"] = {"raw": line[:200]}
            state["updated"] = time.time()
        dump_state()


class RuntimeLink:
    """unix-DGRAM client for descriptor_replay's inject socket.

    On the current PC display (2560x1440, 96 DPI = 100% scaling, mouse accel off),
    1 HID MOVE count == 1 physical pixel, so SCALE = 1.5 on this setup (measured: 1 HID count = 1.5 screen px). SCALE stays configurable
    per-process via set_scale() in case the display mode changes.
    """

    def __init__(self, scale=1.0):
        self.SCALE = float(scale)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.cursor = None
        self._lock = threading.Lock()

    def set_scale(self, scale):
        self.SCALE = float(scale)

    def _move_to(self, x, y):
        cur = self.cursor or [0, 0]
        dx = int(round((x - cur[0]) / self.SCALE))
        dy = int(round((y - cur[1]) / self.SCALE))
        if dx or dy:
            self._text("MOVE %d %d 0 0" % (dx, dy))
        # Track what was ACTUALLY emitted, never pretend we landed on [x, y].
        self.cursor = [cur[0] + dx * self.SCALE, cur[1] + dy * self.SCALE]
        return dx, dy

    def send(self, cmd, _depth=0):
        kind = cmd.get("type")
        with self._lock:
            return self._send_locked(cmd, kind, _depth)

    def _send_locked(self, cmd, kind, _depth):
        if kind == "mouse_move":
            dx, dy = cmd.get("dx", 0), cmd.get("dy", 0)
            if self.cursor is not None:
                self.cursor = [self.cursor[0] + dx, self.cursor[1] + dy]
            self._text("MOVE %d %d 0 0" % (int(dx), int(dy)))
            return "relmove(%d,%d)" % (int(dx), int(dy))

        elif kind == "click":
            x, y = cmd.get("x"), cmd.get("y")
            if self.cursor is None or x is None or y is None:
                return "ERR no cursor reference"
            dx, dy = self._move_to(x, y)
            self._wait(float(cmd.get("settle", 0.02)))
            btn = cmd.get("button", "left")
            self._text("BUTTON %s 1" % btn)
            self._wait(float(cmd.get("hold", 0.025)))
            self._text("BUTTON %s 0" % btn)
            return "click@(%d,%d)" % (int(x), int(y))

        elif kind == "click_here":
            btn = cmd.get("button", "left")
            n = max(1, min(100, int(cmd.get("count", 1))))
            interval = max(0.01, float(cmd.get("interval", 0.025)))
            hold = max(0.005, float(cmd.get("hold", 0.02)))
            for i in range(n):
                self._text("BUTTON %s 1" % btn)
                self._wait(hold)
                self._text("BUTTON %s 0" % btn)
                if i < n - 1:
                    self._wait(interval)
            return "click_here x%d btn=%s" % (n, btn)

        elif kind == "drag":
            x1, y1 = cmd.get("x1"), cmd.get("y1")
            x2, y2 = cmd.get("x2"), cmd.get("y2")
            if self.cursor is None or None in (x1, y1, x2, y2):
                return "ERR no cursor reference"
            btn = cmd.get("button", "left")
            fast = cmd.get("fast", True)
            self._move_to(x1, y1)
            self._wait(0.06 if fast else 0.45)
            self._text("BUTTON %s 1" % btn)
            self._wait(0.06 if fast else 0.30)
            steps = 6 if fast else 12
            step_dt = 0.015 if fast else 0.05
            for i in range(1, steps + 1):
                nx = x1 + (x2 - x1) * i / float(steps)
                ny = y1 + (y2 - y1) * i / float(steps)
                self._move_to(nx, ny)
                self._wait(step_dt)
            self._wait(0.06 if fast else 0.30)
            self._text("BUTTON %s 0" % btn)
            return "drag(%s,%s)->(%s,%s)" % (int(x1), int(y1), int(x2), int(y2))

        elif kind == "down":
            self._text("BUTTON %s 1" % cmd.get("button", "left"))
            return "down"
        elif kind == "up":
            self._text("BUTTON %s 0" % cmd.get("button", "left"))
            return "up"
        elif kind == "wait":
            secs = min(0.5, max(0.0, float(cmd.get("secs", 0.1))))
            self._wait(secs)
            return "wait"

        elif kind in ("key", "keypress", "press", "key_down", "keydown", "key_up", "keyup"):
            name = cmd.get("key") or cmd.get("name") or ""
            if not name:
                return "ERR key name empty"
            if kind in ("key", "keypress", "press"):
                self._text("KEY %s 1" % name)
                self._wait(0.025)
                self._text("KEY %s 0" % name)
                return "key %s" % name
            if kind in ("key_down", "keydown"):
                self._text("KEY %s 1" % name)
                return "key %s down" % name
            self._text("KEY %s 0" % name)
            return "key %s up" % name

        elif kind == "type":
            text = cmd.get("text") or ""
            for ch in text:
                self._text("KEY %s 1" % ch)
                self._wait(0.015)
                self._text("KEY %s 0" % ch)
                self._wait(0.015)
            return "type (%d chars)" % len(text)

        elif kind == "move":
            x, y = cmd.get("x"), cmd.get("y")
            if self.cursor is None or x is None or y is None:
                return "ERR no cursor reference"
            self._move_to(x, y)
            return "move@(%s,%s)" % (int(self.cursor[0]), int(self.cursor[1]))

        elif kind in ("curve_move", "curve"):
            x, y = cmd.get("x"), cmd.get("y")
            if self.cursor is None or x is None or y is None:
                return "ERR no cursor reference"
            cur = self.cursor
            dx = int(round((x - cur[0]) / self.SCALE))
            dy = int(round((y - cur[1]) / self.SCALE))
            segs = int(cmd.get("segments", 8))
            c1x, c1y = int(dx / 3), int(dy / 3)
            c2x, c2y = int(dx * 2 / 3), int(dy * 2 / 3)
            self.cursor = [cur[0] + dx * self.SCALE, cur[1] + dy * self.SCALE]
            self._text("CURVE_MOVE %d %d %d %d %d %d %d" % (dx, dy, segs, c1x, c1y, c2x, c2y))
            return "curve_move"

        elif kind == "repeat":
            if _depth >= 3:
                return "ERR repeat depth limit"
            n = max(1, min(100, int(cmd.get("count", 1))))
            sub = cmd.get("cmds") or []
            interval = max(0.0, min(0.5, float(cmd.get("interval", 0.02))))
            budget_end = time.time() + 8.0
            done = 0
            for i in range(n):
                if time.time() > budget_end:
                    break
                for c in sub:
                    self._send_locked(c, c.get("type"), _depth + 1)
                done += 1
                if i < n - 1 and interval > 0:
                    self._wait(interval)
            return "repeat x%d/%d (%d sub)" % (done, n, len(sub))

        return "ERR type %s" % kind

    def _text(self, msg):
        self.sock.sendto(msg.encode("utf-8"), INJECT)

    def _wait(self, secs):
        if secs > 0:
            time.sleep(secs)


def _handle_doc(link, doc):
    if doc.get("scale"):
        link.set_scale(float(doc["scale"]))
    if doc.get("cursor") and len(doc["cursor"]) == 2:
        link.cursor = [float(doc["cursor"][0]), float(doc["cursor"][1])]
    done = 0
    errs = 0
    for c in doc.get("cmds", []):
        try:
            resp = link.send(c)
            if str(resp).startswith("ERR"):
                errs += 1
            done += 1
        except Exception as e:
            errs += 1
            log("cmd err %s" % str(e)[:80])
    with lock:
        state["cmds_done"] += done
        state["cmd_errors"] += errs
    dump_state()


def cmd_loop():
    link = RuntimeLink(scale=1.5)
    try:
        with open(CMD, encoding="utf-8") as f:
            seen_raw = f.read()
    except OSError:
        seen_raw = None
    last_seq = None
    log("bridge v2 alive (SCALE=%.2f, poll=20ms)" % link.SCALE)
    while True:
        time.sleep(0.02)
        try:
            with open(CMD, encoding="utf-8") as f:
                raw = f.read()
        except OSError:
            continue
        if raw == seen_raw:
            continue
        try:
            doc = json.loads(raw)
        except Exception:
            time.sleep(0.005)
            try:
                with open(CMD, encoding="utf-8") as f:
                    raw = f.read()
                doc = json.loads(raw)
            except Exception:
                seen_raw = raw
                continue
        seen_raw = raw
        seq = doc.get("seq")
        if seq is not None and seq == last_seq:
            continue
        last_seq = seq
        _handle_doc(link, doc)


if __name__ == "__main__":
    _trim_log()
    threading.Thread(target=reader, daemon=True).start()
    threading.Thread(target=_flusher, daemon=True).start()
    threading.Thread(target=cmd_loop, daemon=True).start()
    while True:
        time.sleep(30)
