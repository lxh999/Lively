"""executor_tft.py - the execution worker's executor: maps model actions to the TFT driver.

The execution worker produces actions like {"action": "buy", "args": {"name": "吉格斯"}}.
This module maps those to the driver's `do` ops (see driver_v3._exec_one_do) and sends them
over the existing file channel (D:\\DSH\\tftbot\\cmd_in.jsonl, consumed by the driver's
watcher within 100ms), waiting for the driver's final ack before returning the result to
the timeline.

Driver ops supported (from driver_v3):
  accept_match, buy_name, pick_orbs, buy_core, equip_items, sell_trash, roll, level/xp

The action vocabulary the model emits is mapped as:
  buy    -> buy_name (name/count)  or buy_core (core comp)
  pick   -> pick_orbs (pick orbs on the ground)
  roll   -> roll (count/gold_floor)
  level  -> level (count/gold_floor)
  equip  -> equip_items
  sell   -> sell_trash
  accept -> accept_match (accept the match when the accept dialog appears)
  none   -> no dispatch (the worker handles it itself)

Unknown / unsupported actions are returned as failures with a clear `why`, so the trigger
engine wakes the execution worker to correct itself (the ACTION-priority path).

The module is import-guarded so it can be unit-tested without the driver present: if the
channel files are missing, `driver_running()` returns False and actions fail fast with a
"driver not running" result instead of hanging.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Callable

# the Skydive project's channel client (send/do_async/driver_running/status) - reuse, don't rewrite
SKYDIVE_ROOT = r"D:\Skydive"
if SKYDIVE_ROOT not in sys.path:
    sys.path.append(SKYDIVE_ROOT)  # append: never shadow Lively's own modules

try:
    import tft_control as _tft
    _TFT_AVAILABLE = True
except ImportError:  # driver channel not present; executor degrades to "not available"
    _tft = None
    _TFT_AVAILABLE = False

# action -> driver op mapping. Values are (op, arg-extractor).
# The extractor takes the model's args dict and returns the op's kwargs.
def _a_name(args: dict) -> dict:
    return {"name": str(args.get("name") or ""), "count": int(args.get("count") or 1)}

def _a_orbs(args: dict) -> dict:
    return {}

def _a_roll(args: dict) -> dict:
    out = {"count": int(args.get("count") or 1)}
    if args.get("gold_floor") is not None:
        out["gold_floor"] = int(args["gold_floor"])
    return out

def _a_level(args: dict) -> dict:
    out = {"count": int(args.get("count") or 1)}
    if args.get("gold_floor") is not None:
        out["gold_floor"] = int(args["gold_floor"])
    return out

def _a_equip(args: dict) -> dict:
    out = {"items": list(args.get("items") or [])}
    if args.get("name"):
        out["name"] = str(args["name"])
    return out

def _a_sell(args: dict) -> dict:
    return {"trash": bool(args.get("trash", True))}

def _a_accept(args: dict) -> dict:
    return {}

def _a_core(args: dict) -> dict:
    return {"core": str(args.get("core") or ""), "count": int(args.get("count") or 1)}

ACTION_MAP: dict[str, tuple[str, Callable[[dict], dict]]] = {
    "buy": ("buy_name", _a_name),
    "buy_core": ("buy_core", _a_core),
    "pick": ("pick_orbs", _a_orbs),
    "orbs": ("pick_orbs", _a_orbs),
    "roll": ("roll", _a_roll),
    "level": ("level", _a_level),
    "xp": ("level", _a_level),
    "equip": ("equip_items", _a_equip),
    "sell": ("sell_trash", _a_sell),
    "accept": ("accept_match", _a_accept),
}


class TFTExecutor:
    """The execution worker's executor for the TFT driver.

    `wait` controls whether the executor blocks until the driver's final ack (default True:
    the worker needs the result to write it back to the timeline). Set wait=False for
    fire-and-forget dispatch (the result arrives later via the timeline's action_result
    path - but then the worker must not rely on the return value).

    `on_result` is an optional callback (detail, ack) fired when a do's final ack arrives,
    mirroring tft_control.do_async's callback semantics.
    """

    def __init__(self, *, wait: bool = True, timeout: float = 60.0,
                 on_result: Callable[[str, dict | None], None] | None = None) -> None:
        self._wait = wait
        self._timeout = timeout
        self._on_result = on_result
        self.last_error = ""

    def available(self) -> bool:
        """Is the driver channel usable right now?"""
        if not _TFT_AVAILABLE:
            return False
        try:
            return bool(_tft.driver_running())
        except Exception:
            return False

    def __call__(self, action: dict) -> dict:
        """Perform one model action. Returns {"ok": bool, "why": str, ...}."""
        name = str(action.get("action") or "").strip().lower()
        args = action.get("args") or {}
        if not name or name == "none":
            return {"ok": True, "why": "no action needed", "noop": True}
        mapped = ACTION_MAP.get(name)
        if mapped is None:
            return {"ok": False, "why": f"unknown action '{name}'", "action": name}
        op, extract = mapped
        if not _TFT_AVAILABLE:
            return {"ok": False, "why": "tft channel module missing (tft_control)", "action": name}
        try:
            if not _tft.driver_running():
                return {"ok": False, "why": "云顶驱动未运行（driver_running=False）", "action": name}
            cmd = {"op": op, **extract(args)}
            if self._wait:
                ack = _tft.wait_final_ack(_tft.do_async(cmd, text=f"exec:{op}", timeout=self._timeout,
                                                        on_result=self._on_result), timeout=self._timeout)
                if ack is None:
                    return {"ok": False, "why": "驱动回执超时（可能卡在读图或窗口不在前台）", "action": name, "op": op}
                ok = str(ack.get("status", "")).lower() in ("ok", "done", "success") or bool(ack.get("result"))
                return {"ok": ok, "why": str(ack.get("detail") or ""), "action": name, "op": op,
                        "result": ack.get("result") or {}}
            else:
                _tft.do_async(cmd, text=f"exec:{op}", timeout=self._timeout, on_result=self._on_result)
                return {"ok": True, "why": "dispatched (async)", "action": name, "op": op}
        except Exception as e:
            self.last_error = str(e)
            return {"ok": False, "why": f"driver dispatch failed: {e}", "action": name, "op": op}

    def status(self) -> dict | None:
        """The driver's latest state snapshot (cmd_state.json), or None."""
        if not _TFT_AVAILABLE:
            return None
        try:
            return _tft.status()
        except Exception:
            return None