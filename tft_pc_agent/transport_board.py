# -*- coding: utf-8 -*-
"""transport_board.py —— ReceiptExecutor 的唯一真实下发通道实现（Main 维护）。

ARCH 契约：``ReceiptExecutor.submit`` 调 ``transport.send({"type": "tft_action", "action": action})``；
本模块把 **已归一化的 Action**（见 main.py 的 adapt_action）翻译成板端 HID 命令批
（格式与旧驱动 ``board_exec`` 相同：``[{"type": "move"|"down"|"up"|"click"|"wait", ...}]``）。

三层职责严格分离：
1. ``build_batch(action)``  纯函数：Action → **逻辑 1280x720** 命令批（可离线单测）；
2. ``_to_phys(cmds)``       几何换算：逻辑 → 屏幕像素（几何无效直接抛错，绝不带病点）；
3. ``sender(phys_cmds)``    真实出口：默认懒加载 ``D:\\DSH\\tftbot\\board_exec`` 的 ``send_fast``；
   ``dry_run=True`` 时**不调用 sender**（shadow 模式只记录将发的命令）。

未验证项（诚实标注）：``carousel``（选秀）没有实现批构造，返回 ok=False 的错误回执，
executor 会按未知结果等窗口超时——**不会**产生任何鼠标命令。
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from layout import Layout, load_layout  # noqa: F401
from state_tracker import parse_slot

LOGICAL_W, LOGICAL_H = 1280, 720

# 旧驱动实锤的卖牌落点（逻辑坐标）：拖到商店/出售区松开。
SELL_POINT = (640, 676)

# 旧驱动默认的板端脚本目录（board_exec 所在目录）。
DEFAULT_BOARD_DIR = r"D:\DSH\tftbot"


def _click(lx: float, ly: float, button: str = "left", wait: float = 0.10) -> List[Dict[str, Any]]:
    return [{"type": "click", "x": float(lx), "y": float(ly), "button": button},
            {"type": "wait", "secs": float(wait)}]


def _drag(lx1: float, ly1: float, lx2: float, ly2: float, hold: float = 0.26) -> List[Dict[str, Any]]:
    """可靠快拖（沿用旧驱动 fast_drag_cmds 的节奏）：按下稳停 hold → 6 步平滑移动 → 松开 → 幂等 up 兜底。"""
    cmds: List[Dict[str, Any]] = [
        {"type": "move", "x": float(lx1), "y": float(ly1)},
        {"type": "wait", "secs": 0.14},
        {"type": "down", "button": "left"},
        {"type": "wait", "secs": float(hold)},
    ]
    for i in range(1, 7):
        cmds.append({"type": "move",
                     "x": round(float(lx1) + (float(lx2) - float(lx1)) * i / 6.0, 1),
                     "y": round(float(ly1) + (float(ly2) - float(ly1)) * i / 6.0, 1)})
        cmds.append({"type": "wait", "secs": 0.06})
    cmds += [{"type": "wait", "secs": 0.14}, {"type": "up", "button": "left"},
             {"type": "wait", "secs": 0.16}, {"type": "up", "button": "left"}]
    return cmds


def _roi_center(layout: Layout, roi_name: str) -> Tuple[float, float]:
    x0, y0, x1, y1 = layout.roi(roi_name, (LOGICAL_H, LOGICAL_W))
    return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)


def slot_center(layout: Layout, slot: Any) -> Tuple[float, float]:
    """槽位 → 逻辑格心。非法槽位抛 ValueError（宁可不点也不乱点）。"""
    s = parse_slot(slot)
    if s is None:
        raise ValueError("bad slot: %r" % (slot,))
    kind, pos = s
    if kind == "bench":
        return layout.bench_slot(int(pos), (LOGICAL_H, LOGICAL_W))
    r, c = pos
    return layout.board_cell(int(r), int(c), (LOGICAL_H, LOGICAL_W))


def _default_sender_factory(board_dir: str = DEFAULT_BOARD_DIR):
    """懒加载旧驱动同款板端出口 board_exec.send_fast（它只做 HTTP POST 到 QHua 板）。"""
    def _send(cmds: List[Dict[str, Any]]) -> Dict[str, Any]:
        import sys
        if board_dir and board_dir not in sys.path:
            sys.path.insert(0, board_dir)
        import board_exec  # type: ignore
        out = board_exec.send_fast(cmds, restore=True)
        ack = None
        try:
            ack = board_exec.last_ack_ok()
        except Exception:
            ack = None
        return {"ok": True, "board_ack": ack, "n_cmds": len(cmds),
                "resp": (str(out)[:120] if out is not None else None)}
    return _send


class BoardTransport:
    """Transport 协议实现：Action → 物理命令批。

    :param layout:     Layout 实例（默认 load_layout()）
    :param geom_fn:    () -> (ox, oy, cw, ch) | None，屏幕客户区几何（通常 ScreenSource.geom）
    :param sender:     可选 List[cmds] -> dict；默认 board_exec.send_fast
    :param dry_run:    True = 只构造/换算/记录，绝不调用 sender
    :param log_path:   可选 JSONL 落盘路径（每批一条记录，含 dry_run 标记）
    """

    def __init__(self,
                 layout: Optional[Layout] = None,
                 geom_fn: Optional[Callable[[], Optional[Tuple[int, int, int, int]]]] = None,
                 sender: Optional[Callable[[List[Dict[str, Any]]], Any]] = None,
                 *,
                 dry_run: bool = False,
                 board_dir: str = DEFAULT_BOARD_DIR,
                 log_path: Optional[str] = None,
                 max_history: int = 500):
        self.layout = layout or load_layout()
        self.geom_fn = geom_fn
        self._sender = sender
        self._board_dir = board_dir
        self.dry_run = bool(dry_run)
        self.log_path = log_path
        self.max_history = int(max_history)
        self._lock = threading.Lock()
        self._seq = 0
        self.history: List[Dict[str, Any]] = []

    # ---------------- 纯函数：Action → 逻辑命令批 ----------------
    def build_batch(self, action: Dict[str, Any]) -> List[Dict[str, Any]]:
        """把归一化 Action 翻译为逻辑 1280x720 命令批；不支持/参数不全返回 []。"""
        if not isinstance(action, dict):
            return []
        kind = action.get("kind")
        args = action.get("args") or {}
        L = self.layout

        if kind == "accept":
            return _click(*_roi_center(L, "accept_btn"))

        if kind == "augment":
            try:
                i = int(args.get("index"))
            except (TypeError, ValueError):
                return []
            if not (0 <= i <= 2):
                return []
            return _click(*_roi_center(L, "augment_card_%d" % i))

        if kind == "buy":
            idx = args.get("shop_index", args.get("shop_slot"))
            if idx is None:
                return []
            i = int(idx)
            if not (0 <= i <= 4):
                return []
            cx, cy = L.shop_slot(i, (LOGICAL_H, LOGICAL_W)).center
            return _click(cx, cy)

        if kind == "roll":
            return _click(*[float(v) for v in L.cfg["shop"]["roll_btn"]])

        if kind == "xp":
            return _click(*[float(v) for v in L.cfg["shop"]["xp_btn"]])

        if kind == "sell":
            slot = args.get("slot") or args.get("from")
            if slot is None:
                return []
            x1, y1 = slot_center(L, slot)
            return _drag(x1, y1, SELL_POINT[0], SELL_POINT[1])

        if kind == "drag":
            src, dst = args.get("from"), args.get("to")
            if src is None or dst is None:
                return []
            x1, y1 = slot_center(L, src)
            x2, y2 = slot_center(L, dst)
            return _drag(x1, y1, x2, y2, hold=0.26)

        if kind == "equip":
            e = args.get("item_slot", args.get("e"))
            tgt = args.get("target_slot") or args.get("slot")
            if e is None or tgt is None:
                return []
            e = int(e)
            if not (0 <= e <= 9):
                return []
            x1, y1 = L.item_slot(e, (LOGICAL_H, LOGICAL_W))
            x2, y2 = slot_center(L, tgt)
            hold = 1.2 if args.get("merge") else 0.45   # 合成装备需要长停留（旧驱动实测）
            batch = _drag(x1, y1, x2, y2, hold=hold)
            # 两散件依次拖到同一目标（第一件挂上 + 第二件补完合成）：一批内完成，避免中间帧误判
            cw = args.get("complete_with")
            if cw is not None:
                try:
                    e2 = int(cw)
                except (TypeError, ValueError):
                    e2 = -1
                if 0 <= e2 <= 9 and e2 != e:
                    x3, y3 = L.item_slot(e2, (LOGICAL_H, LOGICAL_W))
                    batch += [{"type": "wait", "secs": 0.45}]
                    batch += _drag(x3, y3, x2, y2, hold=1.2)
            return batch

        if kind == "orb":
            cx = args.get("cx", args.get("x"))
            cy = args.get("cy", args.get("y"))
            if cx is None or cy is None:
                return []
            return _click(float(cx), float(cy))

        # carousel / 未知：不构造任何鼠标命令
        return []

    # ---------------- 几何换算 ----------------
    def _geom(self):
        if self.geom_fn is None:
            return None
        try:
            return self.geom_fn()
        except Exception:
            return None

    def _to_phys(self, cmds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        g = self._geom()
        if not g or g[2] < 320 or g[3] < 180 or g[0] < -10000 or g[1] < -10000:
            raise RuntimeError("invalid_geom:%r" % (g,))
        ox, oy, cw, ch = g
        out = []
        for c in cmds:
            d = dict(c)
            if "x" in d and "y" in d:
                d["x"] = int(round(ox + float(c["x"]) / LOGICAL_W * cw))
                d["y"] = int(round(oy + float(c["y"]) / LOGICAL_H * ch))
            out.append(d)
        return out

    def _send_phys(self, cmds: List[Dict[str, Any]]) -> Any:
        if self._sender is None:
            self._sender = _default_sender_factory(self._board_dir)
        return self._sender(cmds)

    def _record(self, rec: Dict[str, Any]) -> None:
        self.history.append(rec)
        if len(self.history) > self.max_history:
            del self.history[: len(self.history) - self.max_history]
        if self.log_path:
            try:
                os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass

    # ---------------- Transport 协议 ----------------
    def send(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(cmd, dict):
            raise ValueError("cmd must be dict")
        ctype = cmd.get("type")
        if ctype not in ("tft_action", "tft_action_retry"):
            raise ValueError("unsupported transport cmd type: %r" % (ctype,))
        action = cmd.get("action") or {}
        kind = action.get("kind")
        aid = action.get("aid")
        ts = time.time()

        # 1) 纯逻辑批（失败/不支持 → 不点鼠标，返回错误回执）
        try:
            logical = self.build_batch(action)
        except Exception as e:  # noqa: BLE001
            rec = {"t": round(ts, 3), "aid": aid, "kind": kind, "ok": False,
                   "error": "build_error:%s:%s" % (type(e).__name__, e), "dry_run": self.dry_run}
            self._record(rec)
            return {"ok": False, "error": rec["error"], "sent": False}

        if not logical:
            rec = {"t": round(ts, 3), "aid": aid, "kind": kind, "ok": False,
                   "error": "unsupported_or_incomplete_action", "dry_run": self.dry_run}
            self._record(rec)
            return {"ok": False, "error": rec["error"], "sent": False}

        # 2) 几何换算（无效 → 抛异常，executor 记 transport_error 可重试；绝不带病点击）
        phys = self._to_phys(logical)

        # 3) dry-run：只记录不发送
        if self.dry_run:
            rec = {"t": round(ts, 3), "aid": aid, "kind": kind, "ok": True,
                   "dry_run": True, "sent": False, "n_cmds": len(phys),
                   "preview": phys[:2]}
            self._record(rec)
            return {"ok": True, "dry_run": True, "sent": False, "n_cmds": len(phys)}

        # 4) 真实发送
        with self._lock:
            self._seq += 1
            seq = self._seq
        try:
            ack = self._send_phys(phys)
        except Exception as e:  # noqa: BLE001
            rec = {"t": round(ts, 3), "aid": aid, "kind": kind, "ok": False, "seq": seq,
                   "error": "send_error:%s:%s" % (type(e).__name__, e), "dry_run": False}
            self._record(rec)
            raise

        rec = {"t": round(ts, 3), "aid": aid, "kind": kind, "ok": True, "seq": seq,
               "dry_run": False, "sent": True, "n_cmds": len(phys),
               "ack": ack if isinstance(ack, dict) else {"raw": str(ack)[:120]}}
        self._record(rec)
        return {"ok": True, "sent": True, "seq": seq, "n_cmds": len(phys),
                "ack": rec["ack"]}


class RecordingTransport:
    """离线测试/回放用 Transport：记录 cmd，不碰任何 I/O。"""

    def __init__(self) -> None:
        self.cmds: List[Dict[str, Any]] = []

    def send(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        self.cmds.append(json.loads(json.dumps(cmd, ensure_ascii=False)))
        return {"ok": True, "seq": len(self.cmds)}


if __name__ == "__main__":
    # 离线自检：纯逻辑批构造（不碰鼠标/几何）
    tr = BoardTransport(dry_run=True)
    demo = [
        {"kind": "buy", "args": {"shop_index": 0}},
        {"kind": "sell", "args": {"slot": ["bench", 2]}},
        {"kind": "drag", "args": {"from": ["bench", 0], "to": ["board", [2, 5]]}},
        {"kind": "equip", "args": {"item_slot": 3, "target_slot": ["bench", 1]}},
        {"kind": "orb", "args": {"cx": 400, "cy": 500}},
        {"kind": "xp", "args": {}},
        {"kind": "roll", "args": {}},
        {"kind": "augment", "args": {"index": 1}},
        {"kind": "accept", "args": {}},
        {"kind": "carousel", "args": {}},
    ]
    for a in demo:
        b = tr.build_batch(a)
        print(a["kind"], "n=", len(b), b[:1])
