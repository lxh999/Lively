"""reflex.py - generic ROI visual reflex layer (L0, 0-50ms reaction, zero LLM / zero GPU tokens).

Design principles (Skydive-style reflex vs deliberation separation):
  * Rules are GENERIC data, never hard-coded to one game:
      - mode="present": an ROI matches a reference thumbnail (a popup/button is on screen)
        -> fire the configured action macro ONCE, latch, and only re-arm after the ROI
        stops matching (plus cooldown). Never spam-click a button that is still on screen.
      - mode="change": an ROI changes away from its baseline thumbnail by >= diff_thresh
        -> fire the action macro, update baseline, respect cooldown.
  * ROI coordinates are 0~1 screen fractions (physical pixel ROIs are also accepted if >1).
  * Templates can be captured from the live frame at registration time (calibration) or
    supplied explicitly. Execution is handed back to the caller (FastLoop's single-hand
    arbiter) so reflexes, user directives and VLM actions never click concurrently.
"""
from __future__ import annotations

import threading
import time

import numpy as np

THUMB_W, THUMB_H = 32, 18


def _to_thumb(roi: np.ndarray) -> np.ndarray:
    """Fast numpy-only downsample to (THUMB_H, THUMB_W) float32 grayscale."""
    if roi is None or roi.size == 0:
        return np.zeros((THUMB_H, THUMB_W), dtype=np.float32)
    h, w = roi.shape[:2]
    ys = np.linspace(0, max(0, h - 1), THUMB_H).astype(np.intp)
    xs = np.linspace(0, max(0, w - 1), THUMB_W).astype(np.intp)
    small = roi[ys][:, xs]
    if small.ndim == 3:
        small = small[:, :, :3].mean(axis=2)
    return small.astype(np.float32)


def _norm_actions(raw) -> list[dict]:
    items = raw if isinstance(raw, list) else [raw]
    out = []
    for a in items:
        if not isinstance(a, dict):
            continue
        a = dict(a)
        if "action" not in a and "op" in a:
            a["action"] = a.pop("op")
        name = str(a.get("action") or "").lower().strip()
        if not name:
            continue
        args = a.get("args") if isinstance(a.get("args"), dict) else {k: v for k, v in a.items() if k != "action"}
        out.append({"action": name, "args": dict(args)})
    return out


def _crop(frame: np.ndarray, roi: list) -> np.ndarray:
    h, w = frame.shape[:2]
    vals = [float(v) for v in roi[:4]]
    if any(v > 1.0 for v in vals):  # physical pixels given
        x0, y0, x1, y1 = vals[0] / w, vals[1] / h, vals[2] / w, vals[3] / h
    else:
        x0, y0, x1, y1 = vals
    ix0 = max(0, min(w - 1, int(x0 * w)))
    iy0 = max(0, min(h - 1, int(y0 * h)))
    ix1 = max(ix0 + 1, min(w, int(round(x1 * w))))
    iy1 = max(iy0 + 1, min(h, int(round(y1 * h))))
    return frame[iy0:iy1, ix0:ix1]


class ReflexEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rules: dict[str, dict] = {}
        self.scope: str = "*"
        self.fires_total: int = 0

    def set_scope(self, scope: str) -> None:
        with self._lock:
            self.scope = scope or "*"

    def clear(self) -> dict:
        with self._lock:
            n = len(self._rules)
            self._rules.clear()
        return {"ok": True, "cleared": n}

    def add_rule(self, rule: dict, frame: np.ndarray | None = None) -> dict:
        name = str(rule.get("name") or "").strip()
        roi = rule.get("roi")
        if not name or not isinstance(roi, (list, tuple)) or len(roi) != 4:
            return {"ok": False, "why": "rule needs non-empty name and roi [x0,y0,x1,y1]"}
        mode = str(rule.get("mode") or "present").lower()
        if mode not in ("present", "change"):
            return {"ok": False, "why": "mode must be 'present' or 'change'"}
        actions = _norm_actions(rule.get("actions") if rule.get("actions") is not None else rule.get("action"))
        if not actions:
            return {"ok": False, "why": "rule needs action or actions"}

        tmpl = None
        if isinstance(rule.get("template"), list) and len(rule["template"]) == THUMB_H * THUMB_W:
            tmpl = np.array(rule["template"], dtype=np.float32).reshape(THUMB_H, THUMB_W)
        elif frame is not None:
            tmpl = _to_thumb(_crop(frame, roi))
        if mode == "present" and tmpl is None:
            return {"ok": False, "why": "present rule needs template (captured at registration when screen shows target)"}

        spec = {
            "name": name,
            "roi": list(roi),
            "mode": mode,
            "actions": actions,
            "cooldown_ms": max(200, int(rule.get("cooldown_ms") or 1500)),
            "match_thresh": float(rule.get("match_thresh") or (22.0 if mode == "present" else 14.0)),
            "scope": str(rule.get("scope") or "*"),
            "enabled": bool(rule.get("enabled", True)),
            "rearm_after_ms": max(0, int(rule.get("rearm_after_ms") or 0)),  # 0 = strict re-arm on disappearance
        }
        with self._lock:
            self._rules[name] = {"spec": spec, "tmpl": tmpl, "state": "armed",
                                 "last_fire": 0.0, "fires": 0, "last_diff": None}
        return {"ok": True, "name": name, "mode": mode, "active": len(self._rules), "calibrated": tmpl is not None}

    def set_rules(self, rules: list[dict], frame: np.ndarray | None = None, replace: bool = True, scope: str | None = None) -> dict:
        if replace:
            self.clear()
        if scope is not None:
            self.set_scope(scope)
        res = [self.add_rule(r, frame=frame) for r in (rules or [])]
        return {"ok": all(x.get("ok") for x in res), "results": res, "status": self.status()}

    def remove_rule(self, name: str) -> dict:
        with self._lock:
            existed = name in self._rules
            self._rules.pop(name, None)
        return {"ok": True, "removed": existed}

    def status(self) -> dict:
        with self._lock:
            rules = [{"name": n, "mode": r["spec"]["mode"], "state": r["state"],
                      "fires": r["fires"], "enabled": r["spec"]["enabled"], "scope": r["spec"]["scope"]}
                     for n, r in self._rules.items()]
            scope = self.scope
        return {"count": len(rules), "scope": scope, "fires_total": self.fires_total, "rules": rules}

    def check_frame(self, frame: np.ndarray, *, now_mono: float | None = None) -> list[dict]:
        """Evaluate active rules against one BGR frame. Returns fire events [{rule, actions, diff}] (at most 1 per call to stay atomic)."""
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            scope = self.scope
            snapshot = [(n, r) for n, r in self._rules.items()]
        for name, rec in snapshot:
            spec = rec["spec"]
            if not spec["enabled"]:
                continue
            rscope = spec["scope"]
            if rscope not in ("", "*", scope):
                continue
            tmpl = rec["tmpl"]
            if tmpl is None:
                continue
            if now - rec["last_fire"] < spec["cooldown_ms"] / 1000.0:
                continue
            cur = _to_thumb(_crop(frame, spec["roi"]))
            d = float(np.abs(cur - tmpl).mean())

            fire = False
            with self._lock:
                # re-check mutable state under lock
                cur_rec = self._rules.get(name)
                if cur_rec is None or not cur_rec["spec"]["enabled"]:
                    continue
                spec_now = cur_rec["spec"]
                if spec_now["scope"] not in ("", "*", self.scope):
                    continue
                if spec_now["mode"] == "present":
                    matched = d <= spec_now["match_thresh"]
                    if cur_rec["state"] == "armed":
                        if matched:
                            fire = True
                    else:  # latched
                        gone = d > spec_now["match_thresh"] * 1.35
                        expired_rearm = spec_now["rearm_after_ms"] > 0 and (now - cur_rec["last_fire"]) * 1000.0 >= spec_now["rearm_after_ms"]
                        if gone or expired_rearm:
                            cur_rec["state"] = "armed"
                else:  # change mode
                    if d >= spec_now["match_thresh"]:
                        cur_rec["tmpl"] = cur  # update baseline so it won't re-fire on same change
                        fire = True

                if fire:
                    cur_rec["last_fire"] = now
                    cur_rec["state"] = "latched"
                    cur_rec["fires"] += 1
                    cur_rec["last_diff"] = round(d, 2)
                    self.fires_total += 1
            if fire:
                return [{"rule": name, "actions": spec_now["actions"], "diff": round(d, 2), "ts": now}]
        return []
