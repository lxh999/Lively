"""fastpath.py - deterministic zero-model fast path for common voice/text commands.

Common desktop directives ("打开记事本", "打开计算器", greetings) are handled by regex
rules directly: no 35B model call, so the action starts within milliseconds of the ASR
text arriving. Anything not matched falls through to the normal model branches.
"""

from __future__ import annotations

import difflib
import re

from executor_desktop import APP_ALIASES, _resolve_app

try:
    from pypinyin import lazy_pinyin
except Exception:  # pinyin correction is optional
    lazy_pinyin = None


def _pinyin_sim(a: str, b: str) -> float:
    if lazy_pinyin is None:
        return 0.0
    pa = "".join(lazy_pinyin(a))
    pb = "".join(lazy_pinyin(b))
    return difflib.SequenceMatcher(None, pa, pb).ratio()


def correct_app_name(raw: str) -> str | None:
    """Map a misheard Chinese app name to a known Chinese alias by pinyin similarity.

    SenseVoice heard "打开记事本" as "打开西事吧" (pinyin similarity 0.67 to 记事本);
    this recovers the intended app without falling back to the slow model path.
    """
    best, best_sim = None, 0.0
    for alias in APP_ALIASES:
        if len(alias) < 2 or not any(ord(c) > 127 for c in alias):
            continue
        sim = _pinyin_sim(raw, alias)
        if sim > best_sim:
            best, best_sim = alias, sim
    return best if best_sim >= 0.65 else None

_GREET = re.compile(
    r"^(?:喂[喂位啊呀哇]?|喂+|你好|你好呀|在吗|在不在|能听到吗|能听到我说话吗|听到了吗|哈喽|hello|hi|嗨)"
    r"[，。！!？?、\s]*$", re.I)

_OPEN = re.compile(
    r"^(?:请|帮我|麻烦|给我|那个|嗯)?\s*"
    r"(?:打开|启动|运行|开一下|开个|开启|调出|拉起)\s*(?:一下)?\s*"
    r"(.+?)\s*(?:程序|软件|应用|窗口)?[。.！!？?]*$")

# multi-directive separators: "打开计算器，打开记事本" / "打开计算器然后打开记事本"
_SPLIT = re.compile(r"[，,；;]|然后|并且|接着|再")


def _split_directives(t: str) -> list[str]:
    """Split a multi-directive utterance into single-directive pieces."""
    parts = [p.strip() for p in _SPLIT.split(t) if p and p.strip()]
    return parts if len(parts) > 1 else [t]


def match(text: str) -> dict | None:
    """Return a fast-path plan for `text`, or None to let the model handle it.

    plan = {"kind": "reply", "text": ...}
         | {"kind": "action", "action": "launch", "args": {...}, "why": ..., "reply": ...}
         | {"kind": "multi", "plans": [...]}   (each sub-plan is a single-directive plan)
    """
    t = (text or "").strip()
    if not t:
        return None
    if _GREET.match(t):
        return {"kind": "reply", "text": "在，请说。"}

    # multi-directive: split and match each piece; only fast-path when ALL pieces match
    parts = _split_directives(t)
    if len(parts) > 1:
        plans = []
        for p in parts:
            sub = _match_single(p)
            if sub is None:
                return None   # one piece needs the model -> whole utterance goes to the model
            plans.append(sub)
        return {"kind": "multi", "plans": plans}

    return _match_single(t)


def _match_single(t: str) -> dict | None:
    """Match a single directive (no splitting)."""
    m = _OPEN.match(t)
    if m:
        raw = (m.group(1) or "").strip().strip("，。,.!！?？ ")
        # keep only short noun-like names so sentences such as "把记事本里那段话读出来"
        # are not mistaken for "open Notepad"
        if 0 < len(raw) <= 10 and not any(k in raw for k in
                                          ("里", "的", "把", "然后", "并且", "并", "再",
                                           "搜索", "查找", "输入", "点击", "播放", "读")):
            target = _resolve_app(raw)
            if not target:
                fixed = correct_app_name(raw)
                if fixed:
                    raw, target = fixed, _resolve_app(fixed)
            if target:
                return {"kind": "action", "action": "launch", "args": {"app": raw},
                        "why": "快路径规则：打开程序", "reply": f"好的，已打开{raw}。"}
    return None
