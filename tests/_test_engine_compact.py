"""_test_engine_compact.py - verify 70% context compaction logic."""

from __future__ import annotations

import sys

sys.path.insert(0, ".")

from engine import MAX_CONTEXT_TOKENS, COMPACT_AT, estimate_tokens, compact_messages


def main() -> None:
    assert MAX_CONTEXT_TOKENS == 262144 and COMPACT_AT == 0.70
    small = [{"role": "system", "content": "sys"}, {"role": "user", "content": "你好"}]
    out, info = compact_messages(small, max_tokens=MAX_CONTEXT_TOKENS)
    assert out is small and info is None
    print("  below 70%% -> untouched: OK")

    # build history above 70% of 262144 tokens (~183k) -> 1 token per 2 chars
    hist = [{"role": "system", "content": "sys"}]
    for i in range(400):
        hist.append({"role": "user", "content": ("u%d " % i) + "字" * 900})
        hist.append({"role": "assistant", "content": "答" * 900})
    hist.append({"role": "user", "content": "最新指令：打开记事本"})
    before = estimate_tokens(hist)
    assert before > MAX_CONTEXT_TOKENS * COMPACT_AT, before
    out, info = compact_messages(hist, max_tokens=MAX_CONTEXT_TOKENS)
    assert info is not None and info["before_tokens"] == before
    assert info["after_tokens"] <= MAX_CONTEXT_TOKENS * COMPACT_AT, info
    assert out[0]["content"] == "sys"
    assert out[-1]["content"] == "最新指令：打开记事本"
    assert any("历史摘要" in m.get("content", "") for m in out)
    print("  above 70%% -> compacted: %d -> %d tokens (limit %d, dropped %d)" % (
        info["before_tokens"], info["after_tokens"], info["limit"], info["dropped"]))


if __name__ == "__main__":
    print("running context compaction tests...")
    main()
    print("ALL PASSED")
