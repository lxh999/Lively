"""_test_timeline_n.py - the monotonic append number `n` must survive compaction and reload,
and a watcher baselined on it must never replay history at startup."""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, ".")

from timeline import Timeline


def main():
    p = os.path.join(tempfile.gettempdir(), "tl_n_test.jsonl")
    open(p, "w").close()

    # 1) n stays unique across a compaction (seq gets reused there)
    tl = Timeline(path=p, max_events=8)
    for i in range(8):
        tl.append("reply", {"text": "r%d" % i})   # exceeds max_events -> compaction fires
    tl.append("reply", {"text": "r8"})
    ns = [e.n for e in tl.all()]
    assert len(ns) == len(set(ns)), ns
    print("  n unique after compaction: OK")

    # 2) a reload continues counting forward instead of restarting at 0
    tl2 = Timeline(path=p)
    base = tl2.last_n()
    tl2.append("reply", {"text": "new"})
    assert tl2.all()[-1].n > base, (base, tl2.all()[-1].n)
    print("  reload continues forward: OK")

    # 3) a watcher baselined on n speaks nothing that already existed, then the new reply only
    spoken = []

    def say(t):
        spoken.append(t)

    seen = tl2.last_n()                 # baseline = tail at startup (history already present)
    for e in tl2.all():                 # first pass over existing history must speak nothing
        if e.n <= seen:
            continue
        seen = e.n
        if e.kind == "reply":
            say(e.data["text"])
    assert spoken == [], spoken

    tl2.append("reply", {"text": "truly new"})   # a genuinely new reply arrives afterwards
    for e in tl2.all():
        if e.n <= seen:
            continue
        seen = e.n
        if e.kind == "reply":
            say(e.data["text"])
    assert spoken == ["truly new"], spoken
    print("  watcher replays no history, speaks only new: OK")

    os.remove(p)


if __name__ == "__main__":
    print("running timeline-n tests...")
    main()
    print("ALL PASSED")
