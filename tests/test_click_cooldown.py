"""Unit test for the click-cooldown logic in FastLoop."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
import fast_loop as FL


class FakeApp:
    class perception:
        @staticmethod
        def ring():
            return []


fl = FL.FastLoop(FakeApp())

# T1: first click should NOT be suppressed
norm1 = [{"action": "click", "args": {"x": 0.83, "y": 0.91}}]
r = fl._should_suppress_click(norm1)
print(f"T1 first click suppressed? {r} (expect False) {'OK' if r is False else 'FAIL'}")
fl._record_click(norm1)

# T2: same spot immediately after -> SHOULD be suppressed
norm2 = [{"action": "click", "args": {"x": 0.83, "y": 0.91}}]
r = fl._should_suppress_click(norm2)
print(f"T2 same spot suppressed? {r} (expect True) {'OK' if r is True else 'FAIL'}")

# T3: slightly different spot (within tolerance 0.03) -> suppressed
norm3 = [{"action": "click", "args": {"x": 0.84, "y": 0.90}}]
r = fl._should_suppress_click(norm3)
print(f"T3 near spot suppressed? {r} (expect True) {'OK' if r is True else 'FAIL'}")

# T4: different spot -> NOT suppressed
norm4 = [{"action": "click", "args": {"x": 0.30, "y": 0.40}}]
r = fl._should_suppress_click(norm4)
print(f"T4 diff spot suppressed? {r} (expect False) {'OK' if r is False else 'FAIL'}")
fl._record_click(norm4)

# T5: move action -> not suppressed
norm5 = [{"action": "move", "args": {"x": 0.83, "y": 0.91}}]
r = fl._should_suppress_click(norm5)
print(f"T5 move suppressed? {r} (expect False) {'OK' if r is False else 'FAIL'}")

# T6: key action -> not suppressed
norm6 = [{"action": "key", "args": {"keys": "d"}}]
r = fl._should_suppress_click(norm6)
print(f"T6 key suppressed? {r} (expect False) {'OK' if r is False else 'FAIL'}")

# T7: after cooldown expires -> not suppressed
fl._last_click = (0.83, 0.91, time.monotonic() - 2.0)
norm7 = [{"action": "click", "args": {"x": 0.83, "y": 0.91}}]
r = fl._should_suppress_click(norm7)
print(f"T7 expired cooldown suppressed? {r} (expect False) {'OK' if r is False else 'FAIL'}")

# T8: click_here vs click_here within cooldown
fl._last_click = (0.0, 0.0, time.monotonic())
norm8 = [{"action": "click_here", "args": {"count": 1}}]
r = fl._should_suppress_click(norm8)
print(f"T8 click_here suppressed? {r} (expect True) {'OK' if r is True else 'FAIL'}")

# T9: empty norm -> not suppressed
r = fl._should_suppress_click([])
print(f"T9 empty suppressed? {r} (expect False) {'OK' if r is False else 'FAIL'}")

print("ALL TESTS DONE")