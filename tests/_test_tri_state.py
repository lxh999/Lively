"""_test_tri_state.py - the begin/delta/ready three-state protocol (item 1 of the streaming spec).

The model emits the action name FIRST, streams the args, and ends the decision with @@READY@@.
_tri_state() must report:
  - "none"  before any `{` arrives
  - "begin" once the action name is known (args still streaming) - NOT executed
  - "delta" as args grow
  - "ready" only when the closing brace AND @@READY@@ have arrived - the gate that fires the action
A balanced object WITHOUT the mark stays "delta" (never fires mid-stream); the legacy fallback in
_run_decision_step still parses it after the stream ends, so a model that forgets the mark works.
"""
from __future__ import annotations

import workers
from workers import _tri_state, READY_MARK


def test_none_before_any_brace():
    state, partial, ready = _tri_state("让我想想下一步做什么...")
    assert state == "none" and partial is None and not ready, (state, partial, ready)
    print("PASS none: no brace yet")


def test_begin_when_action_name_arrives():
    # action name complete, args still streaming
    state, partial, ready = _tri_state('{"action": "click", "ar')
    assert state == "begin", state
    assert partial is not None and partial.get("action") == "click", partial
    assert not ready
    print("PASS begin: action name seen, args streaming")


def test_delta_as_args_grow():
    state, partial, ready = _tri_state('{"action": "click", "args": {"x": 100, "y":')
    assert state == "delta", state
    assert partial is not None and partial.get("action") == "click", partial
    assert not ready
    print("PASS delta: args growing")


def test_ready_only_with_mark():
    # balanced object but NO mark: stays delta, never fires mid-stream
    state, partial, ready = _tri_state('{"action": "click", "args": {"x": 1, "y": 2}, "why": "hit"}')
    assert state == "delta" and not ready, (state, ready)
    assert partial is not None and partial.get("action") == "click", partial
    # with the mark: ready
    state2, partial2, ready2 = _tri_state(
        '{"action": "click", "args": {"x": 1, "y": 2}, "why": "hit"}' + READY_MARK)
    assert state2 == "ready" and ready2, (state2, ready2)
    assert partial2 == {"action": "click", "args": {"x": 1, "y": 2}, "why": "hit"}, partial2
    print("PASS ready: mark gates the fire; no-mark stays delta")


def test_done_and_none_actions():
    state, partial, ready = _tri_state('{"action": "done", "args": {}, "why": "finished"}' + READY_MARK)
    assert state == "ready" and partial.get("action") == "done", (state, partial)
    state2, partial2, _ = _tri_state('{"action": "none", "args": {}}' + READY_MARK)
    assert state2 == "ready" and partial2.get("action") == "none", (state2, partial2)
    print("PASS done/none: terminal actions parse at ready")


def test_tool_variant():
    state, partial, ready = _tri_state('{"tool": "read_file", "args": {"path": "C:/x.txt"}}' + READY_MARK)
    assert state == "ready" and partial.get("tool") == "read_file", (state, partial)
    print("PASS tool variant")


def test_mark_inside_string_is_not_a_gate():
    # a @@READY@@ inside a string value must not falsely fire: the mark is searched in the whole text,
    # but the object must also be balanced - here it is not (truncated), so still delta/begin
    state, _, ready = _tri_state('{"action": "type", "args": {"text": "say @@READY@@ now"')
    assert not ready, (state, ready)   # unbalanced: never ready regardless of the mark inside the string
    print("PASS mark-in-string: unbalanced object never fires")


def main():
    test_none_before_any_brace()
    test_begin_when_action_name_arrives()
    test_delta_as_args_grow()
    test_ready_only_with_mark()
    test_done_and_none_actions()
    test_tool_variant()
    test_mark_inside_string_is_not_a_gate()
    print("ALL TRI-STATE TESTS PASS")


if __name__ == "__main__":
    main()