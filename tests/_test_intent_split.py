"""_test_intent_split.py - the four-worker intent dispatch: agent vs execution.

Agent-priority rule (as implemented in Orchestrator._dispatch_user_action):
real-work (agent) intent wins on overlap; pure GUI intent goes to execution;
neither -> dialogue only.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from orchestrator import _has_execution_intent, _has_agent_intent

CASES = [
    # (text, want_exec_after_priority, want_agent)
    ("帮我写个python脚本统计文件夹里的文件", False, True),
    ("写一份周报保存成文档", False, True),
    ("运行一下D盘那个脚本", False, True),
    ("打开记事本", True, False),
    ("关闭计算器", True, False),
    ("今天天气怎么样", False, False),
    ("帮我查一下明天的天气", True, False),
    ("打开浏览器搜索python教程", True, False),
    ("帮我下载一个文件", False, True),
    ("写代码修复这个bug", False, True),
    ("在桌面新建一个文件夹", True, False),
    ("把这段话翻译成英文", False, False),
    ("用powershell查看磁盘占用", False, True),
    ("打开控制面板", True, False),
    ("帮我打开设置", True, False),
    ("写一个贪吃蛇游戏", False, True),
]


def main() -> int:
    fails = 0
    for text, want_exec, want_agent in CASES:
        e = _has_execution_intent(text)
        a = _has_agent_intent(text)
        final_agent = a
        final_exec = e and not a  # agent wins on overlap
        ok = (final_exec == want_exec and final_agent == want_agent)
        if not ok:
            fails += 1
        print(("OK  " if ok else "FAIL") + f" {text!r} -> exec={final_exec} agent={final_agent}")
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())