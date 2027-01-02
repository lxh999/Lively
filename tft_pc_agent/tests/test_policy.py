# -*- coding: utf-8 -*-
"""policy.py 行为测试（纯离线，无第三方依赖）。用法: python tests/test_policy.py"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from policy import Policy, GameState, UnitRec, combine  # noqa: E402

FAILS = []


def chk(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL:", msg)
    else:
        print("ok  :", msg)


def fresh(stage=3, rnd=2, gold=55, level=6, hp=80, **kw):
    st = GameState(stage=stage, round=rnd, gold=gold, level=level, hp=hp, phase="prep")
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def test_accept():
    p = Policy()
    st = GameState(phase="lobby_accept")
    r = p.decide(st)
    chk(len(r["actions"]) == 1 and r["actions"][0]["kind"] == "accept", "lobby_accept -> accept")


def test_buy():
    p = Policy()
    st = fresh(stage=2, rnd=1, gold=20, level=4)
    st.shop = [{"name": "盖伦", "cost": 1}, {"name": "萨勒芬妮", "cost": 2}, None, {"name": "贾克斯", "cost": 2}, None]
    r = p.decide(st)
    buys = [a for a in r["actions"] if a["kind"] == "buy"]
    names = [b["args"]["name"] for b in buys]
    chk(names == ["贾克斯"], "只买白名单(贾克斯)，不买盖伦、未解锁的萨勒芬妮: %s" % names)

    st2 = fresh(stage=4, rnd=1, gold=20, level=7, seraphine_unlocked=True)
    st2.shop = [None, None, {"name": "萨勒芬妮", "cost": 2}, None, None]
    r2 = p.decide(st2)
    buys2 = [a for a in r2["actions"] if a["kind"] == "buy"]
    chk(len(buys2) == 1 and buys2[0]["args"]["name"] == "萨勒芬妮", "解锁后买萨勒芬妮")

    # 金币不足不买
    st3 = fresh(stage=2, rnd=1, gold=1, level=4)
    st3.shop = [{"name": "贾克斯", "cost": 2}, None, None, None, None]
    r3 = p.decide(st3)
    chk(not [a for a in r3["actions"] if a["kind"] == "buy"], "金币不足不买")


def test_sell():
    p = Policy()
    st = fresh(gold=10)
    st.bench = [None] * 9
    st.bench[0] = UnitRec(uid=1, name="盖伦", known=True, slot=("bench", 0))
    st.bench[1] = UnitRec(uid=2, name="unknown", known=False, slot=("bench", 1))
    st.bench[2] = UnitRec(uid=3, name="贾克斯", known=True, slot=("bench", 2))
    st.bench[3] = UnitRec(uid=4, name="盖伦", known=True, star=3, slot=("bench", 3))
    # 满席 + 商店有可买核心
    for i in range(4, 9):
        st.bench[i] = UnitRec(uid=10 + i, name="阿狸", known=True, slot=("bench", i))
    st.shop = [{"name": "凯南", "cost": 1}, None, None, None, None]
    r = p.decide(st)
    sells = [a for a in r["actions"] if a["kind"] == "sell"]
    sold = [s["args"]["name"] for s in sells]
    chk("盖伦" in sold, "已确认的非体系牌 盖伦 可卖: %s" % sold)
    chk("unknown" not in sold, "unknown 账本占位绝不卖")
    chk("贾克斯" not in sold, "核心不卖")
    chk(not any(s["args"].get("uid") == 4 for s in sells), "3★ 不卖")


def test_unlock_reroll():
    p = Policy()
    st = fresh(stage=2, rnd=2, gold=20, level=4)
    st.rerolls_done = 3
    r = p.decide(st)
    chk(any(a["kind"] == "roll" and a["args"].get("reason") == "unlock_seraphine" for a in r["actions"]),
        "2-2 选秀前 第4次解锁刷新 -> roll")
    st.rerolls_done = 4
    r = p.decide(st)
    chk(not any(a["kind"] == "roll" for a in r["actions"]), "已刷4次后不再解锁刷新")
    st2 = fresh(stage=2, rnd=4, gold=20, level=4)   # 2-4 选秀后
    st2.rerolls_done = 1
    r2 = p.decide(st2)
    chk(not any(a["kind"] == "roll" and a["args"].get("reason") == "unlock_seraphine" for a in r2["actions"]),
        "2-4 之后不再触发解锁刷新窗口")


def test_slow_d():
    p = Policy()
    st = fresh(gold=45, hp=80)
    r = p.decide(st)
    chk(not any(a["kind"] == "roll" for a in r["actions"]), "45 金 80 血 无听牌 -> 守住 50 金不 D")
    st = fresh(gold=55, hp=80)
    r = p.decide(st)
    chk(any(a["kind"] == "roll" for a in r["actions"]), "55 金 -> 超 50 金部分可 D")
    st = fresh(gold=45, hp=40)
    r = p.decide(st)
    chk(any(a["kind"] == "roll" for a in r["actions"]), "低血(<=45) 止血档 floor=30 -> 可 D")
    st = fresh(gold=45, hp=80)
    st.bench[0] = UnitRec(uid=1, name="贾克斯", star=2, cost=2, slot=("bench", 0))
    st.bench[1] = UnitRec(uid=2, name="贾克斯", star=1, cost=2, slot=("bench", 1))
    st.bench[2] = UnitRec(uid=3, name="贾克斯", star=1, cost=2, slot=("bench", 2))
    st.bench[3] = UnitRec(uid=4, name="贾克斯", star=1, cost=2, slot=("bench", 3))
    st.bench[4] = UnitRec(uid=5, name="贾克斯", star=1, cost=2, slot=("bench", 4))
    # 3+1+1+1+1 = 7 copies; add one more -> 8 copies = 听牌
    st.bench[5] = UnitRec(uid=6, name="贾克斯", star=1, cost=2, slot=("bench", 5))
    r = p.decide(st)
    chk(p.copies_of(st, "贾克斯") >= 8, "听牌计数: %d" % p.copies_of(st, "贾克斯"))
    chk(any(a["kind"] == "roll" for a in r["actions"]), "核心 8 张听牌 floor=20 -> 45 金可 D")


def test_equip():
    p = Policy()
    st = fresh(gold=10)
    st.board[(2, 5)] = UnitRec(uid=7, name="贾克斯", star=1, cost=2, slot=("board", (2, 5)))
    st.item_bench[0] = "朔极之矛"
    r = p.decide(st)
    eq = [a for a in r["actions"] if a["kind"] == "equip"]
    chk(len(eq) == 1 and eq[0]["args"]["target_uid"] == 7 and eq[0]["args"]["item"] == "朔极之矛",
        "成装 朔极之矛 直接给 贾克斯")

    st2 = fresh(gold=10)
    st2.board[(2, 5)] = UnitRec(uid=7, name="贾克斯", star=1, cost=2, slot=("board", (2, 5)))
    st2.item_bench[0] = "暴风大剑"
    st2.item_bench[1] = "女神之泪"
    r2 = p.decide(st2)
    eq2 = [a for a in r2["actions"] if a["kind"] == "equip"]
    chk(len(eq2) == 1 and eq2[0]["args"].get("produces") == "朔极之矛" and eq2[0]["args"]["target_uid"] == 7,
        "暴风大剑+女神之泪 -> 合成朔极之矛给贾克斯: %s" % eq2)

    # 计划外散件不能乱给主C：圣盾/锁子甲+巨人腰带=日炎斗篷 不在贾克斯计划中；场上只有贾克斯 -> 不出 equip
    st3 = fresh(gold=10)
    st3.board[(2, 5)] = UnitRec(uid=7, name="贾克斯", star=1, cost=2, slot=("board", (2, 5)))
    st3.item_bench[0] = "锁子甲"
    st3.item_bench[1] = "巨人腰带"
    r3 = p.decide(st3)
    eq3 = [a for a in r3["actions"] if a["kind"] == "equip"]
    chk(not eq3, "计划外成装(日炎斗篷)不乱塞给贾克斯: %s" % eq3)


def test_position():
    p = Policy()
    st = fresh(gold=10)
    st.board[(1, 1)] = UnitRec(uid=9, name="贾克斯", star=1, cost=2, slot=("board", (1, 1)))
    r = p.decide(st)
    dr = [a for a in r["actions"] if a["kind"] == "drag"]
    chk(any(a["args"]["to"] == ["board", [2, 5]] for a in dr), "贾克斯 (1,1)->官方站位 (2,5): %s" % dr)


def test_augment():
    p = Policy()
    st = fresh()
    st.augment_choices = ["科学狂人", "投资++", "贸易中心"]
    r = p.decide(st)
    chk(r["actions"][0]["kind"] == "augment" and r["actions"][0]["args"]["index"] == 1, "海克斯选 投资++")
    st.augment_choices = ["英勇福袋++", "随便一个垃圾"]
    r2 = p.decide(st)
    chk(r2["actions"][0]["args"]["index"] == 0, "备选表 英勇福袋++ 命中")


def test_orbs():
    p = Policy()
    st = fresh()
    st.orbs = [(100, 200), (300, 400), (500, 600)]
    r = p.decide(st)
    orbs = [a for a in r["actions"] if a["kind"] == "orb"]
    chk(len(orbs) == 2, "每拍最多捡 2 个球(满席也捡) -> %d" % len(orbs))
    st.bench = [UnitRec(uid=i, name="阿狸", known=True, slot=("bench", i)) for i in range(9)]
    r2 = p.decide(st)
    chk(len([a for a in r2["actions"] if a["kind"] == "orb"]) == 2, "满席仍然捡球")


def test_speed():
    p = Policy()
    st = fresh(gold=60)
    st.board = {(r, c): UnitRec(uid=r * 10 + c, name=n, slot=("board", (r, c)))
                for (r, c), n in zip([(1, 1), (1, 2), (1, 3), (1, 5), (1, 7), (2, 5)], ["蕾欧娜", "凯南", "莉莉娅", "奎桑提", "内瑟斯", "贾克斯"])}
    st.item_bench[0] = "暴风大剑"; st.item_bench[1] = "女神之泪"
    t0 = time.perf_counter()
    for _ in range(100):
        p.decide(st)
    ms = (time.perf_counter() - t0) * 1000 / 100
    chk(ms < 5.0, "decide 平均 %.3f ms (<5ms)" % ms)


if __name__ == "__main__":
    for fn in (test_accept, test_buy, test_sell, test_unlock_reroll, test_slow_d,
               test_equip, test_position, test_augment, test_orbs, test_speed):
        fn()
    print("=" * 50)
    print("FAILS:", len(FAILS))
    sys.exit(1 if FAILS else 0)
