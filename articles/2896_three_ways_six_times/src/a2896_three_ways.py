"""2896 1回に3通りに分かれる所を6回置くのと、2通りの所を10回置くのとで、たどれる道の数と書く量はどちらが多いのか？（分かれ道の物語）

道の数と書く場面の数は式で出す。読まれない最後の場面と字の量を1,000回で数える。乱数の種は2896。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DATA, FIG, RES, save, make_story, scenes_read, choose, readers, scene_length

R = c.round_half_up
JP = {"tree": "分かれたまま", "merge": "2回ごとに合流", "key": "大事な所だけ分かれる"}


def B(v, nd=4):
    """回ごとの値の平均と幅［平均, 下, 上］"""
    return [R(z, nd) for z in c.mean_band(v)]


def RB(a, b, nd=4):
    """平均の比と、回を束にした引き直しの幅［比, 下, 上］"""
    return [R(z, nd) for z in c.ratio_band(a, b)]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(str(z) for z in r) + "\n")


def check():
    got = c.rounded(c.field_check())
    assert got == c.FIELD_EXPECTED
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def dump(name, o):
    (RES / name).write_text(json.dumps(o, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


SRC = "出典：作成者が置いた架空のデータ（記事2896）"
PEOPLE = (100, 300, 1000, 3000, 10000)


def main():
    t0 = time.time(); fc = check()
    a, b = make_story("tree", 6, 3), make_story("tree", 10, 2)
    d = lambda s: {"paths": s["paths"], "scenes": s["total"], "last": s["sizes"][-1], "read_scenes": s["n"] + 1, "read_pct": R(100 * (s["n"] + 1) / s["total"], 4)}
    formula = {"3x6": d(a), "2x10": d(b), "ratio_paths": R(b["paths"] / a["paths"], 4), "ratio_scenes": R(b["total"] / a["total"], 4)}
    ev, rows = {}, []
    for g in range(1, 7):
        x, y = make_story("merge", 6, 3, every=g), make_story("merge", 10, 2, every=g)
        ev[g] = {"3x6": d(x), "2x10": d(y), "ratio_scenes": R(y["total"] / x["total"], 4)}; rows.append([g, x["paths"], y["paths"], x["total"], y["total"], ev[g]["ratio_scenes"], x["sizes"][-1], y["sizes"][-1]])
    formula["merge_every"] = ev
    num = [[o, n, make_story("tree", n, o)["paths"], make_story("tree", n, o)["total"], make_story("merge", n, o)["total"]] for o, ns in ((3, range(4, 9)), (2, range(5, 13))) for n in ns]
    formula["3_options_by_n"] = {n: {"paths": p, "scenes": s, "scenes_merge2": m} for o, n, p, s, m in num if o == 3}

    u = c.make_u(2896); un = {}
    v3 = 100 * (c.last_part(a, readers(a, scenes_read(a, choose(u, opts=3)))) == 0).mean(1); v2 = 100 * (c.last_part(b, readers(b, scenes_read(b, choose(u)))) == 0).mean(1)
    un["counted_1000"] = {"3x6": B(v3), "2x10": B(v2), "diff_points": B(v2 - v3), "3x6_scenes": B(v3 / 100 * 729, 2), "2x10_scenes": B(v2 / 100 * 1024, 2)}
    f = lambda z, p: 100 * (1 - 1 / z) ** p
    un["formula"] = {p: {"3x6": R(f(729, p), 4), "2x10": R(f(1024, p), 4)} for p in PEOPLE}
    Wa, Wb = scene_length(a, seed=2896).sum(1), scene_length(b, seed=2896).sum(1)
    chars = {"3x6": B(Wa, 1), "2x10": B(Wb, 1), "ratio": RB(Wb, Wa)}
    dump("a2896_main.json", {"field_check": fc, "formula": formula, "unread_last": un, "chars": chars})
    wcsv(RES / "merge_every.csv", ["merge_every", "paths_3x6", "paths_2x10", "scenes_3x6", "scenes_2x10", "ratio_scenes", "last_3x6", "last_2x10"], rows)
    wcsv(RES / "number_of_choices.csv", ["options", "choices", "paths", "scenes_never_merge", "scenes_merge_every_2"], num)
    wcsv(DATA / "runs_unread_last.csv", ["run", "unread_pct_3x6", "unread_pct_2x10"], [[i + 1, R(p, 4), R(q, 4)] for i, (p, q) in enumerate(zip(v3, v2))])

    L3, L2 = "3通りを6回", "2通りを10回"
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(2)
    for off, s, col, lab in ((-.18, a, BLUE, L3), (.18, b, ORANGE, L2)):
        y = [s["paths"], s["total"]]; ax.bar(x + off, y, .34, color=col, label=lab)
        for i in x:
            ax.text(i + off, y[i] + 30, f"{y[i]:,}", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["たどれる道の数", "書く場面の数"]); ax.set_ylim(0, 2350); ax.set_yticks([0, 500, 1000, 1500, 2000]); ax.set_yticklabels(["0", "500", "1,000", "1,500", "2,000"]); ax.set_ylabel("道の数・場面の数"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("分かれたままなら、道も書く場面も2通り10回が多い"); save(fig, "a2896_paths_and_scenes.png", SRC + "　（式どおりの値）")

    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(4); q = [ev[1], ev[2], ev[3], formula]
    for off, key, col, lab in ((-.18, "3x6", BLUE, L3), (.18, "2x10", ORANGE, L2)):
        y = [z[key]["scenes"] for z in q]; ax.bar(x + off, y, .34, color=col, label=lab)
        for i in x:
            ax.text(i + off, y[i] * 1.08, f"{y[i]:,}", ha="center", fontsize=10)
    ax.set_yscale("log"); ax.set_ylim(10, 4000); ax.set_yticks([10, 100, 1000]); ax.set_yticklabels(["10", "100", "1,000"]); ax.set_xticks(x); ax.set_xticklabels(["1回ごとに合流", "2回ごとに合流", "3回ごとに合流", "分かれたまま"])
    ax.set_ylabel("書く場面の数（1目盛りで10倍）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("2回・3回ごとに合流すると、3通り6回のほうが多く書く"); save(fig, "a2896_scenes_by_merge.png", SRC + "　（式どおりの値。縦の目盛りは10から）")

    fig, ax = plt.subplots(figsize=(8, 4.4)); xs = np.unique(np.round(np.logspace(2, 4, 60)).astype(int))
    for z, col, lab, v, dx, ha in ((1024, ORANGE, L2 + "（最後の場面1,024）", v2, 1.06, "left"), (729, BLUE, L3 + "（最後の場面729）", v3, .94, "right")):
        ax.plot(xs, [f(z, p) for p in xs], color=col, lw=1.8, label=lab); m = v.mean(); ax.plot([1000], [m], "o", color=col, ms=7); ax.text(1000 * dx, m + (1.5 if ha == "left" else -1.5), f"{R(m, 1):.1f}%", ha=ha, va="bottom" if ha == "left" else "top", fontsize=10)
    ax.set_xscale("log"); ax.set_xticks([100, 300, 1000, 3000, 10000]); ax.set_xticklabels(["100人", "300人", "1,000人", "3,000人", "10,000人"]); ax.minorticks_off(); ax.set_ylim(0, 100); ax.set_xlabel("1回ずつ遊んだ人の数"); ax.set_ylabel("だれにも読まれない最後の場面（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("最後の場面が少ない3通り6回のほうが、読まれない割合は小さい"); save(fig, "a2896_unread_last.png", SRC + "　線は式、点は数えた値（1,000人）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
