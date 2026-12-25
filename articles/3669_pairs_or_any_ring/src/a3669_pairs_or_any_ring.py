"""3669 50人が1品ずつ持ち寄り、ほしい品を3つずつ書くとき、2人どうしの取りかえだけの会と、どんな長さの輪でもよい会とで、取りかえられる人は何%と何%なのか？（ほしい物の交換会）

共通の場（場の種3669）のほしい品をそのまま使う。この場面だけの乱数は引かない。
同じ会を2通りの決まりで組み、取りかえられた人の割合と、だれかがほしいと書いた品の割合（輪の上限）を並べる。
"""
import itertools
import json
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (draw_wants, hot_items, best_any, best_short, rings_of, short_rings, people_in, field_check, rounded, FIELD_EXPECTED,
                    mean_band, ratio_band, q_inv, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3669）。50人が1品ずつ持ち寄る架空の会（乱数の種 3669）"
REDO = range(366901, 366906)


def r4(v): return round_half_up(v, 4)
def band(v): return [r4(t) for t in mean_band(v)]
def rband(a, b): return [r4(t) for t in ratio_band(a, b)]
def two(w): return people_in(best_short(w, 2))
def any_ring(w): return people_in(rings_of(best_any(w)))
def spread(rows, key): return [min(r[key] for r in rows), max(r[key] for r in rows)]


def wcsv(path, rows):
    """値・幅の下・幅の上の3つが並んだ所は、_low・_high の列に分けて書く"""
    flat = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list): o[k], o[k + "_low"], o[k + "_high"] = v
            else: o[k] = v
        flat.append(o)
    with open(path, "w", encoding="utf-8") as f:
        ks = list(flat[0]); f.write(",".join(ks) + "\n")
        for x in flat:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def bar_line(ax, x, b):
    """幅の線"""
    ax.plot([x, x], b[1:], color=INK, lw=1.3)


def check_field(out):
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    assert out["field_check"]["all_equal"]


NAMES = {"base": "主な場", "hot40": "人気の2割に票の40%", "hot60": "人気の2割に票の60%", "wants2": "書く数2つ", "wants4": "書く数4つ",
         "people30": "30人", "people100": "100人", "vary": "書く数が1〜5でばらつく", "circles": "好みの組が2つ"}


def field(kind="base", seed=3669):
    """置き方ごとの、ほしい品の一覧（会のリスト）。主な場から1つだけ変える"""
    if kind == "hot40": return draw_wants(seed, share=.4)
    if kind == "hot60": return draw_wants(seed, share=.6)
    if kind == "wants2": return draw_wants(seed, top=2)
    if kind == "wants4": return draw_wants(seed, top=4)
    if kind == "people30": return draw_wants(seed, people=30)
    if kind == "people100": return draw_wants(seed, 300, 100)
    if kind == "vary":            # 書く数が人ごとに1〜5（平均3）
        w = draw_wants(seed, top=5); k = np.random.default_rng([seed, 2]).integers(1, 6, w.shape[:2])
        return [[row[:m] for row, m in zip(a, b)] for a, b in zip(w.tolist(), k)]
    if kind == "circles":         # 25人ずつ2つの組。自分の組の品を9倍選びやすい
        g = np.random.default_rng([seed, 3]).random((1000, 50)).argsort(1).argsort(1) % 2
        wait = -np.log1p(-np.random.default_rng([seed, 0, 50]).random((1000, 50, 50)))
        wait /= np.where(g[:, :, None] == g[:, None, :], 9., 1.)
        wait[:, np.arange(50), np.arange(50)] = np.inf
        return np.argsort(wait, 2, kind="stable")[:, :, :3]
    return draw_wants(seed)


def small_check(limit, share=None, fairs=100):
    """7人の会で、5,040通りの並べ方を全部調べた答えと照らす。返り値：合った会の数"""
    perms = np.array(list(itertools.permutations(range(7)))); me = np.arange(7); moved = perms != me
    good = np.ones(len(perms), bool)
    if limit:                     # 輪の長さが limit 人までの並べ方だけを残す
        step, size = perms.copy(), np.where(perms == me, 1, 0)
        for k in range(2, 8):
            step = np.take_along_axis(perms, step, 1); size = np.where((size == 0) & (step == me), k, size)
        good = size.max(1) <= limit
    hit = 0
    for w in draw_wants(3669, fairs, 7, 3, share):
        ok = np.eye(7, dtype=bool); ok[np.repeat(me, 3), w.ravel()] = True
        best = int(moved[good & ok[me, perms].all(1)].sum(1).max())
        hit += best == (people_in(best_short(w, limit)) if limit else any_ring(w))
    return hit


def count(W, detail=False):
    """会ごとに、2人だけ・どんな長さの輪でも・書かれた品の数を数える"""
    n = len(W[0]); a = np.array([two(w) for w in W]); rings = [rings_of(best_any(w)) for w in W]
    b = np.array([people_in(r) for r in rings]); wanted = np.array([len({int(j) for r in w for j in r}) for w in W])
    o = {"two_pct": band(a / n * 100), "any_pct": band(b / n * 100), "wanted_pct": band(wanted / n * 100), "any_over_two": rband(b, a),
         "two_people": band(a), "any_people": band(b)}
    return (o, a, b, wanted, rings) if detail else o


def draw_rings(ax, rings, places, left_y, color, title):
    """輪を1つずつ、渡す順に並べた円でかく。places は輪ごとの（中心の横・縦・半径）。取りかえられない人は下に並べる"""
    def person(x, y, p, on):
        ax.text(x, y, str(p + 1), ha="center", va="center", fontsize=8, color="white" if on else INK, zorder=6,
                bbox=dict(boxstyle="circle,pad=.28", fc=color if on else "white", ec=color if on else GRAY, lw=1.2))
    for ring, (cx, cy, r) in zip(rings, places):
        order = ring[::-1]; n = len(order); t = np.pi / 2 - 2 * np.pi * np.arange(n) / n      # 前の人の品が、時計回りで次の人へ渡る
        x, y = cx + r * np.cos(t), cy + r * np.sin(t)
        for k in range(n):
            m = (k + 1) % n
            ax.annotate("", (x[m], y[m]), (x[k], y[k]), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, shrinkA=9, shrinkB=9, mutation_scale=9, connectionstyle=f"arc3,rad={-.25 if n == 2 else 0}"))
        for k in range(n): person(x[k], y[k], order[k], True)
        ax.text(cx, cy if n > 2 else cy - r - .17, f"{n}人" if n < 10 else f"外側の輪は{n}人", ha="center", va="center", fontsize=9.5, color=INK)
    inside = {p for r in rings for p in r}; out = [p for p in range(50) if p not in inside]
    for k, p in enumerate(out): person(-1.2 + .2 * (k % 13), left_y - .2 * (k // 13), p, False)
    ax.text(-1.28, left_y + .19, f"取りかえられない{len(out)}人", fontsize=9.5, color=INK)
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.75, 1.3); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=12)


def main():
    out = {}; check_field(out)
    W = field(); o, a, b, wanted, rings = count(W, True)
    size = [sorted(map(len, r), reverse=True) for r in rings]
    o.update({"two_q10_q90": [int(q_inv(a, .1)), int(q_inv(a, .9))], "two_zero_fairs": int((a == 0).sum()), "two_max": int(a.max()),
              "any_q10_q90": [int(q_inv(b, .1)), int(q_inv(b, .9))], "any_min": int(b.min()), "any_max": int(b.max()),
              "fairs_at_ceiling": int((b == wanted).sum()), "fairs_two_not_less": int((a >= b).sum()), "wanted_formula_pct": r4(100 * (1 - (1 - 3 / 49) ** 49)),
              "rings_per_fair": band([len(s) for s in size]), "longest_ring": band([s[0] for s in size]), "unwanted_items": band(50 - wanted),
              "wanted_but_left": band(wanted - b)})
    out["main"] = o
    out["fair1"] = {"pairs": [[p + 1 for p in r] for r in best_short(W[0], 2)], "rings": [[p + 1 for p in r] for r in rings[0]], "wanted_items": int(wanted[0])}
    out["small_check_100_fairs"] = {"two": small_check(2), "any": small_check(None)}

    runs = [{"seed": s, **count(field(seed=s))} for s in REDO]
    ks = ("two_pct", "any_pct", "any_over_two", "wanted_pct", "two_people", "any_people")
    out["remake"] = {"runs": [{"seed": r["seed"], **{k: r[k][0] for k in ks}} for r in runs]}
    out["remake"]["range"] = {k: spread(out["remake"]["runs"], k) for k in ks}
    cases = [{"case": NAMES[k], "fairs": 300 if k == "people100" else 1000, **(count(field(k)) if k != "base" else {x: o[x] for x in ks})} for k in NAMES]
    cases = [{k: r[k] for k in ("case", "fairs") + ks} for r in cases]
    out["cases"] = cases; wcsv(RES / "cases.csv", cases)
    wcsv(DATA / "per_fair.csv", [{"fair": i + 1, "two_people": int(a[i]), "any_people": int(b[i]), "wanted_items": int(wanted[i]), "longest_ring": size[i][0], "rings": len(size[i])} for i in range(1000)])

    # ---- 図1：1回目の会 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.4)); big = sorted(rings[0], key=len, reverse=True)
    draw_rings(axes[0], best_short(W[0], 2), [(x, y, .2) for y in (.85, .1) for x in (-.85, 0, .85)], -.75, BLUE, f"2人の組だけ：6つの組で{a[0]}人")
    draw_rings(axes[1], big, [(0, 0, 1.18), (-.43, .4, .25), (.43, .4, .25), (-.4, -.42, .23), (.42, -.36, .2)], -1.6, ORANGE, f"どんな長さの輪でも：5つの輪で{b[0]}人")
    assert len(big) == 5 and len(best_short(W[0], 2)) == 6
    axes[0].plot([], [], "o", ms=8, color=BLUE, label="取りかえられた人（2人の組だけ）"); axes[0].plot([], [], "o", ms=8, color=ORANGE, label="取りかえられた人（どんな長さの輪でも）")
    axes[0].plot([], [], "o", ms=8, mfc="white", mec=GRAY, label="取りかえられない人")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, .02))
    fig.suptitle("1回目の会。数字は人の番号、矢印は品が渡る向き", y=.98, fontsize=13)
    save(fig, "a3669_first_fair.png", SRC + "の1回目。輪の形は、同じ人数の組み方のうちの1つ", y=.01)

    # ---- 図2：会ごとの人数 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); x = np.arange(51)
    ax.bar(x, np.bincount(a, minlength=51), width=.85, color=BLUE, label=f"2人の組だけ（平均{o['two_people'][0]}人）")
    ax.bar(x, np.bincount(b, minlength=51), width=.85, color=ORANGE, label=f"どんな長さの輪でも（平均{o['any_people'][0]}人）")
    ax.axvline(wanted.mean(), color=INK, ls=":", lw=1.6, label=f"だれかがほしいと書いた品の数（平均{r4(wanted.mean())}品）")
    ax.set_xlim(-1, 51); ax.set_xlabel("1回の会で取りかえられた人（50人のうち）"); ax.set_ylabel("会の数（1,000回のうち）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center"); ax.set_title("2人の組だけの会と輪の会は、1,000回とも離れている")
    save(fig, "a3669_each_fair.png", SRC + "、1,000回")

    # ---- 図3：置き方を変える ----
    fig, ax = plt.subplots(figsize=(9.6, 5)); y = np.arange(len(cases))[::-1]; h = .36
    for d, k, col, lab in ((h / 2, "two_pct", BLUE, "2人の組だけ"), (-h / 2, "any_pct", ORANGE, "どんな長さの輪でも")):
        ax.barh(y + d, [r[k][0] for r in cases], height=h, color=col, label=lab)
        for yi, r in zip(y, cases):
            ax.plot(r[k][1:], [yi + d] * 2, color=INK, lw=1.3); ax.text(*((r[k][2] + .8, yi + d) if d > 0 else (r[k][1] - 1, yi + d)), f"{round_half_up(r[k][0], 1)}%", va="center", ha="left" if d > 0 else "right", color=INK if d > 0 else "white", fontsize=9)
    for k, d in (("two_pct", h / 2), ("any_pct", -h / 2)):
        ax.plot([r[k][0] for r in runs], [y[0] + d] * 5, "o", ms=3.5, color=GRAY, label="作り直し5通り" if d > 0 else None)
    for yi, r in zip(y, cases):
        ax.plot([r["wanted_pct"][0]] * 2, [yi - h, yi], color=INK, ls=":", lw=1.6, label="書かれた品の割合（輪の上限）" if yi == y[0] else None)
    ax.set_yticks(y); ax.set_yticklabels([r["case"] for r in cases]); ax.set_xlim(0, 102); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("取りかえられた人の割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(.42, -.12)); ax.set_title("置き方を1つずつ変えても、輪のほうが大きく上")
    save(fig, "a3669_cases.png", SRC + "。黒い線は平均の幅", y=-.06)
    (RES / "a3669_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
