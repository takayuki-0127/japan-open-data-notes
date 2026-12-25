"""3671 輪を3人までに限ると、取りかえられる人は、どんな長さの輪でもよいときの何割になるのか？（ほしい物の交換会）

共通の場（場の種3669）のほしい品をそのまま使う。この場面だけの乱数は引かない。
同じ会を、2人の組だけ・3人の輪まで・どんな長さの輪でもの3通りで組み、平均どうしの割り算で比べる。
"""
import itertools
import json
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (draw_wants, hot_items, best_any, best_short, rings_of, short_rings, people_in, field_check, rounded, FIELD_EXPECTED,
                    mean_band, ratio_band, q_inv, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3671）。50人が1品ずつ持ち寄る架空の会（乱数の種 3669）"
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
    n = len(W[0]); a = np.array([two(w) for w in W]); picked = [best_short(w, 3) for w in W]; t = np.array([people_in(r) for r in picked]); b = np.array([any_ring(w) for w in W])
    o = {"three_over_any": rband(t, b), "two_over_any": rband(a, b), "three_over_two": rband(t, a),
         "two_pct": band(a / n * 100), "three_pct": band(t / n * 100), "any_pct": band(b / n * 100)}
    return (o, a, t, b, picked) if detail else o


def main():
    out = {}; check_field(out)
    W = field(); o, a, t, b, picked = count(W, True); each = t / b
    pairs = np.array([len(short_rings(w, 2)) for w in W]); trios = np.array([len(short_rings(w, 3)) for w in W]) - pairs
    o.update({"two_people": band(a), "three_people": band(t), "any_people": band(b), "each_min": r4(each.min()), "each_max": r4(each.max()),
              "each_q10_q50_q90": [r4(q_inv(each, q)) for q in (.1, .5, .9)], "fairs_half_or_more": int((each >= .5).sum()), "fairs_three_not_less_than_any": int((t >= b).sum()),
              "fairs_three_not_more_than_two": int((t <= a).sum()), "possible_pairs": band(pairs), "possible_trios": band(trios), "possible_trios_formula": r4(50 * 49 * 48 / 3 * (3 / 49) ** 3), "possible_pairs_formula": r4(50 * 49 / 2 * (3 / 49) ** 2),
              "picked_pairs": band([sum(len(r) == 2 for r in p) for p in picked]), "picked_trios": band([sum(len(r) == 3 for r in p) for p in picked])})
    out["main"] = o
    out["small_check_100_fairs"] = {"three": small_check(3)}
    ks = ("three_over_any", "two_over_any", "three_over_two", "two_pct", "three_pct", "any_pct")
    redo = [{"seed": s, **{k: v[0] for k, v in count(field(seed=s)).items()}} for s in REDO]
    out["remake"] = {"runs": redo, "range": {k: spread(redo, k) for k in ks}}
    cases = [{"case": NAMES[k], "fairs": 300 if k == "people100" else 1000, **({x: o[x] for x in ks} if k == "base" else count(field(k)))} for k in NAMES]
    out["cases"] = cases; wcsv(RES / "cases.csv", cases)
    wcsv(DATA / "per_fair.csv", [{"fair": i + 1, "two_people": int(a[i]), "three_people": int(t[i]), "any_people": int(b[i]), "possible_pairs": int(pairs[i]), "possible_trios": int(trios[i])} for i in range(1000)])

    # ---- 図1：3通りの決まり ----
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for i, (k, col, nm) in enumerate((("two_pct", BLUE, "2人の組だけ"), ("three_pct", GREEN, "3人の輪まで"), ("any_pct", ORANGE, "どんな長さの輪でも"))):
        ax.bar(i, o[k][0], width=.58, color=col, label=nm); bar_line(ax, i, o[k])
        ax.plot([i + .18] * 5, [r[k] for r in redo], "o", ms=3.5, color=GRAY, label="作り直し5通り" if i == 2 else None)
        ax.text(i, o[k][2] + 2, f"{round_half_up(o[k][0], 1)}%", ha="center", fontsize=11)
    ax.text(1, o["three_pct"][0] / 2, f"輪に限りがない\nときの{round_half_up(o['three_over_any'][0] * 10, 1)}割", ha="center", va="center", color="white", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(["2人の組だけ", "3人の輪まで", "どんな長さの輪でも"]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("取りかえられた人の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2); ax.set_title("3人の輪まで許すと、2人の組だけと限りなしの間に入る")
    save(fig, "a3671_three_rules.png", SRC + "、1,000回。黒い線は平均の幅")

    # ---- 図2：会ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); bins = np.arange(.15, .7501, .025)
    assert each.min() >= .15 and each.max() < .75
    ax.hist(each * 10, bins=bins * 10, color=LIGHT, edgecolor="white", label="会1回ずつ"); ax.axvline(o["three_over_any"][0] * 10, color=GREEN, lw=2.2, label=f"平均どうしの割り算 {round_half_up(o['three_over_any'][0] * 10, 2)}割")
    ax.axvline(5, color=INK, ls=":", lw=1.4, label="5割"); ax.set_xlabel("3人の輪までの人数は、どんな長さの輪でもよいときの何割か（割）"); ax.set_ylabel("会の数（1,000回のうち）")
    ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("会1回ずつでは、2割に届かない回から7割を超える回まである")
    save(fig, "a3671_each_fair.png", SRC + "、1,000回")

    # ---- 図3：置き方を変える ----
    rr = cases; y = np.arange(len(rr))[::-1]; fig, ax = plt.subplots(figsize=(8.8, 4.7))
    ax.barh(y, [r["three_over_any"][0] * 10 for r in rr], height=.62, color=[GREEN] + [GRAY] * 8)
    ax.bar(0, 0, color=GREEN, label="主な場"); ax.bar(0, 0, color=GRAY, label="置き方を1つ変えた場")
    for yi, r in zip(y, rr):
        v = r["three_over_any"]; ax.plot([v[1] * 10, v[2] * 10], [yi] * 2, color=INK, lw=1.3); ax.text(v[2] * 10 + .1, yi, f"{round_half_up(v[0] * 10, 1)}割", va="center", fontsize=10)
    ax.set_yticks(y); ax.set_yticklabels([r["case"] for r in rr]); ax.set_xlim(0, 10); ax.set_ylim(-.6, 8.6); ax.set_xlabel("3人の輪までの人数は、どんな長さの輪でもよいときの何割か（割）")
    ax.legend(frameon=False, fontsize=9.5, loc="center right"); ax.set_title("人数と書く数で大きく動き、人気の偏りではあまり動かない")
    save(fig, "a3671_cases.png", SRC + "。黒い線は幅")
    (RES / "a3671_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
