"""3918 12個の輪を真ん中で切って6個ずつの2つの輪に作り直すと、どちらにも3色が2個ずつ入るのは何%か（玉の輪の並べ方）

向かい合う2か所を切る。切り方は6通り。もとはでたらめな輪（34,650通りの並びを同じ割合で）。12個は数え上げ。
"""
import csv, itertools, json
from math import comb
import numpy as np
from common import *

NO = 3918
SRC = "出典：作成者が置いた架空のデータ（記事3918）"
TIMES, REMAKES = 40_000, 5


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        w.writerows([{k: (round_half_up(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def cuts(x):
    """切り方ごとに、2つの輪へどの色も半分ずつ入るか（行×切り方）"""
    n = x.shape[1]; h = n // 2; ok = np.ones((len(x), h), bool)
    for c in range(int(x.max()) + 1):
        s = np.cumsum(np.concatenate([x, x[:, :h]], 1) == c, axis=1, dtype=np.int16); s = np.concatenate([np.zeros((len(x), 1), np.int16), s], 1)
        ok &= 2 * (s[:, h:n] - s[:, :h]) == s[:, [n]]
    return ok


def apart(x):
    """切り方ごとに、作り直した2つの輪のどちらにも同じ色の隣がないか"""
    h = x.shape[1] // 2
    return np.stack([(same_next(np.roll(x, -k, 1)[:, :h]) == 0) & (same_next(np.roll(x, -k, 1)[:, h:]) == 0) for k in range(h)], 1)


def pairs_all():
    """6色2個ずつ：12か所を2つずつ組にする10,395通りを全部。組の両方が別の輪に入れば、その色は半分ずつ"""
    out = []

    def go(left, p):
        if not left:
            out.append(p); return
        for j in left[1:]:
            go([v for v in left[1:] if v != j], p + [(left[0], j)])
    go(list(range(12)), [])
    m = np.array(out); half = lambda k: ((m - k) % 12) < 6
    return np.stack([(half(k)[:, :, 0] != half(k)[:, :, 1]).all(1) for k in range(6)], 1)


def pct(z):
    return float(np.mean(z) * 100)


def formula(counts):
    r = 1
    for c in counts:
        r *= comb(c, c // 2)
    return r / comb(sum(counts), sum(counts) // 2) * 100


def by_string(rows):
    """別の書き方：文字列だけで数え直す"""
    one = any_ = 0
    for r in rows:
        s = "".join(map(str, r)); ok = [all((s + s)[k:k + 6].count(c) == 2 for c in "012") for k in range(6)]; one += ok[0]; any_ += any(ok)
    return {"fixed_rows": one, "chosen_rows": any_}


def long_rings(rng, times, counts):
    """数え足しの表から、同じ色が隣り合わない輪を1個ずつ同じ割合で引く"""
    from functools import lru_cache
    c, n = len(counts), sum(counts)

    @lru_cache(None)
    def g(left, last, first):
        return int(last != first) if sum(left) == 0 else sum(g(left[:k] + (left[k] - 1,) + left[k + 1:], k, first) for k in range(c) if left[k] and k != last)
    shape = tuple(v + 1 for v in counts); P = np.zeros((c, c) + shape + (c,))
    for s in range(c):
        for last in range(c):
            for left in np.ndindex(shape):
                w = g(left, last, s)
                if w and sum(left):
                    P[(s, last) + left] = np.cumsum([g(left[:k] + (left[k] - 1,) + left[k + 1:], k, s) / w if left[k] and k != last else 0 for k in range(c)])
    u = rng.random((times, n)); t = np.arange(times); s = (u[:, 0] * c).astype(int)
    left = np.tile(counts, (times, 1)); left[t, s] -= 1; last = s.copy(); out = np.zeros((times, n), np.int8); out[:, 0] = s
    for j in range(1, n):
        q = P[(s, last) + tuple(left.T)]; k = (q > (u[:, j] * q[:, -1])[:, None]).argmax(1)
        left[t, k] -= 1; last = k; out[:, j] = k
    return out


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    a = all_rows(); q = cuts(a); first, size = kinds(a); near = same_next(a); g = near == 0; m = q.sum(1)
    see = [{"places_seen": k, "pct": pct(q[:, :k].any(1)), "if_independent_pct": float((1 - (1 - q[:, 0].mean()) ** k) * 100)} for k in range(1, 7)]
    out["main"] = {"rows": len(a), "fixed_pct": pct(q[:, 0]), "formula_pct": formula(COUNTS), "chosen_pct": pct(q.any(1)), "chosen_rows": int(q.any(1).sum()), "chosen_pct_by_kind": pct(q[first].any(1)),
                   "never_kinds": int((~q[first].any(1)).sum()), "kinds": len(first), "seen": see,
                   "good_cuts": [{"good_cuts": k, "rows": int((m == k).sum()), "rows_pct": pct(m == k), "kinds": int((m[first] == k).sum())} for k in range(7)], "by_string": by_string(a)}
    run = longest_run(a)
    out["by_same_next"] = [{"same_next": k, "rows": int((near == k).sum()), "fixed_pct": pct(q[near == k][:, 0]), "chosen_pct": pct(q[near == k].any(1))} for k in range(int(near.max()) + 1)]
    out["by_longest_run"] = [{"longest_run": k, "rows": int((run == k).sum()), "fixed_pct": pct(q[run == k][:, 0]), "chosen_pct": pct(q[run == k].any(1))} for k in range(1, 5)]
    ok = apart(a[g]); both = ok & q[g]
    out["from_no_same"] = {"rows": int(g.sum()), "fixed_pct": pct(q[g][:, 0]), "chosen_pct": pct(q[g].any(1)), "min_good_cuts": int(m[g].min()), "apart_fixed_pct": pct(ok[:, 0]), "apart_chosen_pct": pct(ok.any(1)), "both_fixed_pct": pct(both[:, 0]), "both_chosen_pct": pct(both.any(1))}

    place = [{"counts": "4・4・4個（主な場）", "fixed_pct": pct(q[:, 0]), "chosen_pct": pct(q.any(1)), "formula_pct": formula(COUNTS)}]
    for nm, cnt in (("6・4・2個", (6, 4, 2)), ("2色6個ずつ", (6, 6)), ("4・4・2・2個", (4, 4, 2, 2))):
        c = cuts(all_rows(cnt)); place.append({"counts": nm, "fixed_pct": pct(c[:, 0]), "chosen_pct": pct(c.any(1)), "formula_pct": formula(cnt)})
    p6 = pairs_all(); place.append({"counts": "6色2個ずつ", "fixed_pct": pct(p6[:, 0]), "chosen_pct": pct(p6.any(1)), "formula_pct": formula((2,) * 6)}); out["places"] = place
    out["six_colours"] = {"pairings": len(p6), "chosen": int(p6.any(1).sum())}

    longer = []
    for n, reps in ((24, REMAKES + 1), (48, REMAKES + 1)):
        for s in range(reps):
            c = cuts(random_rows(np.random.default_rng([NO, n, s]), TIMES, (n // 3,) * 3))
            longer.append({"beads": n, "remake": s, "fixed": [v * 100 for v in mean_band(c[:, 0])], "chosen": [v * 100 for v in mean_band(c.any(1))], "formula_pct": formula((n // 3,) * 3)})
    out["longer"] = longer
    # 48個の決めた所の値が偶然で外れたのかを見る：新しい種3つ、24通りの切り方の全部の平均、文字列での数え直し
    more = []; rows48 = None
    for s in range(REMAKES + 4):
        x = random_rows(np.random.default_rng([NO, 48, s]), TIMES, (16, 16, 16)); c = cuts(x)
        more.append({"remake": s, "fixed": [v * 100 for v in mean_band(c[:, 0])], "chosen": [v * 100 for v in mean_band(c.any(1))], "all_24_cuts_mean_pct": pct(c)})
        if s == 0: rows48 = (x[:3000], c[:3000])
    text = [[all((t + t)[k:k + 24].count(z) == 8 for z in "012") for k in range(24)] for t in ("".join(map(str, r)) for r in rows48[0])]
    out["check_48"] = {"formula_pct": formula((16,) * 3), "seeds_0_to_8": more, "fixed_mean_of_9_pct": float(np.mean([m["fixed"][0] for m in more])), "all_24_cuts_mean_of_9_pct": float(np.mean([m["all_24_cuts_mean_pct"] for m in more])),
                       "by_string_rows": len(text), "by_string_all_equal": bool((np.array(text) == rows48[1]).all())}
    out["from_no_same_24"] = []
    for s in range(REMAKES + 1):
        c = cuts(long_rings(np.random.default_rng([NO, 24, s, 1]), 20_000, (8, 8, 8))); out["from_no_same_24"].append({"remake": s, "fixed": [v * 100 for v in mean_band(c[:, 0])], "chosen": [v * 100 for v in mean_band(c.any(1))]})
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "seen.csv", see); write_csv(RES / "by_same_next.csv", out["by_same_next"]); write_csv(RES / "places.csv", place)
    write_csv(DATA / "kinds.csv", [{"kind": i + 1, "ring": "".join(NAMES[c] for c in a[f]), "rows": int(size[i]), "same_next": int(near[f]), "good_cuts": int(m[f])} for i, f in enumerate(first)])

    # 図1：切る所を何か所まで見るか
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); t = np.arange(1, 7); v = [r["pct"] for r in see]
    ax.bar(t, v, .6, color=[LIGHT] + [GREEN] * 5)
    for i, w in zip(t, v): ax.text(i, w - 6.5, f"{round_half_up(w, 1)}", ha="center", fontsize=10)
    ax.plot(t, [r["if_independent_pct"] for r in see], "o:", color=INK, ms=4, lw=1, label="切り方が別々だと見た式"); ax.bar([0], [0], color=LIGHT, label="決めた1か所で切る"); ax.bar([0], [0], color=GREEN, label="見た中から切る所を選ぶ")
    ax.set_xlim(.4, 6.6); ax.set_xticks(t); ax.set_xticklabels([f"{k}通り" for k in t]); ax.set_ylim(0, 100); ax.set_xlabel("続けて見た切り方の数"); ax.set_ylabel("どちらの輪にも3色が2個ずつ入る割合（%）"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.set_title("切り方を1つずつ見ていくと、割合が上がる（でたらめな12個の輪）"); save(fig, "a3918_seen.png", SRC + "。34,650通りの並びを数え上げた")

    # 図2：輪の絵
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.9)); pick = [(int(np.flatnonzero((m == 0) & (near == 4))[0]), "合う切り方が0通り"), (int(np.flatnonzero((m == 1) & (near == 3))[0]), "合う切り方が1通り"), (int(np.flatnonzero((m == 6) & g)[0]), "どの切り方でも合う")]
    for ax, (r, nm) in zip(axes, pick):
        draw_ring(ax, a[r], f"{nm}\n同じ色の隣は{near[r]}か所")
        for k in np.flatnonzero(q[r]):
            z = np.pi / 2 - 2 * np.pi * (k - .5) / 12; ax.plot([-1.25 * np.cos(z), 1.25 * np.cos(z)], [-1.25 * np.sin(z), 1.25 * np.sin(z)], color=GREEN, lw=1.8, zorder=1)
    save(fig, "a3918_rings.png", SRC + "。場所0が真上、右回り。緑の線が、3色を2個ずつに分けられる切り方。条件に合う最初の並びを描いた", y=0.12)

    # 図3：同じ色の隣の数ごと
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); z = out["by_same_next"]; t = np.arange(len(z))
    ax.bar(t - .2, [r["fixed_pct"] for r in z], .38, color=LIGHT, label="決めた所で切る"); ax.bar(t + .2, [r["chosen_pct"] for r in z], .38, color=GREEN, label="6通りから選ぶ")
    for i, r in enumerate(z):
        for off, key in ((-.2, "fixed_pct"), (.2, "chosen_pct")): ax.text(i + off, r[key] + 1.5, f"{round_half_up(r[key], 1):g}", ha="center", fontsize=8)
    ax.set_xticks(t); ax.set_xticklabels([f"{r['same_next']}か所" for r in z]); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("もとの輪の、同じ色の隣の数"); ax.set_ylabel("3色が2個ずつ入る割合（%）"); ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title("同じ色の隣が多い輪は、切る所を選んでも分けにくい"); save(fig, "a3918_by_same_next.png", SRC + "。34,650通りの並びを、同じ色の隣の数で分けた")


if __name__ == "__main__":
    main()
