"""3917 同じ色が隣り合わない輪のひもが切れて玉をなくし、残りをつなぎ直すと、同じ色が隣り合うのは何%か（玉の輪の並べ方）

もとの輪は、同じ色が隣り合わない804通りの並びを同じ割合で。なくし方も全部を同じ割合で数える（12個は数え上げ）。
"""
import csv, itertools, json
import numpy as np
from common import *

NO = 3917
SRC = "出典：作成者が置いた架空のデータ（記事3917）"
TIMES, REMAKES, KS = 40_000, 5, range(1, 7)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        w.writerows([{k: (round_half_up(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def no_same_rows(counts=COUNTS):
    a = all_rows(counts); return a[same_next(a) == 0]


def losses(n, k, block):
    """なくす場所の組の全部。block なら続いた k 個"""
    return [tuple((s + j) % n for j in range(k)) for s in range(n)] if block else list(itertools.combinations(range(n), k))


def groups(d, n):
    """なくした場所が、輪の上でいくつの固まりに分かれているか"""
    return sum((v + 1) % n not in d for v in d)


def drop(x, d):
    """d の場所をなくしてつなぎ直した輪の、同じ色の隣の数"""
    return same_next(np.delete(x, list(d), 1))


def rates(x, k, block):
    """並びごとの、同じ色の隣ができるなくし方の割合と、同じ色の隣の数の平均"""
    b = np.stack([drop(x, d) for d in losses(x.shape[1], k, block)], 1)
    return (b > 0).mean(1), b.mean(1)


def by_string(x, k, block):
    """別の書き方：文字列だけで数え直す"""
    hit = tot = 0
    for r in x:
        s = "".join(map(str, r))
        for d in losses(len(s), k, block):
            t = "".join(c for i, c in enumerate(s) if i not in d); tot += 1; hit += any(t[i] == t[i - 1] for i in range(len(t)))
    return hit / tot * 100


def drawn(rng, g):
    """1本ずつ引いて照らす。続いた・ばらばらの順に、2・3・4個"""
    x = g[rng.integers(0, len(g), TIMES)]; out = {}
    for k in (2, 3, 4):
        s = rng.integers(0, 12, TIMES)[:, None]; y = np.take_along_axis(x, (s + np.arange(12 - k)) % 12, 1)
        z = np.sort(np.argsort(rng.random((TIMES, 12)), 1)[:, :12 - k], 1)
        out[f"block_{k}"] = [v * 100 for v in mean_band(same_next(y) > 0)]
        out[f"scatter_{k}"] = [v * 100 for v in mean_band(same_next(np.take_along_axis(x, z, 1)) > 0)]
    return out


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
    g = no_same_rows(); first, size = kinds(g); rows = []; per = {}
    for k in KS:
        (a, am), (b, bm) = rates(g, k, True), rates(g, k, False); per[k] = (a, b)
        rows.append({"lost": k, "block_pct": a.mean() * 100, "scatter_pct": b.mean() * 100, "block_mean_places": am.mean(), "scatter_mean_places": bm.mean(),
                     "block_pct_by_kind": a[first].mean() * 100, "scatter_pct_by_kind": b[first].mean() * 100,
                     "same_colour_at_distance_pct": float((g == np.roll(g, k + 1, 1)).mean() * 100),
                     "kinds_block_more": int((a[first] > b[first] + 1e-12).sum()), "kinds_equal": int((np.abs(a - b)[first] < 1e-12).sum()), "rows_block_more_pct": float((a > b + 1e-12).mean() * 100)})
    out["main"] = {"rings": len(g), "kinds": len(first), "by_lost": rows}
    out["by_string"] = {f"{'block' if q else 'scatter'}_{k}": by_string(g, k, q) for k in (2, 3, 4) for q in (True, False)}

    part = []                                         # ばらばらのうち、いくつの固まりに分かれたか
    for k in (2, 3, 4):
        D = losses(12, k, False); m = np.array([groups(d, 12) for d in D]); h = np.array([(drop(g, d) > 0).mean() for d in D]); c = np.array([drop(g, d).mean() for d in D])
        for q in range(1, k + 1):
            part.append({"lost": k, "groups": q, "ways": int((m == q).sum()), "ways_pct": float((m == q).mean() * 100), "same_pct": float(h[m == q].mean() * 100), "mean_places": float(c[m == q].mean())})
    out["groups"] = part

    sample = {"赤白青×4": [0, 1, 2] * 4, "赤白青白＋赤青赤白＋青赤青白": [0, 1, 2, 1, 0, 2, 0, 1, 2, 0, 2, 1]}
    out["examples"] = {nm: {f"{'block' if q else 'scatter'}_{k}": float(rates(np.array([x], np.int8), k, q)[0][0] * 100) for k in (2, 3, 4) for q in (True, False)} for nm, x in sample.items()}

    place = []                                        # 個数の配り方と色の数
    for nm, cnt in (("4・4・4個（主な場）", COUNTS), ("5・4・3個", (5, 4, 3)), ("5・5・2個", (5, 5, 2)), ("6・4・2個", (6, 4, 2)), ("6・3・3個", (6, 3, 3)), ("2色6個ずつ", (6, 6)), ("4色3個ずつ", (3, 3, 3, 3))):
        x = no_same_rows(cnt); r = {"counts": nm, "rows": len(x)}
        for k in (2, 3, 4):
            r[f"block_{k}"], r[f"scatter_{k}"] = float(rates(x, k, True)[0].mean() * 100), float(rates(x, k, False)[0].mean() * 100)
        place.append(r)
    out["places"] = place
    longer = []
    for q in range(REMAKES + 1):                      # 24個の輪（20,000本を引く）。続いた玉は24の始まりを全部、ばらばらは1本に1回
        rng = np.random.default_rng([NO, 24, q]); x = long_rings(rng, 20_000, (8, 8, 8)); r = {"remake": q, "same_next_max": int(same_next(x).max())}
        for k in (2, 3, 4):
            r[f"block_{k}"] = [v * 100 for v in mean_band((x == np.roll(x, k + 1, 1)).mean(1))]
            z = np.sort(np.argsort(rng.random(x.shape), 1)[:, :24 - k], 1); r[f"scatter_{k}"] = [v * 100 for v in mean_band(same_next(np.take_along_axis(x, z, 1)) > 0)]
        longer.append(r)
    out["ring_24"] = longer
    out["drawn"] = [drawn(np.random.default_rng([NO, q]), g) for q in range(REMAKES + 1)]
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_lost.csv", rows); write_csv(RES / "groups.csv", part); write_csv(RES / "places.csv", place)
    write_csv(DATA / "kinds.csv", [{"kind": i + 1, "ring": "".join(NAMES[c] for c in g[f]), "rows": int(size[i]), **{f"{nm}_{k}_pct": float(per[k][j][f] * 100) for k in (2, 3, 4) for j, nm in enumerate(("block", "scatter"))}} for i, f in enumerate(first)])

    # 図1：なくした個数ごと
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); t = np.arange(1, 7)
    for key, col, off, lab in (("block_pct", GREEN, -.2, "続いた玉をなくす"), ("scatter_pct", LIGHT, .2, "ばらばらになくす")):
        v = [r[key] for r in rows]; ax.bar(t + off, v, .38, color=col, label=lab)
        for i, w in zip(t, v): ax.text(i + off, w + 1, f"{round_half_up(w, 1)}", ha="center", fontsize=9)
    ax.set_xticks(t); ax.set_xticklabels([f"{k}個" for k in t]); ax.set_ylim(0, 92); ax.set_xlabel("なくした玉の数"); ax.set_ylabel("つなぎ直した輪に同じ色の隣がある割合（%）")
    ax.legend(frameon=False, loc="upper left", ncol=2); ax.set_title("続いた玉なら3割前後のまま、ばらばらなら増えていく（3色4個ずつ）")
    save(fig, "a3917_by_lost.png", SRC + "。同じ色が隣り合わない804通りの並びと、なくし方の全部を数えた")

    # 図2：輪の絵（もと・続いた3個・ばらばら3個）
    x = np.array(sample["赤白青白＋赤青赤白＋青赤青白"], np.int8); fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.9))
    pick = [(1, 2, 3), (1, 5, 9)]; draw_ring(axes[0], x, "もとの輪（12個）\n同じ色の隣は0か所")
    for ax, d, nm in zip(axes[1:], pick, ("続いた3個をなくす", "ばらばらの3個をなくす")):
        y = np.delete(x, d); s = [i for i in range(len(y)) if y[i] == y[i - 1]]
        draw_ring(ax, y, f"{nm}（場所{'・'.join(map(str, d))}）\n同じ色の隣は{len(s)}か所", mark=sorted({j % len(y) for i in s for j in (i, i - 1)}))
    fig.subplots_adjust(wspace=.05); save(fig, "a3917_rings.png", SRC + "。場所0が真上、右回り。縁の太い玉が、同じ色で隣り合った玉。結果の違いが見える例を選んだ", y=0.12)

    # 図3：41種類ごと
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4), sharey=True)
    for ax, k in zip(axes, (2, 3, 4)):
        a, b = per[k][0][first] * 100, per[k][1][first] * 100
        u, c = np.unique(np.round(np.stack([b, a], 1), 6), axis=0, return_counts=True)
        ax.plot([0, 105], [0, 105], ":", color=INK, lw=1); ax.scatter(u[:, 0], u[:, 1], s=26 * c, color=PURPLE, alpha=.75, clip_on=False, zorder=3)
        ax.set_xlim(0, 105); ax.set_ylim(0, 105); ax.set_title(f"{k}個なくす", fontsize=12); ax.set_xlabel("ばらばらのとき（%）")
    axes[0].set_ylabel("続いた玉のとき（%）"); axes[1].text(4, 97, "点線より上の輪は、\n続いた玉の方が多い", fontsize=9, va="top")
    fig.suptitle("41種類の1つずつでは、続いた玉をなくす方が多くなる輪もある", y=1.0, fontsize=13); save(fig, "a3917_by_kind.png", SRC + "。同じ色の隣ができる割合を、種類ごとに数えた。点が大きいほど、同じ値の種類が多い")


if __name__ == "__main__":
    main()
