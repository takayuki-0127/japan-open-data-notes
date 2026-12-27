"""3920 輪の続く3個・4個・5個だけを見て、輪のどこなのかが1か所に決まる輪は、12個と24個の輪で何%ずつか（玉の輪の並べ方）

1か所に決まる輪＝続く L 個の見え方が、輪の全部の場所で違う輪。12個は34,650通りの数え上げ、24・48個はでたらめに引く。
"""
import csv, json
import numpy as np
from common import *

NO = 3920
SRC = "出典：作成者が置いた架空のデータ（記事3920）"
RINGS, CHUNK, REMAKES = 200_000, 20_000, 5


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        w.writerows([{k: (round_half_up(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def code(x, L, flip=False):
    """場所ごとの、続く L 個の見え方の番号（flip なら、逆から読んで同じものも同じ番号）"""
    n = x.shape[1]; z = np.concatenate([x, x[:, :L - 1]], 1).astype(np.int32); b = int(x.max()) + 1
    v = sum(z[:, j:j + n] * b ** j for j in range(L))
    return np.minimum(v, sum(z[:, j:j + n] * b ** (L - 1 - j) for j in range(L))) if flip else v


def told(x, L, flip=False):
    """輪ごとの、見え方がほかのどこにもない場所の数"""
    v = np.sort(code(x, L, flip), 1); e = v[:, 1:] == v[:, :-1]; no = np.zeros((len(v), 1), bool)
    return x.shape[1] - (np.concatenate([e, no], 1) | np.concatenate([no, e], 1)).sum(1)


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


def count(make, times, Ls, flips=(False, True)):
    """times 本を少しずつ作り、輪の割合（幅つき）と場所の割合を出す"""
    ring = {(L, f): 0 for L in Ls for f in flips}; place = dict(ring); n = 0
    for t in range(0, times, CHUNK):
        x = make(min(CHUNK, times - t)); n = x.shape[1]
        for key in ring:
            c = told(x, *key); ring[key] += int((c == n).sum()); place[key] += int(c.sum())
    out = []
    for L in Ls:
        r = {"seen": L}
        for f in flips:
            p = ring[L, f] / times; e = 1.96 * np.sqrt(p * (1 - p) / (times - 1)); nm = "unknown_" if f else ""
            r |= {nm + "rings": ring[L, f], nm + "ring_pct": [p * 100, (p - e) * 100, (p + e) * 100], nm + "place_pct": place[L, f] / times / n * 100}
        out.append(r)
    return out


def by_string(x, L, flip):
    """別の書き方：文字列と集まりだけで数え直す"""
    k = 0
    for r in x:
        s = "".join(map(str, r)); w = [(s + s)[i:i + L] for i in range(len(s))]; k += len({min(t, t[::-1]) if flip else t for t in w}) == len(s)
    return k


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    a = all_rows(); first, _ = kinds(a); g = same_next(a) == 0; t12 = []; dist = []
    for L in range(2, 10):
        u, v = told(a, L), told(a, L, True)
        t12.append({"seen": L, "patterns": 3 ** L, "rings": int((u == 12).sum()), "ring_pct": float((u == 12).mean() * 100), "place_pct": float(u.mean() / 12 * 100), "ring_pct_by_kind": float((u[first] == 12).mean() * 100),
                    "unknown_ring_pct": float((v == 12).mean() * 100), "unknown_place_pct": float(v.mean() / 12 * 100), "no_same_ring_pct": float((u[g] == 12).mean() * 100), "no_same_place_pct": float(u[g].mean() / 12 * 100)})
        dist += [{"beads": 12, "seen": L, "places_told": k, "rings_pct": float((u == k).mean() * 100)} for k in range(13)] if L in (3, 4, 5) else []
    out["ring_12"] = t12; out["ring_12_repeats_pct"] = float(repeats(a).mean() * 100); out["ring_12_mirror_pct"] = float(mirror(a).mean() * 100)
    three = lambda n: (n // 3,) * 3
    maker = lambda rng, cnt: (lambda t: random_rows(rng, t, cnt))
    out["ring_24"] = [{"remake": q, "by_seen": count(maker(np.random.default_rng([NO, 24, q]), three(24)), RINGS, (3, 4, 5, 6, 7, 8))} for q in range(REMAKES + 1)]
    part = [count(maker(np.random.default_rng([NO, 24, 200 + q]), three(24)), 100_000, (3,), (False,))[0]["rings"] for q in range(4)]
    out["ring_24_three_beads"] = {"rings": 400_000, "told": sum(part), "pct": sum(part) / 4000, "each_100000": part, "six_sets_rings": RINGS * (REMAKES + 1), "six_sets_told": sum(r["by_seen"][0]["rings"] for r in out["ring_24"])}
    out["ring_48"] = count(maker(np.random.default_rng([NO, 48, 0]), three(48)), RINGS, (4, 5, 6, 7, 8))
    out["counts"] = [{"counts": nm, "rings_drawn": RINGS, "by_seen": count(maker(np.random.default_rng([NO, 24, s]), cnt), RINGS, (3, 4, 5, 6))} for nm, cnt, s in (("4色6個ずつ", (6,) * 4, 60), ("2色12個ずつ", (12, 12), 61), ("10・8・6個", (10, 8, 6), 63), ("12・6・6個", (12, 6, 6), 64))]
    r = np.random.default_rng([NO, 24, 62]); out["no_same_24"] = count(lambda t: long_rings(r, t, three(24)), RINGS, (3, 4, 5, 6))
    x = random_rows(np.random.default_rng([NO, 24, 90]), 2_000, three(24))
    out["by_string"] = [{"seen": L, "direction_known": f == 0, "string": by_string(x, L, bool(f)), "array": int((told(x, L, bool(f)) == 24).sum())} for L in (3, 4, 5, 6) for f in (0, 1)]
    x = random_rows(np.random.default_rng([NO, 24, 0]), CHUNK, three(24))
    for L in (3, 4, 5): u = told(x, L); dist += [{"beads": 24, "seen": L, "places_told": k, "rings_pct": float((u == k).mean() * 100)} for k in range(25)]
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    flat = lambda nm, rows: [{**({"case": nm} if nm is not None else {}), "seen": r["seen"], **{f"{p}ring_pct{e}": r[p + "ring_pct"][i] for p in ("", "unknown_") for i, e in enumerate(("", "_band_low", "_band_high"))}, "place_pct": r["place_pct"], "unknown_place_pct": r["unknown_place_pct"]} for r in rows]
    write_csv(RES / "ring_12.csv", t12); write_csv(RES / "ring_24_remakes.csv", [q for r in out["ring_24"] for q in flat(r["remake"], r["by_seen"])])
    write_csv(RES / "places.csv", [q for r in out["counts"] for q in flat(r["counts"], r["by_seen"])] + flat("同じ色が隣り合わない輪", out["no_same_24"]) + flat("48個の輪", out["ring_48"])); write_csv(DATA / "places_told.csv", dist)

    # 図1：輪の割合と場所の割合
    m = out["ring_24"][0]["by_seen"]; fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    data = ((axes[0], "12個の輪", [(r["seen"], r["ring_pct"], r["place_pct"], r["unknown_ring_pct"]) for r in t12 if 3 <= r["seen"] <= 8]), (axes[1], "24個の輪", [(r["seen"], r["ring_pct"][0], r["place_pct"], r["unknown_ring_pct"][0]) for r in m]))
    for ax, nm, v in data:
        s = [q[0] for q in v]; ax.bar(s, [q[1] for q in v], .55, color=ORANGE, label="全部の場所が決まる輪")
        ax.plot(s, [q[2] for q in v], "o:", color=ORANGE, ms=5, label="決まる場所"); ax.plot(s, [q[3] for q in v], "D", color=GRAY, ms=6, mec="white", clip_on=False, zorder=4, label="読む向きも分からないときの輪")
        for i, q in zip(s, v):
            h = 3 if q[1] < 1 else q[1] - 5.5 if q[1] - 4 - q[3] > 6 else q[3] - 9      # 数字がひし形に重なるときは、その下に書く
            ax.text(i, h, f"{round_half_up(q[1], 1 if q[1] > 1 else 2)}", ha="center", fontsize=9)
        ax.set_title(nm, fontsize=12); ax.set_xticks(s); ax.set_xticklabels([f"{i}個" for i in s]); ax.set_xlabel("続けて見る玉の数"); ax.set_ylim(0, 106)
    axes[0].set_ylabel("割合（%）"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.0), fontsize=10); fig.subplots_adjust(top=.84, wspace=.06)
    fig.suptitle("続く玉だけを見て、輪のどこなのかが決まるか", y=1.06, fontsize=13); save(fig, "a3920_rings_places.png", SRC + "。3色を同じ個数ずつ。12個は数え上げ、24個はでたらめな200,000本")

    # 図2：輪の絵
    q3 = told(a, 3); y = a[int(np.flatnonzero((q3 == 12) & g)[0])]; z = a[int(np.flatnonzero((q3 == 6) & (same_next(a) == 3))[0])]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.1))
    for ax, w, nm in zip(axes, (y, z), ("続く3個で、どの場所も決まる輪", "続く3個で、半分の場所しか決まらない輪")):
        c = code(w[None], 3)[0]; no = [k for k in range(12) if (c == c[k]).sum() > 1]; draw_ring(ax, w, nm)
        for k in no: ax.text(1.32 * np.sin(2 * np.pi * k / 12), 1.32 * np.cos(2 * np.pi * k / 12), "×", ha="center", va="center", fontsize=11)
        ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45)
    save(fig, "a3920_rings.png", SRC + "。場所0が真上、右回り。×は、そこから右回りに3個を見ても、同じ見え方の場所がほかにある所", y=0.08)

    # 図3：決まる場所の数の散らばり
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, n, L in ((axes[0], 12, 4), (axes[1], 24, 4)):
        v = [(r["places_told"], r["rings_pct"]) for r in dist if r["beads"] == n and r["seen"] == L]; ax.bar([p for p, _ in v], [w for _, w in v], .8, color=ORANGE)
        ax.set_title(f"{n}個の輪で、続く4個を見る", fontsize=12); ax.set_xlabel("1か所に決まる場所の数"); ax.set_xticks(range(0, n + 1, n // 6)); ax.set_ylim(0, 85)
        ax.annotate("全部決まる", (n, v[-1][1] + .5), (n * .8, v[-1][1] - 12 if n == 12 else 34), ha="center", fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    axes[0].set_ylabel("輪の割合（%）"); save(fig, "a3920_places_told.png", SRC + "。12個は34,650通りの数え上げ、24個はでたらめな20,000本")


if __name__ == "__main__":
    main()
