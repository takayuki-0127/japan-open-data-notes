"""記事3912：左右対称の輪は、種類の何%で、でたらめに作った輪の何%か"""
import csv, json
from common import *
SRC = "作成者が置いた架空の輪（全部の並べ方の数え上げ。乱数なし）"
r4 = lambda v: round_half_up(v, 4)
NM = lambda cnt: "・".join(map(str, cnt))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def axes(x):
    """左右対称の軸の数（玉の間を通る軸, 向かい合う2個の玉を通る軸）。12個など、玉の数が偶数のとき"""
    r = x[:, ::-1]; h = [(x == np.roll(r, k, axis=1)).all(1) for k in range(x.shape[1])]
    return np.sum(h[0::2], 0), np.sum(h[1::2], 0)


def mirror_rows(n, c=3):
    """左右対称の並びの数：軸ごとに半分から作り、同じ並びの重なりを除く"""
    out = []; h = n // 2; cnt = (n // c,) * c; w = 4 ** np.arange(n, dtype=np.int64)
    b = all_rows([v // 2 for v in cnt]); x = np.concatenate([b, b[:, ::-1]], 1); out += [np.roll(x, k, 1) @ w for k in range(h)]
    for k in range(c):
        q = [v // 2 for v in cnt]; q[k] -= 1; b = all_rows(q); one = np.full((len(b), 1), k, np.int8)
        x = np.concatenate([one, b, one, b[:, ::-1]], 1); out += [np.roll(x, j, 1) @ w for j in range(h)]
    return len(np.unique(np.concatenate(out)))


def one(cnt):
    a = all_rows(cnt); i, _ = kinds(a); m, t = mirror(a), repeats(a); g = same_next(a) == 0
    assert int(m[i].sum()) == 2 * kinds_formula_fixed(cnt) - kinds_formula_fixed(cnt, False)
    return dict(counts=NM(cnt), odd_colours=sum(c % 2 for c in cnt), rows=len(a), kinds=len(i), mirror_kinds=int(m[i].sum()), mirror_kinds_pct=r4(m[i].mean() * 100), mirror_rows=int(m.sum()), mirror_rows_pct=r4(m.mean() * 100),
                with_repeat_kinds=int((m | t)[i].sum()), with_repeat_kinds_pct=r4((m | t)[i].mean() * 100), with_repeat_rows_pct=r4((m | t).mean() * 100))


def main():
    fc = rounded(field_check()); a = all_rows(); i, size = kinds(a); m, t = mirror(a), repeats(a); s = same_next(a)
    T = [(4, 4, 4), (6, 4, 2), (8, 2, 2), (5, 4, 3), (6, 3, 3), (5, 5, 2), (7, 3, 2), (6, 6), (7, 5), (3, 3, 3, 3), (4, 4, 2, 2), (5, 3, 2, 2)]; by = [one(c) for c in T]
    gap, thr = axes(a[i]); K = m[i]; kind = np.where(gap > 0, np.where(thr > 0, "両方の軸がある", "玉の間を通る軸だけ"), "玉を通る軸だけ")
    ax_tab = [(k, int(((kind == k) & K).sum()), int(size[(kind == k) & K].sum())) for k in ("玉の間を通る軸だけ", "玉を通る軸だけ", "両方の軸がある")]
    num = [(int(v), int(((gap + thr == v) & K).sum())) for v in np.unique((gap + thr)[K])]
    sz = [(int(z), int((size == z).sum()), int((K & (size == z)).sum())) for z in (6, 12, 24)]
    nb = [(q, int((s[i] == q).sum()), int((K & (s[i] == q)).sum()), r4(K[s[i] == q].mean() * 100) if (s[i] == q).any() else None, int((s == q).sum()), int((m & (s == q)).sum()), r4(m[s == q].mean() * 100) if (s == q).any() else None) for q in range(10)]
    size_n = []
    for n in (6, 12, 18, 24):
        c = (n // 3,) * 3; w, k = ways(c), kinds_formula_fixed(c); mk = 2 * k - kinds_formula_fixed(c, False)
        mr = mirror_rows(n) if n % 2 == 0 and (n // 3) % 2 == 0 else None
        size_n.append(dict(beads=n, kinds=k, mirror_kinds=mk, mirror_kinds_pct=r4(mk / k * 100), rows=w, mirror_rows=mr, mirror_rows_pct=r4(mr / w * 100)))
    for n in (9, 15, 21):
        c = (n // 3,) * 3; k = kinds_formula_fixed(c); size_n.append(dict(beads=n, kinds=k, mirror_kinds=2 * k - kinds_formula_fixed(c, False), mirror_kinds_pct=r4((2 * k - kinds_formula_fixed(c, False)) / k * 100), rows=ways(c), mirror_rows=None, mirror_rows_pct=None))
    size_n.sort(key=lambda d: d["beads"]); assert size_n[2 if size_n[2]["beads"] == 12 else 1]["mirror_rows"] == 1044
    draws = [dict(seed=[3912, q], pct=[r4(v * 100) for v in mean_band(mirror(random_rows(np.random.default_rng([3912, q]), 200000)))]) for q in range(6)]
    pair = lambda ax, x, u, v, f=2: [(ax.bar(x - .19, u, .38, color=PURPLE, label="種類のうち"), ax.bar(x + .19, v, .38, color=ORANGE, label="でたらめに作った輪のうち"))]
    fig, ax = plt.subplots(figsize=(9.6, 4.5)); x = np.arange(len(by)); u = [r["mirror_kinds_pct"] for r in by]; v = [r["mirror_rows_pct"] for r in by]; pair(ax, x, u, v)
    for k in x:
        for dx, q in ((-.21, u[k]), (.25, v[k])): ax.text(k + dx, q + .8, f"{round_half_up(q, 1):.1f}" if q else "0", ha="center", fontsize=8.5)
    ax.set_xticks(x, [r["counts"].replace("・", "・", 1) for r in by], fontsize=9, rotation=20); ax.set_ylim(0, 50); ax.set_ylabel("左右対称の輪の割合（%）"); ax.set_xlabel("色ごとの個数（合わせて12個）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("左右対称の割合は、でたらめに作った輪では種類で数えた割合の半分前後"); save(fig, "a3912_by_counts.png", SRC)
    # 図2：例
    def pick(mask): return a[i[np.flatnonzero(mask)[0]]]
    nice = lambda q: K & (s[i] == q)
    E = [("玉の間を通る軸", pick(nice(2) & (gap == 1) & (thr == 0)), 0), ("玉を通る軸", pick(nice(0) & (gap == 0) & (thr == 1)), 1), ("軸が2本以上", pick(K & (gap + thr >= 2) & (gap > 0)), 0), ("対称でない\nくり返し", pick(~K & t[i]), None), ("対称でない", pick(~K & ~t[i] & (s[i] == 0)), None)]
    fig, axs = plt.subplots(1, 5, figsize=(12, 3.1)); ex = []
    for ax, (nm, r, _) in zip(axs, E):
        draw_ring(ax, r, nm); ex.append((nm.replace("\n", ""), "".join(NAMES[c] for c in r))); q = r[::-1]
        for k in range(12):
            if (r == np.roll(q, k)).all():               # 場所 j と k-1-j が重なるので、軸は場所 (k-1)/2 を通る
                th = np.pi / 2 - 2 * np.pi * ((k - 1) / 2) / 12; ax.plot([-1.3 * np.cos(th), 1.3 * np.cos(th)], [-1.3 * np.sin(th), 1.3 * np.sin(th)], color=INK, ls="--", lw=1, zorder=1)
    fig.suptitle("左右対称の軸（点線）。場所0が真上、右回り", y=1.08, fontsize=13); save(fig, "a3912_axes.png", SRC)
    # 図3：同じ色の隣の数ごと
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); P = [q for q in nb if q[1]]; x = np.array([q[0] for q in P]); pair(ax, x, [q[3] for q in P], [q[6] for q in P])
    for q in P: ax.text(q[0], max(q[3], q[6]) + 1.5, f"{q[2]}／{q[1]}\n種類", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_ylim(0, 80); ax.set_xlabel("同じ色が隣り合う所の数（赤・白・青4個ずつ）"); ax.set_ylabel("左右対称の輪の割合（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("同じ色の隣が奇数か所の輪に、左右対称は1種類もない"); save(fig, "a3912_by_same_next.png", SRC)
    write(RES / "by_counts.csv", list(by[0]), [list(r.values()) for r in by]); write(RES / "by_beads.csv", list(size_n[0]), [list(r.values()) for r in size_n])
    write(DATA / "by_same_next.csv", ["same_next", "kinds", "mirror_kinds", "mirror_kinds_pct", "rows", "mirror_rows", "mirror_rows_pct"], nb)
    write(DATA / "mirror_kinds_90.csv", ["ring", "rows_in_kind", "axes_between_beads", "axes_through_beads", "same_next"], [("".join(NAMES[c] for c in a[i[k]]), int(size[k]), int(gap[k]), int(thr[k]), int(s[i[k]])) for k in np.flatnonzero(K)])
    n0 = s == 0
    json.dump({"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED}, "main": by[0], "axis_kind": [dict(axis=k, kinds=u, rows=v) for k, u, v in ax_tab], "axis_number": [dict(axes=u, kinds=v) for u, v in num],
               "by_rows_in_kind": [dict(rows_in_kind=z, kinds=u, mirror=v) for z, u, v in sz], "repeat_not_mirror": ["".join(NAMES[c] for c in a[i[k]]) for k in np.flatnonzero(~K & t[i])],
               "no_same_neighbour": dict(kinds=int(n0[i].sum()), mirror_kinds=int((m & n0)[i].sum()), kinds_pct=r4(m[i][n0[i]].mean() * 100), rows_pct=r4(m[n0].mean() * 100), mirror_kinds_axis_through_beads=int((K & (s[i] == 0) & (thr > 0)).sum()), mirror_kinds_axis_between_beads=int((K & (s[i] == 0) & (gap > 0)).sum())),
               "draws": draws, "redraw_range": [min(d["pct"][0] for d in draws[1:]), max(d["pct"][0] for d in draws[1:])], "examples": ex}, open(RES / "a3912_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
