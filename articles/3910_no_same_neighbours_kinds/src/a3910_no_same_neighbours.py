"""記事3910：同じ色が一度も隣り合わない輪は何種類か。色の個数の配り方で何種類に減るか"""
import csv, json
from common import *
SRC = "作成者が置いた架空の輪（全部の並べ方の数え上げ。乱数なし）"
r4 = lambda v: round_half_up(v, 4)
NM = lambda cnt: "・".join(map(str, cnt))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def one(cnt):
    a = all_rows(cnt); i, size = kinds(a); s = same_next(a); g = s == 0; m = mirror(a); far, _ = kinds(a, False)
    assert len(i) == kinds_formula_fixed(cnt) and len(a) == ways(cnt)
    d = dict(counts=NM(cnt), colours=len(cnt), rows=len(a), kinds=len(i), no_same_kinds=int(g[i].sum()), no_same_kinds_pct=r4(g[i].mean() * 100),
             no_same_rows=int(g.sum()), no_same_rows_pct=r4(g.mean() * 100), kinds_flip_apart=len(far), no_same_kinds_flip_apart=int(g[far].sum()),
             kinds_up_to_1=int((s[i] <= 1).sum()), kinds_up_to_2=int((s[i] <= 2).sum()), mirror_no_same_kinds=int((m & g)[i].sum()))
    return d, a, i, size, s, m


def other_way(cnt):
    """別の作り：文字の列を1個ずつのばし、隣の違う輪だけを作って、重なるものを集まりで除く"""
    n = sum(cnt); seen = set(); num = 0

    def go(p, left):
        nonlocal num
        if len(p) == n:
            if p[0] != p[-1]: num += 1; seen.add(min(q[k:] + q[:k] for q in (p, p[::-1]) for k in range(n)))
            return
        for k in range(len(left)):
            if left[k] and (not p or p[-1] != NAMES[k]): go(p + NAMES[k], left[:k] + (left[k] - 1,) + left[k + 1:])
    go("", tuple(cnt)); return num, len(seen)


def main():
    fc = rounded(field_check())
    main3 = [(4, 4, 4), (5, 4, 3), (6, 3, 3)]
    three = [(a, b, 12 - a - b) for a in range(10, 3, -1) for b in range(min(a, 11 - a), 0, -1) if 12 - a - b <= b]
    rest = [(6, 6), (4, 4, 2, 2), (3, 3, 3, 3), (6, 2, 2, 2)]
    got = {c: one(c)[0] for c in three + rest}
    chk = {NM(c): list(other_way(c)) for c in main3 + [(5, 5, 2), (6, 4, 2), (3, 3, 3, 3)]}
    for c in main3 + [(5, 5, 2), (6, 4, 2), (3, 3, 3, 3)]: assert chk[NM(c)] == [got[c]["no_same_rows"], got[c]["no_same_kinds"]]
    _, a, i, size, s, m = one((4, 4, 4)); keep = np.flatnonzero(s[i] == 0)
    keep = sorted(keep, key=lambda k: (size[k], not m[i[k]], tuple(a[i[k]]))); L = [("".join(NAMES[c] for c in a[i[k]]), int(size[k]), int(m[i[k]]), int(repeats(a[i[k]][None])[0])) for k in keep]
    tab = [(z, mm, sum(1 for q in L if q[1] == z and q[2] == mm)) for z in (6, 12, 24) for mm in (1, 0)]; tab = [t for t in tab if t[2]]
    assert len(L) == 41 and sum(q[1] for q in L) == 804
    base = {z: int((size == z).sum()) for z in (6, 12, 24)}
    # 図1：配り方ごと
    order = sorted([c for c in three if max(c) <= 6], key=lambda c: -got[c]["no_same_kinds"]) + [(7, 4, 1)]
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); v = [got[c]["no_same_kinds"] for c in order]
    ax.bar(range(len(order)), v, 0.6, color=PURPLE, label="同じ色が一度も隣り合わない種類の数")
    for k, c in enumerate(order): ax.text(k, v[k] + 0.7, f"{v[k]}種類\n（{got[c]['kinds']:,}種類の\n{round_half_up(got[c]['no_same_kinds_pct'], 2):g}%）", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(order)), [NM(c) for c in order]); ax.set_ylim(0, 54); ax.set_ylabel("種類の数"); ax.set_xlabel("3色の個数（合わせて12個）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("いちばん多い色の玉が増えると、同じ色が隣り合わない種類は減る"); save(fig, "a3910_by_counts.png", SRC)
    # 図2：41種類
    fig, axs = plt.subplots(5, 9, figsize=(13, 8)); axs = axs.ravel()
    for ax in axs: ax.axis("off")
    for k, q in enumerate(L): draw_ring(axs[k], [NAMES.index(c) for c in q[0]], f"{k + 1}" + ("　対称" if q[2] else ""))
    fig.suptitle("赤・白・青4個ずつで、同じ色が隣り合わない41種類（場所0が真上、右回り）", fontsize=14, y=0.95); save(fig, "a3910_all_41.png", SRC, y=0.08)
    # 図3：6・3・3
    _, a6, i6, z6, s6, m6 = one((6, 3, 3)); K = [k for k in range(len(i6)) if s6[i6[k]] == 0]; fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.2)); six = []
    for ax, k in zip(axs, K): draw_ring(ax, a6[i6[k]], f"1種類にまとまる並び {z6[k]}通り"); six.append(("".join(NAMES[c] for c in a6[i6[k]]), int(z6[k]), int(m6[i6[k]])))
    fig.suptitle("赤6・白3・青3個で、同じ色が隣り合わない3種類（場所0が真上、右回り）", y=1.04, fontsize=13); save(fig, "a3910_633_three.png", SRC)
    rows = list(got.values()); write(RES / "by_counts.csv", list(rows[0]), [list(r.values()) for r in rows])
    write(DATA / "kinds_41.csv", ["no", "ring", "rows_in_kind", "mirror", "repeat"], [(k + 1, *q) for k, q in enumerate(L)])
    json.dump({"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED}, "main": [got[c] for c in main3],
               "kinds_41_by_rows_and_mirror": [dict(rows_in_kind=t[0], mirror=t[1], kinds=t[2]) for t in tab], "all_1493_by_rows": base,
               "pct_of_kinds_by_rows": {z: r4(sum(q[1] == z for q in L) / base[z] * 100) for z in base},
               "repeat_in_41": sum(q[3] for q in L), "same_next_kinds": np.bincount(s[i]).tolist(), "three_kinds_633": six, "other_way_rows_and_kinds": chk,
               "three_colour_ways_to_share": len(three)}, open(RES / "a3910_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
