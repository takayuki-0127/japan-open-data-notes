"""記事3911：つながないひもと、両端をつないだ輪で、同じ色が隣り合わない割合を比べる"""
import csv, json
from common import *
SRC = "作成者が置いた架空の輪（全部の並べ方の数え上げ。乱数なし）"
r4 = lambda v: round_half_up(v, 4)
NM = lambda cnt: "・".join(map(str, cnt))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def lines(counts):
    """数え足し：同じ色が隣り合わない並びの数（ひも, 輪）。始めの色ごとに1個ずつ足し、終わりの色で分ける"""
    n = sum(counts); o = r = 0
    for s in range(len(counts)):
        c0 = list(counts); c0[s] -= 1; d = {(tuple(c0), s): 1}
        for _ in range(n - 1):
            e = {}
            for (l, q), w in d.items():
                for k in range(len(l)):
                    if l[k] and k != q:
                        m = l[:k] + (l[k] - 1,) + l[k + 1:]; e[(m, k)] = e.get((m, k), 0) + w
            d = e
        o += sum(d.values()); r += sum(w for (l, q), w in d.items() if q != s)
    return o, r


def one(cnt, nd=4):
    p = lambda v: round_half_up(v, nd); o, r = lines(cnt); w = ways(cnt); n = sum(cnt)
    return dict(counts=NM(cnt), colours=len(cnt), beads=n, rows=w, open_rows=o, ring_rows=r, open_pct=p(o / w * 100), ring_pct=p(r / w * 100), gap_points=p((o - r) / w * 100),
                cut_pct=r4((1 - r / o) * 100) if o else None, ends_same_any_pct=r4(sum(c * (c - 1) for c in cnt) / n / (n - 1) * 100))


def main():
    fc = rounded(field_check()); a = all_rows(); o = same_next_open(a); g = same_next(a); ends = a[:, 0] == a[:, -1]
    M = one((4, 4, 4)); assert (M["open_rows"], M["ring_rows"]) == (int((o == 0).sum()), int((g == 0).sum()))
    T = [(4, 4, 4), (5, 4, 3), (5, 5, 2), (6, 4, 2), (6, 3, 3), (7, 3, 2), (6, 6), (3, 3, 3, 3), (6, 2, 2, 2), (2,) * 6]; by = [one(c) for c in T]
    S = [one((n // c,) * c, 10) for c in (2, 3, 4) for n in (6, 8, 9, 12, 16, 18, 24, 36, 48) if n % c == 0 and n // c > 1]
    ex = [(k, int((o == k).sum()), r4((o == k).mean() * 100), int((g == k).sum()), r4((g == k).mean() * 100), r4(ends[o == k].mean() * 100)) for k in range(10)]
    draws = []
    for q in range(6):
        d = a[np.random.default_rng([3911, q]).integers(0, len(a), 200000)]; u, v = same_next_open(d) == 0, same_next(d) == 0
        draws.append(dict(seed=[3911, q], open=[r4(x * 100) for x in mean_band(u)], ring=[r4(x * 100) for x in mean_band(v)], cut_pct=r4((1 - v.mean() / u.mean()) * 100)))
    # 図1：配り方ごと
    B = [r for r in by if r["open_rows"]]; x = np.arange(len(B)); fig, ax = plt.subplots(figsize=(10, 4.6)); w = 0.38
    for dx, k, col, lab in ((-w / 2, "open_pct", BROWN, "つながないひも"), (w / 2, "ring_pct", ORANGE, "両端をつないだ輪")):
        ax.bar(x + dx, [r[k] for r in B], w, color=col, label=lab)
        for i, r in enumerate(B): ax.text(i + dx, r[k] + 0.5, f"{round_half_up(r[k], 2):.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [("2個ずつ6色" if r["colours"] == 6 else r["counts"]) + "\n" + (f"{round_half_up(r['cut_pct'], 1):.1f}%減") for r in B], fontsize=9); ax.set_ylim(0, 40)
    ax.set_ylabel("同じ色が隣り合わない割合（%、並びで数えた）"); ax.set_xlabel("色ごとの個数（合わせて12個）と、つなぐと減る割合"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("両端をつなぐと減る割合は、色の数と個数の配り方で0〜66.7%まで動く"); save(fig, "a3911_by_counts.png", SRC)
    # 図2：玉の数
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for c, mk, ls in ((2, "o", "-"), (3, "s", "--"), (4, "^", ":")):
        P = [r for r in S if r["colours"] == c]; ax.plot([r["beads"] for r in P], [r["cut_pct"] for r in P], color=ORANGE, marker=mk, ls=ls, label=f"{c}色を同じ個数ずつ")
    ax.set_ylim(-1, 40); ax.set_xticks([6, 12, 18, 24, 36, 48]); ax.set_xlabel("玉の数"); ax.set_ylabel("つなぐと減る割合（%）"); ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=9.5)
    ax.set_title("玉を増やすと、減る割合は3色・4色で大きくなり、2色は0%のまま"); save(fig, "a3911_by_beads.png", SRC)
    # 図3：同じ色の隣の数の分布
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(10)
    ax.bar(x - w / 2, [e[2] for e in ex], w, color=BROWN, label="つながないひも（平均3か所）"); ax.bar(x + w / 2, [e[4] for e in ex], w, color=ORANGE, label="両端をつないだ輪（平均3.2727か所）")
    ax.set_xticks(x); ax.set_xlabel("同じ色が隣り合う所の数（赤・白・青4個ずつ）"); ax.set_ylabel("並びの割合（%）"); ax.legend(frameon=False)
    ax.set_title("つなぐと、同じ色の隣の数は全体に多いほうへ寄る"); save(fig, "a3911_same_next_counts.png", SRC)
    write(RES / "by_counts.csv", list(by[0]), [list(r.values()) for r in by]); write(RES / "by_beads.csv", list(S[0]), [list(r.values()) for r in S])
    write(DATA / "same_next_counts.csv", ["same_next", "open_rows", "open_pct", "ring_rows", "ring_pct", "ends_same_colour_pct_in_open"], ex)
    i, _ = kinds(a)
    json.dump({"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED},
               "main": dict(M, ends_same_all_pct=r4(ends.mean() * 100), ends_same_in_no_same_rows=int(ends[o == 0].sum()), ends_same_in_no_same_pct=r4(ends[o == 0].mean() * 100), ring_by_kinds_pct=r4((g[i] == 0).mean() * 100)),
               "draws": draws, "redraw_range": {k: [min(d[k][0] for d in draws[1:]), max(d[k][0] for d in draws[1:])] for k in ("open", "ring")}, "redraw_cut": [min(d["cut_pct"] for d in draws[1:]), max(d["cut_pct"] for d in draws[1:])]},
              open(RES / "a3911_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
