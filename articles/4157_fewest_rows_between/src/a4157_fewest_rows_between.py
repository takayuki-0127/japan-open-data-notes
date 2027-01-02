"""4157 でたらめに選んだ2つの並びの間は、平均何行・最多何行で移れるか"""
import csv, itertools, json, random, time
from collections import Counter
from common import *

NO = 4157
R4 = lambda x: round_half_up(x, 4)


def pct(x):
    """割合（%）"""
    return R4(float(np.mean(x)) * 100)


def pct_pm(x):
    """割合の幅（ポイント、±1.96×標準誤差）"""
    p = float(np.mean(x))
    return R4(1.96 * math.sqrt(p * (1 - p) / len(x)) * 100)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def next_orders(p):
    """別の作り：並び（鐘の組）から次の行に行ける並びを、入れかえる・入れかえないの印を全部試して作る"""
    o = []
    for bits in itertools.product((0, 1), repeat=len(p) - 1):
        if not any(bits) or any(a and b for a, b in zip(bits, bits[1:])):
            continue
        q = list(p)
        for i, b in enumerate(bits):
            if b:
                q[i], q[i + 1] = q[i + 1], q[i]
        o.append(tuple(q))
    return o


def places(m):
    """動きの名前（入れかえる場所。1から数える）"""
    return "と".join(f"{a + 1}・{a + 2}" for a in m)


def swaps_needed(P):
    """1組ずつのときの最少の行数（前後が始めと逆の2つの組の数）"""
    n = P.shape[1]
    return sum((P[:, a] > P[:, b]).astype(int) for a in range(n) for b in range(a + 1, n))


def main():
    t0 = time.time()
    out = {"field_check": check_field()}

    # ---- 鐘の数ごと（数え上げ） ----
    rows = []
    for n in (4, 5, 6, 7, 8):
        P = field(n)[0]; inv = swaps_needed(P); d = rows_between(n); two = rows_between(n, "two")
        if n < 8:
            assert (rows_between(n, "one") == inv).all()
        ok = two.min() >= 0
        rows.append({"bells": n, "orders": len(P), "mean_rows": R4(d.mean()), "mean_rows_without_self": R4(d[1:].mean()), "most_rows": int(d.max()),
                     "one_pair_mean": R4(inv.mean()), "one_pair_mean_formula": n * (n - 1) / 4, "one_pair_most": int(inv.max()),
                     "ratio_of_means": R4(d.mean() / inv.mean()), "mean_of_ratios": R4((d[1:] / inv[1:]).mean()),
                     "same_rows_orders": int((d[1:] == inv[1:]).sum()),
                     "two_or_more_unreachable": int((two < 0).sum()), "two_or_more_mean": R4(two.mean()) if ok else None, "two_or_more_most": int(two.max()) if ok else None})
    out["by_bells"] = rows
    wcsv(RES / "by_bells.csv", rows)

    # ---- 6つの鐘の内わけ ----
    P, C, T = field(); d = rows_between(); inv = swaps_needed(P); m = len(P)
    spread = [{"rows": k, "any_pairs_orders": int((d == k).sum()), "any_pairs_percent": pct(d == k), "one_pair_orders": int((inv == k).sum()), "one_pair_percent": pct(inv == k)} for k in range(16)]
    wcsv(DATA / "rows_spread.csv", spread); out["spread"] = spread
    out["within_percent"] = {k: pct(d <= k) for k in range(7)}
    by_inv = [{"one_pair_rows": k, "orders": int((inv == k).sum()), "mean_rows": R4(d[inv == k].mean()), "fewest": int(d[inv == k].min()), "most": int(d[inv == k].max())} for k in range(16)]
    wcsv(DATA / "rows_by_one_pair_rows.csv", by_inv); out["by_one_pair_rows"] = by_inv
    far = np.abs(P - np.arange(6)).max(1)
    out["farthest_bell"] = {"same_as_rows_percent": pct(far == d), "rows_more_percent": pct(d > far), "mean_rows_by_distance": {k: R4(d[far == k].mean()) for k in (0, 1, 2, 3, 4, 5)}}
    out["same_rows_orders_by_rows"] = {int(k): int(v) for k, v in sorted(Counter(d[1:][d[1:] == inv[1:]].tolist()).items())}

    # ---- ちょうど逆の並びへ、6行で行く ----
    a, b = C.index((0, 2, 4)), C.index((1, 3)); x = 0; path = [0]
    for r in range(6):
        x = int(T[x, a if r % 2 == 0 else b]); path.append(x)
    assert x == m - 1 == path[-1] and d[-1] == 6
    ways = np.zeros(m, dtype=np.int64); ways[0] = 1
    for _ in range(6):
        ways = ways[T].sum(1)
    out["reverse_order"] = {"rows": int(d[-1]), "one_pair_rows": int(inv[-1]), "ways_in_6_rows": int(ways[-1]), "path": ["".join(str(v + 1) for v in P[i]) for i in path]}
    far6 = np.flatnonzero(d == 6)
    out["six_row_orders"] = {"orders": len(far6), "one_pair_rows_from": int(inv[far6].min()), "one_pair_rows_to": int(inv[far6].max())}

    # ---- でたらめな2つの並びを引く（確かめ） ----
    def pairs(seed):
        rng = np.random.default_rng(seed); s, g = rng.integers(m, size=(2, 2000))
        rel = np.take_along_axis(np.argsort(P[s], 1), P[g], 1); v = number_of(rel)
        return d[v], inv[v]
    v, w = pairs([NO, 1]); re = [pairs([NO * 100 + i, 1]) for i in range(1, 6)]
    out["drawn_pairs"] = {"pairs": 2000, "mean_rows": R4(v.mean()), "mean_rows_pm": R4(half_width(v)), "most_rows": int(v.max()), "one_pair_mean": R4(w.mean()),
                          "remake_mean_rows": [R4(q.mean()) for q, _ in re], "remake_most_rows": [int(q.max()) for q, _ in re]}

    # ---- 別の作り：鐘の組で持って、1行ずつ広げる ----
    start = tuple(range(6)); got = {start: 0}; now = [start]
    while now:
        new = []
        for p in now:
            for q in next_orders(p):
                if q not in got:
                    got[q] = got[p] + 1; new.append(q)
        now = new
    out["by_tuples"] = {"orders": len(got), "sum_of_rows": sum(got.values()), "most": max(got.values()), "same": all(got[tuple(p)] == k for p, k in zip(P.tolist(), d.tolist()))}

    # ---- 図1：行数ごとの並びの数 ----
    SRC = f"出典：作成者が置いた架空の6つの鐘（記事{NO}）。"
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); k = np.arange(16)
    for s, key, col, lab in ((-.2, "any_pairs_orders", BLUE, "何組でも同時に入れかえてよい"), (.2, "one_pair_orders", PURPLE, "1行に1組だけ")):
        z = [r[key] for r in spread]; ax.bar(k + s, z, .4, color=col, label=lab)
        for q, h in zip(k, z):
            if h:
                ax.text(q + s, h + 4, str(h), ha="center", fontsize=7.5)
    ax.set_xticks(k); ax.set_xlabel("始めの並びからの最少の行数"); ax.set_ylabel("並びの数（720通りのうち）"); ax.set_ylim(0, 310)
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("何組でも同時なら、どの並びへも6行までに移れる")
    save(fig, f"a{NO}_rows_spread.png", SRC + "720通りの全部を数え上げた")

    # ---- 図2：鐘の数ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2)); use = [r for r in rows if r["bells"] <= 7]; p = np.arange(len(use))
    for ax, x1, x2, name in ((axes[0], "mean_rows", "one_pair_mean", "平均"), (axes[1], "most_rows", "one_pair_most", "最多")):
        for s, key, col, lab in ((-.2, x1, BLUE, "何組でも同時"), (.2, x2, PURPLE, "1行に1組だけ")):
            z = [r[key] for r in use]; ax.bar(p + s, z, .4, color=col, label=lab)
            for q, h in zip(p, z):
                ax.text(q + s, h * 1.01 + .1, f"{round_half_up(h, 2):.2f}" if name == "平均" else str(h), ha="center", fontsize=9)
        ax.set_xticks(p); ax.set_xticklabels([f"{r['bells']}つ" for r in use]); ax.set_xlabel("鐘の数"); ax.set_ylabel(f"最少の行数の{name}"); ax.set_title(name)
        ax.set_ylim(0, max(r[x2] for r in use) * 1.15)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.tight_layout()
    save(fig, f"a{NO}_by_bells.png", SRC.replace("6つの", "") + "並びの全部を数え上げた")

    # ---- 図3：ちょうど逆の並びへ、6行で ----
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for r, i in enumerate(path):
        o = P[i].tolist()
        if r < 6:
            for q in (C[a] if r % 2 == 0 else C[b]):
                ax.plot([q + 1.2, q + 1.8], [-r, -r], color=INK, lw=2.2, zorder=1)
        for j, bell in enumerate(o):
            ax.scatter(j + 1, -r, s=330, color=BLUE if bell == 0 else "white", edgecolor=BLUE if bell == 0 else GRAY, linewidth=1.5, zorder=2)
            ax.text(j + 1, -r, str(bell + 1), ha="center", va="center", fontsize=11, color="white" if bell == 0 else INK, zorder=3)
    at = [P[i].tolist().index(0) + 1 for i in path]
    ax.plot(at, [-r for r in range(7)], color=BLUE, lw=1.2, zorder=0)
    ax.set_yticks([-r for r in range(7)]); ax.set_yticklabels([f"{r}行目" for r in range(7)]); ax.set_xticks(range(1, 7)); ax.set_xticklabels([f"{j}番目" for j in range(1, 7)])
    ax.set_xlim(.5, 6.5); ax.set_ylim(-6.5, .5); ax.tick_params(length=0); ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("ちょうど逆の並びへ、6行で移る行き方の例", pad=12)
    save(fig, f"a{NO}_reverse_in_six.png", SRC + "横の線でつないだ2つを、次の行へ移るときに入れかえる")
    dump(out); print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
