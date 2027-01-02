"""4147 続けて打つのが2つまでの型でも、2組を重ねると続けて3つ以上打つ所ができる組は何%で、ずらし方を選ぶと何%まで減るか"""
import csv, json
from common import *

NO = 4147
SRC = "出典：作成者が置いた架空の型（記事4147。全部の組の数え上げ）"
R4 = lambda x: round_half_up(x, 4)
pct = lambda a: R4(float(np.mean(a)) * 100)
LONG3 = CLAP_RUN >= 3
LIMITS = (0, 1, 2, 4, 8, 15)     # 2組目を何拍までずらせるか


def short(hits):
    """続けて3つ以上打つ所がない型"""
    x = types(hits)
    return x[~LONG3[x]]


def all_pairs(y):
    """y から2つ（同じ型でもよい）を選ぶ組の全部。ずらせる拍の上限ごとに、どうずらしても3つ以上が残る組の数と、
    ずらさずに重ねた形が65,536通りのそれぞれになる組の数"""
    T = np.stack([turn(y, s) for s in range(BEATS)], 1)
    left = np.zeros(len(LIMITS), np.int64); shape = np.zeros(1 << BEATS, np.int64); none = 0
    for v in y:
        u = v | T; q = LONG3[u]
        left += [int(q[:, :m + 1].all(1).sum()) for m in LIMITS]
        none += int(q.any(1).size - q.any(1).sum())
        shape += np.bincount(u[:, 0], minlength=1 << BEATS)
    return left, shape, none


def spread(f, back=False):
    """形ごとの数を、その形に収まる形の数の合計に直す（back なら元へ戻す）"""
    f = f.copy()
    for i in range(BEATS):
        f = f.reshape(-1, 2, 1 << i)
        f[:, 1] += -f[:, 0] if back else f[:, 0]
        f = f.reshape(-1)
    return f


def three_groups(y):
    """3組を重ねた形の数（全部の組の数え上げ）"""
    one = np.zeros(1 << BEATS, np.int64); one[y] = 1
    return spread(spread(one) ** 3, back=True)


def three_best(seed, y, n=20000):
    """3組を n 組引き、2組目・3組目のずらし方256通りのどれでも残るか。1組ずつ順に決めたときも"""
    rng = np.random.default_rng(seed)
    a, b, c = (y[rng.integers(0, len(y), n)] for _ in range(3))
    left = np.ones(n, bool)
    for s in range(BEATS):
        u = a | turn(b, s)
        for t in range(BEATS):
            left &= LONG3[u | turn(c, t)]
    f = np.stack([CLAP_RUN[a | turn(b, s)] for s in range(BEATS)], 1)
    u = a | turn(b, f.argmin(1))                        # 2組目は、続けて打つ所がいちばん短くなる所に決める
    step = np.all([LONG3[u | turn(c, t)] for t in range(BEATS)], 0)
    return {"plain_pct": pct(LONG3[a | b | c]), "best_left_pct": pct(left), "best_half_width": R4(half_width(left) * 100), "in_order_left_pct": pct(step)}


def any_type(seed, hits, n=100000):
    """続けて3つ以上打つ型も入れて、どの型でもよいとき"""
    rng = np.random.default_rng(seed); a, b = draw(rng, hits, n), draw(rng, hits, n)
    left = np.all([LONG3[a | turn(b, s)] for s in range(BEATS)], 0)
    return pct(left), R4(half_width(left) * 100)


def other_way():
    """別の作り：打つ拍を集合で持つ（6拍、4,000組）"""
    import itertools
    row = lambda s: any({i, (i + 1) % 16, (i + 2) % 16} <= s for i in range(16))
    P = [p for p in map(set, itertools.combinations(range(16), 6)) if not row(p)]
    rng = np.random.default_rng([NO, 9]); c = e = 0
    for _ in range(4000):
        a, b = P[rng.integers(len(P))], P[rng.integers(len(P))]
        c += row(a | b); e += all(row(a | {(i + s) % 16 for i in b}) for s in range(16))
    return {"types": len(P), "plain_pct": R4(c / 40), "best_left_pct": R4(e / 40)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def row_of(ax, y, x, color):
    i = np.arange(BEATS); on = GRID[x] == 1
    ax.scatter(i[on] + 1, np.full(int(on.sum()), y), s=130, color=color if isinstance(color, str) else [color[k] for k in i[on]])
    ax.scatter(i[~on] + 1, np.full(int((~on).sum()), y), s=12, color=GRAY)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows, lim, fill, runs = [], [], [], []
    for k in (4, 5, 6, 8):
        y = short(k); left, shape, none = all_pairs(y); n = len(y) ** 2
        w = union_weights(k, 2); free, fh = any_type([NO, 1], k)
        rows.append({"hits": k, "types": len(types(k)), "one_type_pct": pct(LONG3[types(k)]), "used_types": len(y), "pairs": n, "plain_pct": R4(shape[LONG3].sum() / n * 100),
                     "best_left_pairs": int(left[-1]), "best_left_pct": R4(left[-1] / n * 100), "four_or_more_pct": R4(shape[CLAP_RUN >= 4].sum() / n * 100),
                     "never_pct": R4(none / n * 100), "any_type_plain_pct": R4(float(w @ LONG3) * 100), "any_type_best_left_pct": free, "any_type_best_half_width": fh})
        lim.append({"hits": k, **{f"upto_{m}_pct": R4(v / n * 100) for m, v in zip(LIMITS, left)}})
        for c in range(k, min(2 * k, 16) + 1):
            m = shape[COUNT == c].sum()
            if m:
                fill.append({"hits": k, "filled": c, "pairs": int(m), "pairs_pct": R4(m / n * 100), "three_or_more_pct": R4(shape[(COUNT == c) & LONG3].sum() / m * 100)})
        runs += [{"hits": k, "longest_run": r, "pairs_pct": R4(shape[CLAP_RUN == r].sum() / n * 100)} for r in range(1, 17) if shape[CLAP_RUN == r].sum()]
    wcsv(RES / "by_hits.csv", rows); wcsv(RES / "by_limit.csv", lim); wcsv(RES / "by_filled.csv", fill); wcsv(DATA / "longest_run.csv", runs)
    out["main"] = {str(r["hits"]): r for r in rows}; out["by_limit"] = {str(r["hits"]): r for r in lim}
    # 3組
    y = short(4); u3 = three_groups(y); n3 = len(y) ** 3
    v = [three_best([NO, 3], y)] + [three_best([NO * 100 + i, 3], y) for i in range(1, 6)]
    out["three_groups_4"] = {"triples": n3, "count_ok": int(u3.sum()) == n3, "plain_pct": R4(u3[LONG3].sum() / n3 * 100), "drawn": v[0],
                             "best_left_remake": [min(r["best_left_pct"] for r in v[1:]), max(r["best_left_pct"] for r in v[1:])],
                             "in_order_remake": [min(r["in_order_left_pct"] for r in v[1:]), max(r["in_order_left_pct"] for r in v[1:])]}
    # 続けて2つまでに区切って置ける拍の上限（式の照らし）
    out["most_filled_without_three"] = int(COUNT[~LONG3].max())
    out["other_way"] = other_way()
    # 図2の例：6拍の2組で、重ねると3つ以上でき、ずらすと消えるもののうち、埋まる拍が平均に近い始めの組
    y6 = short(6); rng = np.random.default_rng([NO, 2]); mean_fill = None
    a, b = y6[rng.integers(0, len(y6), 500)], y6[rng.integers(0, len(y6), 500)]
    q = np.stack([CLAP_RUN[a | turn(b, s)] for s in range(BEATS)], 1)
    ok = np.flatnonzero((q[:, 0] == 4) & (q.min(1) <= 2) & (COUNT[a | b] == 10))[0]
    A, B, s = int(a[ok]), int(b[ok]), int((q[ok] <= 2).argmax())
    out["example"] = {"first": show(A), "second": show(B), "shift": s, "run_before": int(q[ok][0]), "run_after": int(q[ok][s])}
    with open(RES / "a4147_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); X = np.arange(4)
    for d, key, c, name in ((-.2, "plain_pct", BLUE, "そのまま重ねる"), (.2, "best_left_pct", LIGHT, "2組目のずらし方を選ぶ")):
        h = [r[key] for r in rows]; ax.bar(X + d, h, .38, color=c, label=name)
        for p, v_ in zip(X, h):
            ax.text(p + d, v_ + 1.5, f"{round_half_up(v_, 2 if v_ < 1 else 1)}", ha="center", fontsize=10)
    ax.set_xticks(X); ax.set_xticklabels([f"{r['hits']}拍の型" for r in rows]); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("続けて3つ以上打つ所がある組（%）"); ax.set_title("1組ずつは続けて2つまででも、2組を重ねると3つ以上ができる"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a4147_before_after.png", SRC)
    # 図2
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.2))
    for ax, sh in zip(axes, (0, s)):
        t = int(turn(B, sh)); u = A | t
        row_of(ax, 2, A, BLUE); row_of(ax, 1, t, ORANGE)
        row_of(ax, 0, u, [BROWN if A >> i & 1 and t >> i & 1 else BLUE if A >> i & 1 else ORANGE for i in range(BEATS)])
        ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["1組目", "2組目", "重ねた音"], fontsize=10); ax.set_ylim(-.6, 2.6); ax.set_xticks(range(1, 17))
        ax.set_title(f"{'そのまま' if sh == 0 else f'2組目を{sh}拍ずらす'}：続けて打つのは最長{int(CLAP_RUN[u])}つ", loc="left", fontsize=11)
    axes[1].set_xlabel("何拍目か（16拍目の次は1拍目につながる。茶色は2組が同時）")
    fig.suptitle("6拍の型2つの例（埋まる拍が平均に近く、ずらすと消える組から選んだ）", fontsize=12.5, y=1.0); fig.tight_layout()
    save(fig, "a4147_example.png", SRC)
    # 図3
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), sharey=True)
    for ax, k in zip(axes, (4, 6)):
        r = next(r for r in lim if r["hits"] == k); h = [r[f"upto_{m}_pct"] for m in LIMITS]; p = np.arange(len(LIMITS))
        ax.bar(p, h, .62, color=[BLUE] + [LIGHT] * 5)
        for i, v_ in zip(p, h):
            ax.text(i, v_ + 1.5, f"{round_half_up(v_, 2 if v_ < 1 else 1)}", ha="center", fontsize=10)
        ax.set_xticks(p); ax.set_xticklabels(["ずらさ\nない"] + [f"{m}拍\nまで" for m in LIMITS[1:]], fontsize=10); ax.set_title(f"{k}拍の型2つ"); ax.set_ylim(0, 100)
    axes[0].set_ylabel("続けて3つ以上打つ所が残る組（%）"); fig.suptitle("2組目を何拍までずらせるか", y=1.0); fig.tight_layout()
    save(fig, "a4147_by_limit.png", SRC)


if __name__ == "__main__":
    main()
