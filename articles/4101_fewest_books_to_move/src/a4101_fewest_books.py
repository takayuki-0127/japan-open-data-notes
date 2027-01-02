"""4101 でたらめに並んだ20・40・80冊を番号の順に直すとき、最少で何%の本を動かすか"""
import csv, json, time
from fractions import Fraction
from common import *

NO = 4101
SRC = "作成者が置いた架空の本棚の1段（乱数の種 4101）"
R4 = lambda x: round_half_up(x, 4)


def stat(x, scale=1.0):
    """平均と幅（±1.96×標準誤差）"""
    x = np.asarray(x, dtype=float) * scale
    return {"mean": R4(x.mean()), "pm": R4(half_width(x))}


def fresh():
    return np.random.default_rng([NO, 1])


def remake_seeds():
    return [np.random.default_rng([NO * 100 + k, 1]) for k in range(1, 6)]


def span(v):
    return {"min": R4(min(v)), "max": R4(max(v)), "values": [R4(x) for x in v]}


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
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def parts(n, top):
    """n を、top 以下の数の大きい順の足し算に分ける全部"""
    if n == 0:
        yield ()
        return
    for a in range(min(n, top), 0, -1):
        for r in parts(n - a, a):
            yield (a,) + r


def counted_mean(n):
    """でたらめな n 冊の、最少の回数の平均（数え上げ）。箱を左上へ詰めた形の全部について、
    番号の入れ方の数を2乗して重みにし、1段目の長さを平均して冊数から引く"""
    total = first = shapes = 0
    for p in parts(n, n):
        col = [sum(1 for v in p if v > j) for j in range(p[0])]; h = 1
        for i, v in enumerate(p):
            for j in range(v):
                h *= v - j + col[j] - i - 1
        ways = math.factorial(n) // h
        total += ways * ways; first += p[0] * ways * ways; shapes += 1
    assert total == math.factorial(n)
    return n - float(Fraction(first, total)), shapes


def loose(rng, runs, books, wide):
    """ゆるく並んだ段：番目に、冊数の±wide 倍までの同じ割合の乱れを足して並べた段"""
    return (np.arange(books) + rng.uniform(-1, 1, (runs, books)) * wide * books).argsort(axis=1) + 1


def widen(n, way):
    """番号の順の段から、1回でできる並びへ順に広げ、全部の並びの最少の回数を調べる"""
    start = tuple(range(1, n + 1)); far = {start: 0}; edge = [start]
    while edge:
        nxt = []
        for p in edge:
            for i in range(n):
                for j in range(n):
                    if way == "差し込む":
                        q = list(p); x = q.pop(i); q.insert(j, x)
                    else:
                        q = list(p); q[i], q[j] = q[j], q[i]
                    q = tuple(q)
                    if q not in far:
                        far[q] = far[p] + 1; nxt.append(q)
        edge = nxt
    return far


def stay_share(z):
    """その場所の本が、動かさなくてよい本に選ばれる割合（段×場所）と、選び方の数。
    選び方が何通りもあるときは、全部の選び方で平均する"""
    def upto(a):
        long = np.ones(a.shape, dtype=np.int64); ways = np.ones(a.shape)
        for i in range(1, a.shape[1]):
            ok = a[:, :i] < a[:, i:i + 1]
            m = np.where(ok, long[:, :i], 0).max(1); long[:, i] = m + 1
            ways[:, i] = np.where(m > 0, np.where(ok & (long[:, :i] == m[:, None]), ways[:, :i], 0).sum(1), 1)
        return long, ways
    la, wa = upto(z); lb, wb = upto((z.shape[1] + 1 - z)[:, ::-1]); lb, wb = lb[:, ::-1], wb[:, ::-1]
    top = la.max(1)[:, None]
    total = np.where(la == top, wa, 0).sum(1)
    return np.where(la + lb - 1 == top, wa * wb, 0) / total[:, None], total


def one_choice(row):
    """動かさなくてよい本の選び方を1つ取り出す（図と確かめに使う）"""
    n = len(row); long = [1] * n; prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if row[j] < row[i] and long[j] + 1 > long[i]:
                long[i], prev[i] = long[j] + 1, j
    i = max(range(n), key=lambda k: (long[k], k)); keep = []
    while i >= 0:
        keep.append(i); i = prev[i]
    return keep[::-1]


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    SIZES, S3 = (20, 40, 80, 160), (20, 40, 80)
    runs = lambda n: RUNS if n < 160 else 3000

    # 主な値
    g = fresh(); out["main"] = {}; dist = []
    for n in SIZES:
        z = shelves(g, runs(n), n); f = fewest_moves(z)
        if n == 40: z40, f40 = z, f
        q = np.percentile(f, [10, 90], method="inverted_cdf")
        out["main"][str(n)] = {"shelves": runs(n), "percent": stat(f / n, 100), "books": stat(f),
                               "p10_p90_books": [R4(v) for v in q], "p10_p90_percent": [R4(v / n * 100) for v in q],
                               "min_max_books": [int(f.min()), int(f.max())]}
        dist += [{"books_on_shelf": n, "books_to_move": v, "share_of_shelves_percent": R4(c / runs(n) * 100)}
                 for v, c in enumerate(np.bincount(f)) if c]
    re = {n: [] for n in SIZES}
    for g in remake_seeds():
        for n in SIZES: re[n].append(float((fewest_moves(shelves(g, runs(n), n)) / n * 100).mean()))
    out["remake_percent"] = {str(n): span(v) for n, v in re.items()}
    out["counted"] = {}
    for n in (20, 40):
        e, shapes = counted_mean(n); out["counted"][str(n)] = {"books": R4(e), "percent": R4(e / n * 100), "shapes": shapes}

    # 始めの並び・決まりを変える
    m = out["main"]
    rows = [{"case": "でたらめな段（主な場）", **{f"{a}_{n}": m[str(n)]["percent"][b] for n in S3 for a, b in (("percent", "mean"), ("pm", "pm"))}}]
    def add(name, make):
        r = {"case": name}
        for n in S3:
            s = stat(make(n) / n, 100); r[f"percent_{n}"], r[f"pm_{n}"] = s["mean"], s["pm"]
        rows.append(r)
    add("4冊に1冊だけ抜いて戻した段", lambda n: fewest_moves(take_and_scatter(fresh(), 4000, n, n // 4)))
    add("半分を抜いて戻した段", lambda n: fewest_moves(take_and_scatter(fresh(), 4000, n, n // 2)))
    add("10冊だけ抜いて戻した段", lambda n: fewest_moves(take_and_scatter(fresh(), 4000, n, 10)))
    for w, t in ((0.1, "±1割"), (0.25, "±2.5割"), (0.5, "±5割")):
        add(f"ゆるく並んだ段（{t}）", lambda n: fewest_moves(loose(fresh(), 4000, n, w)))
    def either(n):
        z = shelves(fresh(), 4000, n)
        return np.minimum(fewest_moves(z), fewest_moves(z[:, ::-1]))
    add("右から左でもよい", either)
    add("同じ番号が2冊ずつ", lambda n: fewest_moves_kinds((shelves(fresh(), 4000, n) + 1) // 2))
    for r in rows: r["rise_20_to_80_points"] = R4(r["percent_80"] - r["percent_20"])
    wcsv(RES / "by_start.csv", rows); out["by_start"] = rows

    # 動かさなくてよい本は、段のどこに多いか（40冊）
    p, ways = stay_share(z40)
    assert np.allclose(p.sum(1), 40 - f40)
    zone = p.reshape(RUNS, 8, 5).mean(2)
    out["stay_by_place_40"] = {"all_percent": R4(p.mean() * 100), "eight_zones_percent": [stat(zone[:, k], 100) for k in range(8)],
                               "left_end_book_percent": stat(p[:, 0], 100), "right_end_book_percent": stat(p[:, -1], 100),
                               "ways_median": R4(np.median(ways)), "only_one_way_percent": R4((ways == 1).mean() * 100)}
    wcsv(DATA / "stay_by_place.csv", [{"place_from_left": i + 1, "stay_percent": R4(p[:, i].mean() * 100), "pm": R4(half_width(p[:, i] * 100))} for i in range(40)])
    wcsv(DATA / "books_to_move_distribution.csv", dist)

    # 別の作りとの照らし合わせ
    far = widen(7, "差し込む"); orders = np.array(list(far))
    slow = np.array([40 - len(one_choice(r)) for r in z40[:2000].tolist()])
    out["check"] = {"orders_of_7_books": len(far), "orders_not_equal": int((fewest_moves(orders) != np.array(list(far.values()))).sum()),
                    "shelves_40": 2000, "shelves_not_equal": int((slow != f40[:2000]).sum())}

    # 図1：1段の背表紙
    k = int(np.flatnonzero(f40 == 30)[0]); row = z40[k].tolist(); keep = one_choice(row); stay = {row[i] for i in keep}
    out["figure_shelf"] = {"shelf_no": k + 1, "row": row, "stay_numbers": [row[i] for i in keep]}
    dump(out)
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 4.4))
    for a, r, t in ((ax[0], row, "始めの段"), (ax[1], list(range(1, 41)), "番号の順に直したあと")):
        for i, x in enumerate(r):
            on = x in stay
            a.bar(i, 1, width=.9, color=BLUE if on else LIGHT)
            a.text(i, .5, str(x), ha="center", va="center", fontsize=10, color="white" if on else INK)
        a.set_xlim(-.7, 39.7); a.set_ylim(0, 1); a.axis("off"); a.set_title(t, fontsize=12, loc="left")
    box = lambda c: plt.Rectangle((0, 0), 1, 1, color=c)
    ax[1].legend(handles=[box(BLUE), box(LIGHT)], labels=["動かさなくてよい本（10冊）", "抜いて差し込む本（30冊）"],
                 loc="upper center", bbox_to_anchor=(.5, -.04), ncol=2, frameon=False)
    fig.suptitle("でたらめな40冊の例：10冊を残し、30冊を差し込むと番号の順になる", y=1.0)
    fig.tight_layout()
    save(fig, "a4101_one_shelf.png", SRC + f"。最少が30回の段のうち初めのもの（{k + 1}段目）。残す本の選び方の1つ")

    # 図2：冊数と始めの並び
    fig, ax = plt.subplots(figsize=(9.2, 5.2)); d = {r["case"]: r for r in rows}
    for c, lab, col, ls in (("でたらめな段（主な場）", "でたらめな段", BLUE, "-"), ("ゆるく並んだ段（±2.5割）", "ゆるく並んだ段（±2.5割）", GRAY, "-"),
                            ("ゆるく並んだ段（±1割）", "ゆるく並んだ段（±1割）", GRAY, "--"), ("半分を抜いて戻した段", "半分を抜いて戻した段", GRAY, "-."),
                            ("4冊に1冊だけ抜いて戻した段", "4冊に1冊だけ抜いて戻した段", GRAY, ":"),
                            ("10冊だけ抜いて戻した段", "10冊だけ抜いて戻した段", INK, "--")):
        y = [d[c][f"percent_{n}"] for n in S3]
        ax.plot(range(3), y, color=col, ls=ls, marker="o", lw=2.6 if col == BLUE else 1.8)
        ax.text(2.07, y[2], lab, va="center", fontsize=10)
        if col == BLUE:
            for i, v in enumerate(y): ax.text(i, v + 2.4, f"{round_half_up(v, 1)}%", ha="center", fontsize=10)
        elif ls == ":" or col == INK:
            for i in (0, 2): ax.text(i, y[i] - (5.6 if ls == ":" or i else -2.6), f"{round_half_up(y[i], 1)}%", ha="center", fontsize=10)
    ax.set_xticks(range(3), ["20冊", "40冊", "80冊"]); ax.set_xlim(-.2, 3.1); ax.set_ylim(0, 100)
    ax.set_xlabel("1段の冊数"); ax.set_ylabel("最少で動かす本の割合（%）")
    ax.set_title("冊数で増えるかどうかは、始めの並びで変わる")
    save(fig, "a4101_by_size_and_start.png", SRC + "。でたらめな段は10,000段、ほかは4,000段の平均")

    # 図3：場所ごと
    fig, ax = plt.subplots(figsize=(9, 4.4)); s = out["stay_by_place_40"]; v = [x["mean"] for x in s["eight_zones_percent"]]
    ax.bar(range(8), v, color=BLUE, width=.7)
    for i, x in enumerate(v): ax.text(i, x + .5, f"{round_half_up(x, 1)}%", ha="center", fontsize=10)
    ax.set_xticks(range(8), [f"{5 * i + 1}〜{5 * i + 5}" for i in range(8)]); ax.set_ylim(0, max(v) * 1.18)
    ax.set_xlabel("左から何番目にある本か（始めの段）"); ax.set_ylabel("動かさなくてよい本の割合（%）")
    ax.set_title("動かさなくてよい本は、両端の5冊で少しだけ少ない（40冊）")
    save(fig, "a4101_stay_by_place.png", SRC + "。10,000段。残す本の選び方が何通りもあるときは、全部の選び方で平均")
    print("done", round(time.time() - t0, 1), out["check"], out["stay_by_place_40"])


if __name__ == "__main__":
    main()
