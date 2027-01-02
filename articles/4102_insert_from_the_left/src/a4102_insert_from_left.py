"""4102 左の端から1冊ずつ正しい所へ差し込む手順は、最少の回数より何回多く動かすか"""
import csv, json, time
from fractions import Fraction
from common import *

NO = 4102
SRC = "作成者が置いた架空の本棚の1段（乱数の種 4102）"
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


def one_by_one(row):
    """左から差し込む手順を、本を1冊ずつほんとうに動かして数える（確かめ用）"""
    r = list(row); c = 0
    for i in range(1, len(r)):
        x = r[i]; j = i
        while j > 0 and r[j - 1] > x: j -= 1
        if j < i: r.pop(i); r.insert(j, x); c += 1
    assert r == sorted(r)
    return c


def from_number_one(z):
    """番号1から順に、左から1番目・2番目…の所へ動かす。もうそこにあれば動かさない"""
    out = []
    for r in z.tolist():
        c = 0
        for i in range(len(r)):
            if r[i] != i + 1: r.remove(i + 1); r.insert(i, i + 1); c += 1
        out.append(c)
    return np.array(out)


def put_off_left(z, most=10):
    """左の0〜most 冊を後回しにして始め、いちばん少なく済む始め方の回数"""
    best = np.full(len(z), 10 ** 6)
    for skip in range(most + 1):
        best = np.minimum(best, skip + insert_from_left(z[:, skip:]))
    return best


def mirrored(z):
    """左右を裏返して見る（右の端から差し込むのと同じ）"""
    return (z.shape[1] + 1 - z)[:, ::-1]


def taken_books(runs, books, take):
    """take_and_scatter が同じ種で始めに抜いた本の番号（段×冊数の、抜いたかどうか）"""
    pick = fresh().random((runs, books)).argsort(axis=1, kind="stable")[:, :take] + 1
    gone = np.zeros((runs, books + 1), dtype=bool); gone[np.arange(runs)[:, None], pick] = True
    return gone


def compare(z):
    f, l = fewest_moves(z), insert_from_left(z)
    q = np.percentile(l - f, [10, 50, 90], method="inverted_cdf")
    return {"fewest": stat(f), "from_left": stat(l), "extra": stat(l - f), "ratio": R4(l.mean() / f.mean()),
            "extra_p10_p50_p90": [int(v) for v in q], "extra_zero_percent": R4((l == f).mean() * 100)}, f, l


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    # 主な値
    out["main"] = {}
    for n in (20, 40, 80, 160):
        z = shelves(fresh(), RUNS if n < 160 else 3000, n)
        r, f, l = compare(z); out["main"][str(n)] = {"shelves": len(z), "from_left_formula": R4(left_insert_formula(n)), **r}
        if n == 40: z40, f40, l40 = z, f, l
    out["counted"] = {}
    for n in (20, 40):
        e = counted_mean(n)[0]
        out["counted"][str(n)] = {"fewest": R4(e), "extra": R4(left_insert_formula(n) - e), "ratio": R4(left_insert_formula(n) / e)}
    re = [compare(shelves(g))[0] for g in remake_seeds()]
    out["remake_extra_40"] = span([r["extra"]["mean"] for r in re]); out["remake_ratio_40"] = span([r["ratio"] for r in re])

    # 始めの並び（40冊、5,000段）
    rows = []; keep = {}
    def add(name, z):
        r, f, l = compare(z); keep[name] = l - f
        rows.append({"case": name, "shelves": len(z), "fewest": r["fewest"]["mean"], "from_left": r["from_left"]["mean"], "extra": r["extra"]["mean"],
                     "extra_pm": r["extra"]["pm"], "ratio": r["ratio"], "better_end_extra": R4((np.minimum(l, insert_from_left(mirrored(z))) - f).mean()),
                     "extra_p10": r["extra_p10_p50_p90"][0], "extra_p50": r["extra_p10_p50_p90"][1], "extra_p90": r["extra_p10_p50_p90"][2]})
    add("でたらめな段（主な場）", z40)
    for k in (20, 10, 5, 1): add(f"{k}冊だけ戻した段", take_and_scatter(fresh(), 5000, 40, k))
    for w, t in ((.1, "±1割"), (.25, "±2.5割")): add(f"ゆるく並んだ段（{t}）", loose(fresh(), 5000, 40, w))
    wcsv(RES / "by_start.csv", rows); out["by_start"] = rows
    out["remake_10_returned_extra"] = span([compare(take_and_scatter(g, 5000))[0]["extra"]["mean"] for g in remake_seeds()])

    # 左から動かす本のうち、抜かれていなかった本（数え足し）
    out["untouched"] = []
    for k in (5, 10, 20):
        z = take_and_scatter(fresh(), 5000, 40, k); gone = taken_books(5000, 40, k)
        moved = z != np.maximum.accumulate(z, axis=1); was = np.take_along_axis(gone, z, axis=1)
        a, b = (moved & ~was).sum(1), (moved & was).sum(1)
        out["untouched"].append({"returned": k, "moved": R4((a + b).mean()), "never_taken_moved": stat(a), "taken_moved": stat(b),
                                 "never_taken_share_percent": R4(a.sum() / (a + b).sum() * 100), "never_taken_books": 40 - k,
                                 "never_taken_moved_percent": R4(a.mean() / (40 - k) * 100)})
    wcsv(DATA / "never_taken.csv", [{"returned": r["returned"], "moved": r["moved"], "never_taken_moved": r["never_taken_moved"]["mean"], "taken_moved": r["taken_moved"]["mean"]} for r in out["untouched"]])

    # 1冊だけ動いた段（作りどおり）
    def one_moved(x, to):
        r = [v for v in range(1, 41) if v != x]; r.insert(to, x); a = np.array([r])
        return {"book": x, "placed_from_left": to + 1, "fewest": int(fewest_moves(a)[0]), "from_left": int(insert_from_left(a)[0]), "from_right": int(insert_from_left(mirrored(a))[0])}
    out["one_book"] = [one_moved(30, 0), one_moved(30, 10), one_moved(11, 39)]

    # ほかの手順（でたらめな40冊）
    r40 = insert_from_left(mirrored(z40)); ff = f40[:4000]
    out["other_ways"] = {"better_end_extra": stat(np.minimum(l40, r40) - f40), "put_off_left_0_10_extra": stat(put_off_left(z40[:4000]) - ff),
                         "from_number_one_extra": stat(from_number_one(z40[:4000]) - ff)}

    # 別の作り
    far = widen(7, "差し込む"); orders = np.array(list(far))
    out["check"] = {"orders_of_7_books": len(far), "fewest_not_equal": int((fewest_moves(orders) != np.array(list(far.values()))).sum()),
                    "shelves_moved_one_by_one": 2000, "from_left_not_equal": int((np.array([one_by_one(r) for r in z40[:2000].tolist()]) != l40[:2000]).sum())}
    a, b = keep["でたらめな段（主な場）"], keep["10冊だけ戻した段"]; top = max(a.max(), b.max()) + 1
    ha, hb = np.bincount(a, minlength=top) / len(a) * 100, np.bincount(b, minlength=top) / len(b) * 100
    wcsv(DATA / "extra_distribution.csv", [{"extra": i, "random_percent": R4(ha[i]), "returned10_percent": R4(hb[i])} for i in range(top)])
    out["returned10_extra_over_25_percent"] = R4((b > 25).mean() * 100); out["returned10_extra_at_most_5_percent"] = R4((b <= 5).mean() * 100)
    dump(out)

    # 図1：始めの並びごと
    fig, ax = plt.subplots(figsize=(9.6, 5)); d = {r["case"]: r for r in rows}
    names = ["でたらめな段（主な場）", "20冊だけ戻した段", "10冊だけ戻した段", "5冊だけ戻した段", "ゆるく並んだ段（±1割）"]
    for i, c in enumerate(names):
        r = d[c]
        ax.bar(i - .19, r["fewest"], .36, color=BLUE, label="最少の回数" if i == 0 else None); ax.bar(i + .19, r["from_left"], .36, color=ORANGE, label="左から差し込む手順" if i == 0 else None)
        ax.text(i - .19, r["fewest"] + .5, f"{round_half_up(r['fewest'], 1)}", ha="center", fontsize=10); ax.text(i + .19, r["from_left"] + .5, f"{round_half_up(r['from_left'], 1)}", ha="center", fontsize=10)
        ax.text(i, 40.6, f"＋{round_half_up(r['extra'], 1)}回", ha="center", fontsize=11, weight="bold")
    ax.set_xticks(range(5), ["でたらめな段", "20冊だけ\n戻した段", "10冊だけ\n戻した段", "5冊だけ\n戻した段", "ゆるく並んだ段\n（±1割）"])
    ax.set_ylim(0, 44); ax.set_ylabel("動かす回数（平均）"); ax.set_title("少しだけ乱れた段で、左から差し込む手順は大きく余計に動かす")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, frameon=False)
    save(fig, "a4102_extra_by_start.png", SRC + "。40冊。でたらめな段は10,000段、ほかは5,000段。でたらめな段の差は、数え上げなら5.7回", y=-.08)

    # 図2：多い回数の分かれ方
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
    for ax, h, v, t in ((axes[0], ha, a, "でたらめな段"), (axes[1], hb, b, "10冊だけ戻した段")):
        ax.bar(range(top), h, color=ORANGE, width=.85); ax.axvline(v.mean(), color=INK, ls=":", lw=1.4)
        ax.text(v.mean() + .4, max(h) * 1.06, f"平均 {round_half_up(v.mean(), 1)}回", fontsize=10); ax.set_ylim(0, max(h) * 1.2)
        ax.set_title(t, fontsize=12, loc="left"); ax.set_ylabel("段の割合（%）")
    axes[1].set_xlabel("最少より多く動かした回数")
    fig.tight_layout(); save(fig, "a4102_extra_distribution.png", SRC + "。40冊。上は10,000段、下は5,000段。縦の目盛りは上下で違う")

    # 図3：動かした本の内わけ
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    for i, r in enumerate(out["untouched"]):
        t, u = r["taken_moved"]["mean"], r["never_taken_moved"]["mean"]
        ax.barh(i, t, color=ORANGE, label="抜いて戻した本" if i == 0 else None); ax.barh(i, u, left=t, color=LIGHT, label="抜かれていなかった本" if i == 0 else None)
        ax.text(t / 2, i, f"{round_half_up(t, 1)}", ha="center", va="center", fontsize=10); ax.text(t + u / 2, i, f"{round_half_up(u, 1)}", ha="center", va="center", fontsize=10)
        ax.text(t + u + .4, i, f"計 {round_half_up(r['moved'], 1)}回", va="center", fontsize=10)
    ax.set_yticks(range(3), [f"{r['returned']}冊だけ戻した段" for r in out["untouched"]]); ax.invert_yaxis(); ax.set_xlim(0, 40)
    ax.set_xlabel("左から差し込む手順で動かした本（平均）"); ax.set_title("動かした本の半分より多くは、抜かれていなかった本")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, frameon=False)
    save(fig, "a4102_never_taken_books.png", SRC + "。40冊・5,000段", y=-.14)
    out.pop("field_check"); print("done", round(time.time() - t0, 1)); print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
