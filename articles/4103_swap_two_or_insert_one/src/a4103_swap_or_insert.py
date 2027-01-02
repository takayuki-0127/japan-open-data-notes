"""4103 2冊を入れかえて並べる手順と、1冊ずつ差し込む最少の手順で、手に取る延べの冊数は何倍違うか"""
import csv, json, time
from fractions import Fraction
from common import *

NO = 4103
SRC = "作成者が置いた架空の本棚の1段（乱数の種 4103）"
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


def pairs_changed(rng, runs, books, pairs):
    """番号の順の段から、違う2冊ずつを pairs 組でたらめに選び、組ごとに場所を入れかえた段"""
    z = np.tile(np.arange(1, books + 1), (runs, 1)); ix = np.arange(runs)
    p = rng.random((runs, books)).argsort(1)
    for q in range(pairs):
        a, b = p[:, 2 * q], p[:, 2 * q + 1]
        z[ix, a], z[ix, b] = z[ix, b], z[ix, a]
    return z


def touches(z):
    """左の端から、そこに来るべき本を持ってきて、今ある本と入れかえていく。
    本ごとに手に取った回数（段×番号）。入れかえの回数は、いつも最少と同じになる"""
    out = np.zeros((len(z), z.shape[1] + 1), dtype=np.int64)
    for k, row in enumerate(z.tolist()):
        at = {x: i for i, x in enumerate(row)}
        for i in range(len(row)):
            x = row[i]
            if x != i + 1:
                j = at[i + 1]; row[i], row[j] = i + 1, x; at[x] = j; at[i + 1] = i
                out[k, x] += 1; out[k, i + 1] += 1
    return out[:, 1:]


def compare(z):
    f, s = fewest_moves(z), swaps_needed(z); fx = (z != np.arange(1, z.shape[1] + 1)).sum(1)
    r = {"insert": stat(f), "swap_times": stat(s), "swap_books": stat(2 * s), "ratio_books": R4(2 * s.mean() / f.mean()), "ratio_times": R4(s.mean() / f.mean()),
         "different_books": stat(fx), "ratio_different": R4(fx.mean() / f.mean()),
         "swap_times_fewer_percent": R4((s < f).mean() * 100), "swap_times_same_percent": R4((s == f).mean() * 100), "swap_books_fewer_percent": R4((2 * s < f).mean() * 100)}
    if f.min() > 0: r["ratio_books_by_shelf"] = stat(2 * s / f)
    return r, f, s


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    out["main"] = {}
    for n in (20, 40, 80):
        z = shelves(fresh(), RUNS, n); r, f, s = compare(z)
        out["main"][str(n)] = {"shelves": RUNS, "swap_times_formula": R4(left_insert_formula(n)), **r}
        if n == 40: z40, f40, s40 = z, f, s
    out["counted"] = {}
    for n in (20, 40):
        e = counted_mean(n)[0]; out["counted"][str(n)] = {"insert": R4(e), "swap_books": R4(2 * left_insert_formula(n)), "ratio_books": R4(2 * left_insert_formula(n) / e), "ratio_times": R4(left_insert_formula(n) / e)}
    re = [compare(shelves(g))[0] for g in remake_seeds()]
    out["remake_ratio_books_40"] = span([r["ratio_books"] for r in re])

    # 始めの並び（40冊、5,000段）
    rows = []
    def add(name, z):
        r = compare(z)[0]
        rows.append({"case": name, "shelves": len(z), "insert": r["insert"]["mean"], "swap_times": r["swap_times"]["mean"], "swap_books": r["swap_books"]["mean"], "swap_books_pm": r["swap_books"]["pm"],
                     "ratio_books": r["ratio_books"], "ratio_times": r["ratio_times"], "different_books": r["different_books"]["mean"],
                     "swap_times_fewer_percent": r["swap_times_fewer_percent"], "swap_times_same_percent": r["swap_times_same_percent"]})
    add("でたらめな段（主な場）", z40)
    for k in (1, 2, 5, 10, 20): add(f"{k}冊だけ戻した段", take_and_scatter(fresh(), 5000, 40, k))
    for k in (2, 5, 10, 20): add(f"{k}組が入れかわった段", pairs_changed(fresh(), 5000, 40, k))
    for w, t in ((.1, "±1割"), (.25, "±2.5割")): add(f"ゆるく並んだ段（{t}）", loose(fresh(), 5000, 40, w))
    wcsv(RES / "by_start.csv", rows); out["by_start"] = rows
    out["remake_10_returned_ratio"] = span([compare(take_and_scatter(g, 5000))[0]["ratio_books"] for g in remake_seeds()])
    out["one_returned_swap_books_formula"] = R4(2 * (40 ** 2 - 1) / (3 * 40))

    # 同じ本を何回手に取るか（数え足し）
    out["touch"] = []; dist = []
    for name, z in (("でたらめな段", z40[:5000]), ("10冊だけ戻した段", take_and_scatter(fresh(), 5000, 40, 10)), ("5組が入れかわった段", pairs_changed(fresh(), 5000, 40, 5))):
        t = touches(z); s = swaps_needed(z); fx = (z != np.arange(1, 41)).sum(1)
        assert (t.sum(1) == 2 * s).all() and ((t > 0).sum(1) == fx).all()
        out["touch"].append({"case": name, "shelves": len(z), "swap_books": R4(t.sum(1).mean()), "different_books": stat(fx), "taken_twice_or_more_books": stat((t >= 2).sum(1)),
                             "taken_three_or_more_books": stat((t >= 3).sum(1)), "most_times_one_book": stat(t.max(1)), "extra_takes": stat(2 * s - fx)})
        h = np.bincount(np.minimum(t, 5).ravel(), minlength=6) / len(z)
        dist += [{"case": name, "times_taken": "5回以上" if i == 5 else f"{i}回", "books_per_shelf": R4(v)} for i, v in enumerate(h)]
    wcsv(DATA / "times_taken.csv", dist)

    # 別の作り
    far = widen(7, "入れかえる"); a = np.array(list(far)); fi = widen(7, "差し込む"); b = np.array(list(fi))
    out["check"] = {"orders_of_7_books": len(far), "swap_not_equal": int((swaps_needed(a) != np.array(list(far.values()))).sum()), "insert_not_equal": int((fewest_moves(b) != np.array(list(fi.values()))).sum()),
                    "shelves_swapped_one_by_one": 5000, "swap_times_not_equal": int((touches(z40[:5000]).sum(1) != 2 * s40[:5000]).sum())}
    dump(out)

    # 図1：延べと回数
    d = {r["case"]: r for r in rows}
    names = ["でたらめな段（主な場）", "10冊だけ戻した段", "5冊だけ戻した段", "5組が入れかわった段"]; lab = ["でたらめな段", "10冊だけ\n戻した段", "5冊だけ\n戻した段", "5組が\n入れかわった段"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for ax, key, t, y in ((axes[0], "swap_books", "手に取る延べの冊数", "冊"), (axes[1], "swap_times", "動かす回数", "回")):
        for i, c in enumerate(names):
            for x, v, col, l in ((i - .19, d[c]["insert"], BLUE, "1冊ずつ差し込む（最少）"), (i + .19, d[c][key], PURPLE, "2冊を入れかえる（最少）")):
                ax.bar(x, v, .36, color=col, label=l if i == 0 else None); ax.text(x, v + 1, f"{round_half_up(v, 1)}", ha="center", fontsize=10)
        ax.set_xticks(range(4), lab, fontsize=10); ax.set_title(t); ax.set_ylim(0, 80)
    axes[0].set_ylabel("平均（延べは冊、回数は回）")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .02), ncol=2, frameon=False)
    fig.tight_layout(); save(fig, "a4103_books_and_times.png", SRC + "。40冊。でたらめな段は10,000段、ほかは5,000段", y=-.07)

    # 図2：比
    order = ["20組が入れかわった段", "5組が入れかわった段", "でたらめな段（主な場）", "ゆるく並んだ段（±1割）", "20冊だけ戻した段", "10冊だけ戻した段", "5冊だけ戻した段", "1冊だけ戻した段"]
    order.sort(key=lambda c: d[c]["ratio_books"])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, c in enumerate(order):
        v = d[c]["ratio_books"]; ax.barh(i, v, color=PURPLE if "主な場" in c else GRAY); ax.text(v + .3, i, f"{round_half_up(v, 2):.2f}倍", va="center", fontsize=10)
    ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_yticks(range(len(order)), [c.replace("（主な場）", "") for c in order]); ax.invert_yaxis(); ax.set_xlim(0, 31)
    ax.set_xlabel("入れかえの延べの冊数 ÷ 差し込みの最少の冊数（点線は1倍）"); ax.set_title("延べの冊数の比は、始めの並びで約1倍から約28倍まで動く")
    save(fig, "a4103_ratio_by_start.png", SRC + "。40冊。平均どうしの比")

    # 図3：同じ本を何回取るか
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, o in zip(axes, out["touch"]):
        v = [r["books_per_shelf"] for r in dist if r["case"] == o["case"]]
        ax.bar(range(6), v, color=PURPLE)
        for i, x in enumerate(v): ax.text(i, x + .5, f"{round_half_up(x, 1)}", ha="center", fontsize=9)
        ax.set_xticks(range(6), ["0", "1", "2", "3", "4", "5〜"]); ax.set_title(o["case"], fontsize=12); ax.set_xlabel("1冊を手に取った回数")
    axes[0].set_ylabel("40冊のうちの冊数（平均）"); axes[0].set_ylim(0, 34)
    fig.suptitle("左の端から入れかえるとき、同じ本を何回手に取るか", y=1.02); fig.tight_layout()
    save(fig, "a4103_times_taken.png", SRC + "。それぞれ5,000段")
    out.pop("field_check"); print("done", round(time.time() - t0, 1)); print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
