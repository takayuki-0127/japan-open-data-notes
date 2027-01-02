"""5つの種類を並べる順を自由に選ぶと、動かす本は何冊減るか"""
import csv, json, time
from common import *

NO = 4109
SRC = "作成者が置いた架空の本棚の1段（記事4109）。共通の場の乱数の種 4101、くり返しの種 4109"


def fresh(k=1):
    """場面の乱数。置き方を変えるときも、毎回この始めから引き直す"""
    return np.random.default_rng([NO, k])


def remake(k):
    """場の作り直し（k＝1〜5）"""
    return np.random.default_rng([NO * 100 + k, 1])


def m(x):
    """平均と、±1.96×標準誤差"""
    return {"mean": float(np.mean(x)), "pm": half_width(x)}


def deep(v):
    if isinstance(v, dict): return {str(k): deep(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [deep(x) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v)
    return v


def table(path, names, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(names); w.writerows([deep(list(r)) for r in rows])


def field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


import itertools


def kinds(z, g, sizes=None):
    """番号を、番号の順に g 種類へ分ける。sizes があれば、その冊数ずつ"""
    n = z.shape[1]
    lab = np.arange(n) * g // n if sizes is None else np.repeat(np.arange(len(sizes)), sizes)
    return lab[z - 1]


def free_order_keep(k, g):
    """並べる順を自由に選んだときの、動かさなくてよい本の最多（段ごと）。
    もう並べた種類の集まりごとに、左から何番目まで見たかで進める"""
    R, n = k.shape; cum = np.zeros((g, R, n + 1), dtype=np.int32)
    for q in range(g): cum[q, :, 1:] = np.cumsum(k == q, axis=1)
    F = {0: np.zeros((R, n + 1), dtype=np.int32)}
    for _ in range(g):
        N = {}
        for S, f in F.items():
            for q in range(g):
                if S >> q & 1: continue
                h = np.maximum.accumulate(f - cum[q], axis=1) + cum[q]; T = S | 1 << q
                N[T] = h if T not in N else np.maximum(N[T], h)
        F = N
    return F[(1 << g) - 1][:, n]


def by_eye(k, g, way):
    """目で決めた順。種類ごとの平均の場所の順か、いちばん左にある1冊の順"""
    pos = np.arange(k.shape[1])
    if way == "平均の場所": key = np.array([(pos * (k == q)).sum(1) / (k == q).sum(1) for q in range(g)]).T
    else: key = np.array([(k == q).argmax(1) for q in range(g)]).T
    rank = key.argsort(1, kind="stable").argsort(1)
    return fewest_moves_kinds(np.take_along_axis(rank, k, 1))


def pair(k, g):
    return fewest_moves_kinds(k), k.shape[1] - free_order_keep(k, g)


def brief(a, b):
    return {"fixed": m(a), "free": m(b), "less": m(a - b), "less_pct": float((1 - b.mean() / a.mean()) * 100)}


def kept_places(row):
    """残す本の場所の1通り（種類の番号が左から下がらない、いちばん多い残し方）"""
    n = len(row); L = [1] * n; P = [-1] * n
    for i in range(n):
        for j in range(i):
            if row[j] <= row[i] and L[j] + 1 > L[i]: L[i] = L[j] + 1; P[i] = j
    i = L.index(max(L)); s = set()
    while i >= 0: s.add(i); i = P[i]
    return s


def main():
    out = {"field_check": field()}
    # 主な値
    z = shelves(fresh()); k = kinds(z, 5); a, b = pair(k, 5); d = a - b
    out["main"] = brief(a, b) | {"less_p10_p90": [float(v) for v in np.percentile(d, [10, 90])], "less_median": float(np.median(d)),
                                 "same_pct": float((d == 0).mean() * 100), "less_max": int(d.max()), "less_of_each_shelf_pct": m(d / a * 100)}
    re = [pair(kinds(shelves(remake(i)), 5), 5) for i in range(1, 6)]
    less = [float((x - y).mean()) for x, y in re]; pct = [float((1 - y.mean() / x.mean()) * 100) for x, y in re]
    out["remake"] = {"fixed": [float(x.mean()) for x, _ in re], "free": [float(y.mean()) for _, y in re], "less": less, "less_min_max": [min(less), max(less)], "less_pct_min_max": [min(pct), max(pct)]}
    x, y = pair(kinds(shelves(fresh(11), 50000), 5), 5); out["more_runs_50000"] = brief(x, y)
    # 種類の数
    z3 = shelves(fresh(), 3000); rows = []; out["by_kinds"] = {}
    for g in (2, 3, 4, 5, 6, 8, 10):
        q = kinds(z3, g); x, y = pair(q, g); e, f = by_eye(q, g, "平均の場所"), by_eye(q, g, "いちばん左")
        r = brief(x, y) | {"orders": math.factorial(g), "eye_mean": m(e), "eye_mean_less": m(x - e), "eye_first": m(f), "eye_first_less": m(x - f),
                           "eye_mean_best_pct": m((e == y) * 100), "eye_first_best_pct": m((f == y) * 100), "eye_mean_more_than_fixed_pct": m((e > x) * 100),
                           "eye_mean_share_of_less_pct": float((x - e).mean() / (x - y).mean() * 100)}
        out["by_kinds"][g] = r
        rows.append([g, r["orders"], r["fixed"]["mean"], r["free"]["mean"], r["less"]["mean"], r["less"]["pm"], r["less_pct"], r["eye_mean"]["mean"], r["eye_mean_best_pct"]["mean"], r["eye_first"]["mean"], r["eye_first_best_pct"]["mean"]])
    table(RES / "by_kinds.csv", ["kinds", "orders", "fixed", "free", "less", "less_pm", "less_pct", "eye_mean_place", "eye_mean_place_is_best_pct", "eye_first_book", "eye_first_book_is_best_pct"], rows)
    # 置き方
    cases = {}
    for s in ((20, 8, 6, 4, 2), (4, 6, 20, 8, 2), (24, 4, 4, 4, 4)): cases["種類の冊数が" + "・".join(map(str, s))] = kinds(z3, 5, s)
    for n in (20, 80): cases[f"{n}冊の段"] = kinds(shelves(fresh(), 3000, n), 5)
    for t in (10, 20, 30):
        q = kinds(take_and_scatter(fresh(), 3000, BOOKS, t), 5); cases[f"決まった順に並んでいた段から{t}冊戻した段"] = q
        name = fresh(12).random((3000, 5)).argsort(1, kind="stable")
        cases[f"種類ごとに集まっているが、順がでたらめだった段から{t}冊戻した段"] = np.take_along_axis(name, q, 1)
    out["cases"] = {c: brief(*pair(q, 5)) for c, q in cases.items()}
    x, y = pair(kinds(take_and_scatter(fresh(14), 20000, BOOKS, 10), 5), 5); out["ten_scattered_20000"] = brief(x, y) | {"shelves_with_less": int((x > y).sum())}
    table(RES / "cases.csv", ["case", "fixed", "free", "less", "less_pm", "less_pct"], [[c, r["fixed"]["mean"], r["free"]["mean"], r["less"]["mean"], r["less"]["pm"], r["less_pct"]] for c, r in out["cases"].items()])
    # 120通りを1つずつ試す別の作り（始めの1,000段）
    q = k[:1000].tolist(); every = np.array([[BOOKS - longest_not_down([p[x] for x in r]) for r in q] for p in itertools.permutations(range(5))])
    best = every.min(0); ties = (every == best).sum(0)
    out["all_120"] = {"mismatch": int((best != b[:1000]).sum()), "best_orders_mean": m(ties), "best_orders_median": float(np.median(ties)), "only_one_pct": m((ties == 1) * 100),
                      "worst_order": m(every.max(0)), "best_order": m(best)}
    table(DATA / "less_distribution.csv", ["books_less", "shelves"], [[i, int((d == i).sum())] for i in range(int(d.max()) + 1)])

    # 図1：1段の例
    i = next(r for r in range(len(a)) if a[r] == 25 and b[r] == 21); row = k[i].tolist()
    p = min(itertools.permutations(range(5)), key=lambda p: BOOKS - longest_not_down([p[x] for x in row])); names = "ABCDE"
    order = "".join(names[p.index(v)] for v in range(5)); out["example"] = {"shelf": i + 1, "order": order, "kinds": "".join(names[x] for x in row)}
    fig, ax = plt.subplots(figsize=(10, 3.7))
    for y, col, s, t in ((1.35, ORANGE, kept_places(row), "A→B→C→D→E と決まっている：25冊を動かす"), (0, GREEN, kept_places([p[x] for x in row]), "→".join(order) + " の順を選ぶ：21冊を動かす")):
        assert len(s) == (15 if y else 19)
        for j, x in enumerate(row):
            on = j in s; ax.add_patch(plt.Rectangle((j + 0.06, y), 0.88, 0.85, color=col if on else LIGHT, alpha=1 if on else 0.55, lw=0))
            ax.text(j + 0.5, y + 0.42, names[x], ha="center", va="center", fontsize=9.5, color="white" if on else INK)
        ax.text(0, y + 0.93, t, fontsize=10.5, va="bottom")
    ax.set_xlim(0, 40); ax.set_ylim(-0.1, 2.6); ax.axis("off"); ax.set_title("同じ段でも、種類を並べる順で動かす本が変わる（濃い色＝動かさない本）", pad=10)
    save(fig, "a4109_one_shelf.png", SRC + f"。平均に近い段として、25冊と21冊になる最初の段（{i + 1}段目）を選んだ", y=0.04)
    # 図2：種類の数
    fig, ax = plt.subplots(figsize=(8, 4.4)); g = [2, 3, 4, 5, 6, 8, 10]; B = out["by_kinds"]
    ax.plot(g, [B[v]["fixed"]["mean"] for v in g], "o-", color=ORANGE, label="順が決まっている")
    ax.plot(g, [B[v]["eye_mean"]["mean"] for v in g], "s--", color=GRAY, label="目で決める（平均の場所の順）")
    ax.plot(g, [B[v]["free"]["mean"] for v in g], "o-", color=GREEN, label="いちばんよい順を選ぶ")
    for v in g:
        ax.text(v, B[v]["fixed"]["mean"] + 0.8, f"{round_half_up(B[v]['fixed']['mean'], 1)}", ha="center", fontsize=9); ax.text(v, B[v]["free"]["mean"] - 2.1, f"{round_half_up(B[v]['free']['mean'], 1)}", ha="center", fontsize=9)
    ax.set_ylim(0, 33); ax.set_xticks(g); ax.set_xlabel("種類の数（40冊を同じくらいの冊数ずつに分ける）"); ax.set_ylabel("動かす本（冊、3,000段の平均）"); ax.legend(frameon=False, loc="lower right", fontsize=10)
    ax.set_title("自由に選ぶと、動かす本は22冊の手前で頭打ちになる"); save(fig, "a4109_by_kinds.png", SRC)
    # 図3：始めの並び
    C = out["cases"]; f1 = lambda t: C[f"決まった順に並んでいた段から{t}冊戻した段"]; f2 = lambda t: C[f"種類ごとに集まっているが、順がでたらめだった段から{t}冊戻した段"]
    bars = [("でたらめな段（主な場）", out["main"])] + [(f"決まった順の段から\n{t}冊戻した", f1(t)) for t in (10, 20, 30)] + [(f"種類の順がでたらめな段から\n{t}冊戻した", f2(t)) for t in (10, 20, 30)]
    fig, ax = plt.subplots(figsize=(9, 5.2)); y = np.arange(len(bars))[::-1]
    ax.barh(y + 0.19, [r["fixed"]["mean"] for _, r in bars], 0.36, color=ORANGE, label="順が決まっている"); ax.barh(y - 0.19, [r["free"]["mean"] for _, r in bars], 0.36, color=GREEN, label="いちばんよい順を選ぶ")
    for v, (_, r) in zip(y, bars):
        ax.text(r["fixed"]["mean"] + 0.3, v + 0.19, f"{round_half_up(r['fixed']['mean'], 1)}", va="center", fontsize=9); ax.text(r["free"]["mean"] + 0.3, v - 0.19, f"{round_half_up(r['free']['mean'], 1)}", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in bars]); ax.set_xlim(0, 38); ax.set_xlabel("動かす本（冊、5種類）"); ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.set_title("順を選ぶ効き目は、始めの並びで大きく変わる"); save(fig, "a4109_by_start.png", SRC)
    return out


if __name__ == "__main__":
    t0 = time.process_time(); out = main()
    (RES / f"a{NO}_main.json").write_text(json.dumps(deep(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("場の確かめ", out["field_check"]["all_equal"], "CPU秒", round(time.process_time() - t0, 1))
