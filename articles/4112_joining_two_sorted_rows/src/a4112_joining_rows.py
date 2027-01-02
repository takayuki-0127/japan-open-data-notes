"""番号の順に並んだ段2つを続けて1つの順に直すと、動かす本はでたらめな40冊の何割か"""
import csv, json, time
from common import *

NO = 4112
SRC = "作成者が置いた架空の本棚の1段（記事4112）。くり返しの乱数の種 4112"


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


from fractions import Fraction
from math import comb, factorial


def parts(n, top):
    """n 個の箱を、下の段ほど短く（同じでもよい）積む形の全部"""
    if n == 0: yield (); return
    for a in range(min(n, top), 0, -1):
        for r in parts(n - a, a): yield (a,) + r


def fewest_mean(n):
    """でたらめな n 冊の最少の平均（数え上げ）。形ごとの、数の入れ方の数を2乗して重みにし、1段目の長さを平均する"""
    tot = 0; s = 0
    for p in parts(n, n):
        col = [sum(1 for v in p if v > j) for j in range(p[0])]; h = 1
        for i, v in enumerate(p):
            for j in range(v): h *= v - j + col[j] - i - 1
        f = factorial(n) // h; s += f * f; tot += p[0] * f * f
    assert s == factorial(n)
    return n - float(Fraction(tot, s))


def two_rows(a, b):
    """並んだ a 冊と b 冊の段を続けたときの最少の平均（式）。番号の順に見て、左の段なら＋1、右なら−1と進む道の最高点から出す"""
    n = a + b; e = sum(1 if k <= a - b else comb(n, b + k) / comb(n, a) for k in range(1, a + 1))
    return n - (b + e)


def joined(z, sizes):
    """でたらめな段を sizes 冊ずつに区切り、それぞれを番号の順に並べて続ける"""
    c = np.cumsum((0,) + tuple(sizes)); return np.concatenate([np.sort(z[:, a:b], 1) for a, b in zip(c, c[1:])], 1)


def cuts(j, a=20):
    """2つの段の場合だけの別の数え方。番号 c までは左の段、c より大きい番号は右の段で残すとして、c を0から冊数まで動かす。
    返すのは、c ごとの、左の段から動かす本と右の段から動かす本"""
    n = j.shape[1]; left = np.zeros((len(j), n + 1), int); np.put_along_axis(left, j[:, :a], 1, 1); c = left.cumsum(1)
    return a - c, np.arange(n + 1) - c


def main():
    out = {"field_check": field()}
    e40, e20 = fewest_mean(40), fewest_mean(20); out["exact"] = {"random_40": e40, "random_20": e20, "rows_20_20": two_rows(20, 20), "pct": two_rows(20, 20) / e40 * 100,
        "rows_30_10": two_rows(30, 10), "pct_30_10": two_rows(30, 10) / e40 * 100, "rows_35_5": two_rows(35, 5), "pct_35_5": two_rows(35, 5) / e40 * 100, "rows_10_10": two_rows(10, 10), "pct_10_10": two_rows(10, 10) / e20 * 100, "rows_40_40": two_rows(40, 40)}
    def one(g):
        z = shelves(g); return z, fewest_moves(z), fewest_moves(joined(z, (20, 20)))
    z, f, r = one(fresh()); f0 = f.mean(); j = joined(z, (20, 20))
    out["main"] = {"random": m(f), "two_rows": m(r), "pct": float(r.mean() / f0 * 100), "pct_of_each_shelf": m(r / f * 100), "p10_p90": [float(v) for v in np.percentile(r, [10, 90])], "min_max": [int(r.min()), int(r.max())],
                   "not_less_than_random_shelves": int((r >= f).sum()), "from_left": m(insert_from_left(j)), "reversed_neighbours": m(reversed_neighbours(j))}
    re = [one(remake(i)) for i in range(1, 6)]; p = [float(c.mean() / b.mean() * 100) for _, b, c in re]; s = [float(c.mean()) for _, _, c in re]; out["remake"] = {"pct": p, "pct_min_max": [min(p), max(p)], "two_rows": s, "two_rows_min_max": [min(s), max(s)]}
    swap = np.concatenate([j[:, 20:], j[:, :20]], 1); r2 = fewest_moves(swap); out["better_side"] = {"books": m(np.minimum(r, r2)), "pct": float(np.minimum(r, r2).mean() / f0 * 100), "swap_is_fewer_pct": m((r2 < r) * 100)}
    # 段の分け方
    S = ((20, 20), (30, 10), (10, 30), (35, 5), (14, 13, 13), (10,) * 4, (8,) * 5, (5,) * 8, (2,) * 20); R = {}
    for q in S:
        v = fewest_moves(joined(z, q)); y = joined(z, q); R["・".join(map(str, q)) if len(q) < 4 else f"{q[0]}冊が{len(q)}段"] = {"rows": len(q), "books": m(v), "pct": float(v.mean() / f0 * 100), "formula": two_rows(*q) if len(q) == 2 else None, "all_but_longest": BOOKS - max(q), "reversed_neighbours": m(reversed_neighbours(y))}
    out["splits"] = R; table(RES / "splits.csv", ["rows", "number_of_rows", "books", "books_pm", "pct_of_random", "formula", "books_if_all_but_longest_row_move", "reversed_neighbours"], [[c, x["rows"], x["books"]["mean"], x["books"]["pm"], x["pct"], "" if x["formula"] is None else x["formula"], x["all_but_longest"], x["reversed_neighbours"]["mean"]] for c, x in R.items()])
    out["sizes"] = {}
    for n in (20, 80):
        y = shelves(fresh(), 5000, n); b, c = fewest_moves(y), fewest_moves(joined(y, (n // 2, n // 2))); out["sizes"][n] = {"random": m(b), "two_rows": m(c), "pct": float(c.mean() / b.mean() * 100)}
    # 番号の寄り
    rows = []
    for t in range(11):
        o = t / 10; g = fresh(); key = np.arange(BOOKS) / BOOKS * o + g.random((5000, BOOKS)) * (1 - o); side = key.argsort(1, kind="stable") + 1; y = joined(side, (20, 20))
        big = (y[:, :20] > 20).sum(1); v = fewest_moves(y); rows.append([o, v.mean(), half_width(v), v.mean() / e40 * 100, big.mean(), half_width(big), reversed_neighbours(y).mean()])
    out["leaning"] = {a[0]: {"books": a[1], "books_pm": a[2], "pct": a[3], "big_numbers_in_left_row": a[4], "reversed_neighbours": a[6]} for a in rows}
    table(RES / "leaning.csv", ["leaning", "books", "books_pm", "pct_of_random", "big_numbers_in_left_row", "big_numbers_pm", "reversed_neighbours"], rows)
    # どちらの段から動かすか
    A, B = cuts(j); tot = A + B; best = tot.min(1); at = tot == best[:, None]; ties = at.sum(1)
    out["which_row"] = {"mismatch_with_main_count": int((best != r).sum()), "ways_mean": m(ties), "only_one_way_pct": m((ties == 1) * 100), "from_left_row_mean_of_ways": m((A * at).sum(1) / ties),
                        "can_move_left_row_only_pct": m((at & (B == 0)).any(1) * 100), "can_move_right_row_only_pct": m((at & (A == 0)).any(1) * 100), "every_way_moves_both_pct": m(~(at & ((A == 0) | (B == 0))).any(1) * 100),
                        "smaller_side_mean": m((np.minimum(A, B) * at).sum(1) / ties)}
    table(DATA / "books_distribution.csv", ["books_moved", "two_rows_shelves", "random_shelves"], [[i, int((r == i).sum()), int((f == i).sum())] for i in range(BOOKS)])

    # 図1：1段の例
    i = next(k for k in range(len(r)) if r[k] == 16 and 7 <= (y1 := A[k][at[k]][0]) <= 9); c = int(np.flatnonzero(at[i])[0]); row = j[i].tolist(); keep = [(x <= c) if k < 20 else (x > c) for k, x in enumerate(row)]
    out["example"] = {"shelf": i + 1, "cut": c, "from_left": int(A[i, c]), "from_right": int(B[i, c])}; assert keep.count(False) == 16
    fig, ax = plt.subplots(figsize=(10, 3.1))
    for y, cells in ((1.5, [(k, x, o) for k, (x, o) in enumerate(zip(row, keep))]), (0, [(x - 1, x, keep[row.index(x)]) for x in range(1, 41)])):
        for k, x, o in cells:
            ax.add_patch(plt.Rectangle((k + 0.06 + (0.6 if y and k >= 20 else 0), y), 0.88, 0.85, color=BLUE if o else LIGHT, lw=0)); ax.text(k + 0.5 + (0.6 if y and k >= 20 else 0), y + 0.42, x, ha="center", va="center", fontsize=8.5, color="white" if o else INK)
    ax.text(0, 2.43, f"続けた直後：左の段から{out['example']['from_left']}冊、右の段から{out['example']['from_right']}冊を動かす", fontsize=10.5); ax.text(0, 0.93, "動かしたあと", fontsize=10.5)
    ax.set_xlim(0, 40.7); ax.set_ylim(-0.1, 2.85); ax.axis("off"); ax.set_title("つなぎ目は1か所でも、動かす本は16冊（濃い青＝動かさない本）", pad=8)
    save(fig, "a4112_one_shelf.png", SRC + f"。平均に近い段として、16冊で両方の段から動かす最初の段（{i + 1}段目）を選んだ", y=0.04)
    # 図2：段の分け方
    names = list(R); fig, ax = plt.subplots(figsize=(8.8, 4.8)); y = np.arange(len(names))[::-1]; ax.barh(y, [R[n]["books"]["mean"] for n in names], 0.6, color=BLUE)
    for v, n in zip(y, names): 
        b = R[n]["books"]["mean"]; inside = b > 8
        ax.text(b - 0.4 if inside else b + 0.4, v, f"{round_half_up(b, 1)}冊（{round_half_up(R[n]['pct'] / 10, 1)}割）", va="center", ha="right" if inside else "left", color="white" if inside else INK, fontsize=9.5)
    ax.axvline(e40, color=INK, ls=":", lw=1.5); ax.text(e40 + 0.2, len(names) - 0.4, "でたらめな40冊\n30.1冊（数え上げ）", fontsize=9, va="bottom"); ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(0, 37.5); ax.set_ylim(-0.5, len(names) - 0.4); ax.set_xlabel("動かす本（冊、10,000段の平均）")
    ax.set_title("並んだ段が短く多くなるほど、でたらめな段に近づく", pad=34); save(fig, "a4112_splits.png", SRC)
    # 図3：番号の寄り
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); x = [a[0] for a in rows]; ax.plot(x, [a[1] for a in rows], "o-", color=BLUE, label="動かす本"); ax.plot(x, [a[4] for a in rows], "s--", color=GRAY, label="左の段にある21番以上の本"); ax.axhline(e40, color=INK, ls=":", lw=1.5); ax.text(1.0, e40 - 1.6, "でたらめな40冊（数え上げ）", fontsize=9, ha="right")
    for a in rows[::2]: ax.text(a[0] + 0.01, a[1] + 0.8, f"{round_half_up(a[1], 1)}", fontsize=9)
    ax.set_xlim(-0.03, 1.05); ax.set_ylim(0, 33); ax.set_xlabel("左の段に小さい番号が寄る強さ（0＝でたらめに分ける、1＝左が1〜20番）"); ax.set_ylabel("冊（5,000段の平均）"); ax.legend(frameon=False, loc="center right", fontsize=10, bbox_to_anchor=(1, 0.62)); ax.set_title("2つの段の番号が入りまじらないほど、動かす本は少ない"); save(fig, "a4112_leaning.png", SRC)
    return out


if __name__ == "__main__":
    t0 = time.process_time(); out = main()
    (RES / f"a{NO}_main.json").write_text(json.dumps(deep(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("場の確かめ", out["field_check"]["all_equal"], "CPU秒", round(time.process_time() - t0, 1))
