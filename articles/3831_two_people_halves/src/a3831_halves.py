"""3831 山を半分ずつ2人が5回差しこみ切りして重ね、そのあと全体を1回・2回だけ切ると、残る隣はでたらめな山に近いのに、上の12枚に入る「もとの上半分」の札の寄りは、始めの何%残るのか？（札の切り混ぜ）

上の24枚と下の24枚を別々に切ってから重ね、全体を0〜4回切る。残る隣と、上の12枚に入るもとの上半分の札の数を数える。
"""
import csv
import json
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, rounded, FIELD_EXPECTED, round_half_up, rng_of, new_decks, riffle, cut_many, left_neighbours,
                    mean_band, diff_band, share_band, random_neighbours, q_inv, RUNS, RES, DATA, save, BLUE, BROWN, PURPLE, INK, LIGHT)

NO = 3831
SRC = "出典：作成者が置いた架空のデータ（記事3831）。架空の絵札48枚の山を20,000回ずつ、乱数の種 3831"


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def r4(v):
    return round_half_up(v, 4)


def b4(band):
    """［値, 幅の下, 幅の上］を小数4桁に"""
    return [r4(v) for v in band]


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        w.writerows([list(r.values()) for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def show(x, nd=2):
    """図の文字：四捨五入（ちょうど半分は切り上げ）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def span(rows):
    """作り直し5通りの最小〜最大（列ごと）"""
    a = np.array(rows); return [[r4(lo), r4(hi)] for lo, hi in zip(a.min(0), a.max(0))]


def yerr(bands):
    a = np.array(bands); return [a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]]


RULES = {"1枚ずつ落とす（主な場）": {}, "平均2枚ずつかたまる": {"clump": 2}, "4対6に分ける": {"half": .4}, "半分は交互に落とす": {"neat": .5}}

WAYS = (("半分ずつ5回、重ねただけ", 5, 0), ("半分ずつ5回のあと、全体を1回", 5, 1), ("半分ずつ5回のあと、全体を2回", 5, 2), ("全体を5回", 0, 5))


def halves(seed, part, own, whole, **kw):
    """上下の24枚を別々に own 回切り、もとの上半分を上に重ねてから、全体を whole 回切る"""
    g = rng_of(seed, part); d = new_decks(); a, b = d[:, :24], d[:, 24:]
    for _ in range(own):
        a, b = riffle(a, g, **kw), riffle(b, g, **kw)
    return cut_many(np.concatenate([a, b], 1), g, riffle, whole, **kw)


def upper(d, end="top"):
    """上（下）の12枚に入っている、もとの上半分の札の数"""
    return ((d[:, :12] if end == "top" else d[:, 36:]) < 24).sum(1)


def sd_band(v):
    """標準偏差と幅（山を引き直した400回の2.5〜97.5%）"""
    v = v.astype(float); g = np.random.default_rng([NO, 9]); r = [v[g.integers(0, len(v), len(v))].std() for _ in range(400)]
    return float(v.std()), float(np.quantile(r, .025)), float(np.quantile(r, .975))


def one_whole_cut():
    """全体を1回だけ切ったときの、上の12枚に入るもとの上半分の札の数の割合（式。半分ずつ何回切ってあっても同じ）。
    上の12枚のうち a 枚が1つ目の山から、12−a 枚が2つ目の山から来る。1つ目の山が c 枚なら、2つ目の山の上には、もとの上半分が 24−c 枚だけ残っている"""
    p = np.zeros(13)
    for a in range(13):
        for r in range(37):
            p[a + min(12 - a, max(24 - a - r, 0))] += comb(12, a) * comb(36, r) / 2 ** 48
    m = float(p @ np.arange(13)); return p, m, float(((np.arange(13) - m) ** 2 @ p) ** .5)


def slow(own, whole, runs=2000):
    """別の作り：1枚ずつ落として、半分ずつの山と全体の山を切る"""
    g = rng_of(NO, 700 + 10 * own + whole); left, up = [], []

    def cut(d):
        c = g.binomial(len(d), .5); a, b, o = d[:c], d[c:], []
        while a or b:
            o.append((a if g.random() * (len(a) + len(b)) < len(a) else b).pop(0))
        return o
    for _ in range(runs):
        a, b = list(range(24)), list(range(24, 48))
        for _ in range(own):
            a, b = cut(a), cut(b)
        d = a + b
        for _ in range(whole):
            d = cut(d)
        left.append(sum(abs(x - y) == 1 for x, y in zip(d, d[1:]))); up.append(sum(x < 24 for x in d[:12]))
    return {"残る隣": b4(mean_band(left)), "上の12枚の平均": b4(mean_band(up)), "散らばり": r4(np.std(up))}


def read(d):
    u, w, n = upper(d), upper(d, "bottom"), left_neighbours(d)
    return {"残る隣": b4(mean_band(n)), "残る隣の10〜90%点": [int(q_inv(n, .1)), int(q_inv(n, .9))], "上の12枚の平均": b4(mean_band(u)), "散らばり": b4(sd_band(u)),
            "3〜9枚の外の山の%": b4(share_band((u < 3) | (u > 9))), "下の12枚の平均": b4(mean_band(w)), "下の12枚の散らばり": r4(w.std())}


def brief(d):
    u = upper(d); return {"残る隣": r4(left_neighbours(d).mean()), "上の12枚の平均": r4(u.mean()), "散らばり": r4(u.std())}


def kept(left, up):
    """でたらめな山からの隔たりが、番号順の山（残る隣47組、上の12枚は12枚とももとの上半分）の何%残っているか"""
    z = random_neighbours(); return {"残る隣の残り_%": r4((left - z) / (47 - z) * 100), "上への寄りの残り_%": r4((up - 6) / 6 * 100)}


def main():
    out = {"field_check": checked()}
    dk = {n: halves(NO, i, o, w) for i, (n, o, w) in enumerate(WAYS)}; whole5 = left_neighbours(dk["全体を5回"])
    out["main"] = {n: read(d) | {"残る隣の差（全体を5回との差）": b4(diff_band(left_neighbours(d), whole5))} for n, d in dk.items()}
    ran = np.argsort(rng_of(NO, 8).random((RUNS, 48)), 1)
    out["random"] = read(ran) | {"式": {"残る隣": r4(random_neighbours()), "上の12枚の平均": 6, "散らばり": r4((12 * .25 * 36 / 47) ** .5)}}
    p1, m1, s1 = one_whole_cut(); out["one_whole_cut_formula"] = {"平均": r4(m1), "散らばり": r4(s1), "3〜9枚の外の%": r4((p1[:3].sum() + p1[10:].sum()) * 100)}
    # 全体を切った回数と、半分ずつの回数を変える
    more = [(5, 3), (5, 4), (0, 1), (0, 2), (0, 3), (0, 4), (0, 6), (0, 7), (3, 1), (3, 2), (1, 2), (8, 1), (8, 2)]
    grid = [{"半分ずつの回数": o, "全体の回数": w, **brief(d)} for (n, o, w), d in zip(WAYS, dk.values())]
    grid += [{"半分ずつの回数": o, "全体の回数": w, **brief(halves(NO, 20 + i, o, w))} for i, (o, w) in enumerate(more)]
    grid.sort(key=lambda r: (r["半分ずつの回数"], r["全体の回数"])); out["grid"] = grid
    # 作り直しと、決まりを変えた値
    keys = [(n, k) for n, _, _ in WAYS for k in ("残る隣", "上の12枚の平均", "散らばり")]
    seeds = [NO * 100 + i for i in range(1, 6)]

    def remake(**kw):
        z = span([[brief(halves(s, i, o, w, **kw))[k] for i, (n, o, w) in enumerate(WAYS) for k in ("残る隣", "上の12枚の平均", "散らばり")] for s in seeds])
        t = {n: {} for n, _, _ in WAYS}
        for (n, k), v in zip(keys, z):
            t[n][k] = v
        return t
    out["remake"] = {"1枚ずつ落とす（主な場）": remake(), "平均2枚ずつかたまる": remake(clump=2)}
    out["rules"] = {r: {n: brief(halves(NO, i, o, w, **kw)) for i, (n, o, w) in enumerate(WAYS)} for r, kw in RULES.items()}
    of = lambda r: kept(r["残る隣"], r["上の12枚の平均"])
    out["kept"] = {"主な場": {n: kept(r["残る隣"][0], r["上の12枚の平均"][0]) for n, r in out["main"].items()}, "全体を1回の寄り（式）_%": kept(0, m1)["上への寄りの残り_%"],
                   "作り直し": {n: {a: [kept(r["残る隣"][i], r["上の12枚の平均"][i])[a] for i in (0, 1)] for a in ("残る隣の残り_%", "上への寄りの残り_%")} for n, r in out["remake"]["1枚ずつ落とす（主な場）"].items()},
                   "札の落ち方": {k: {n: of(r) for n, r in t.items()} for k, t in out["rules"].items()}}
    out["one_by_one"] = {n: slow(o, w) for n, o, w in WAYS}
    dump(out, "a3831_main.json")

    flat = lambda n, b: {n: b[0], n + "_幅の下": b[1], n + "_幅の上": b[2]}
    rows = [{"切り方": n, **flat("残る隣", r["残る隣"]), **flat("上の12枚の平均", r["上の12枚の平均"]), **flat("散らばり", r["散らばり"]), **flat("外の山の割合_%", r["3〜9枚の外の山の%"])} for n, r in list(out["main"].items()) + [("でたらめな山", out["random"])]]
    wcsv(RES / "kept.csv", [{"差しこみ切りの落ち方": k, "切り方": n, **r} for k, t in out["kept"]["札の落ち方"].items() for n, r in t.items()])
    wcsv(RES / "main.csv", rows); wcsv(RES / "grid.csv", grid)
    wcsv(RES / "rules.csv", [{"差しこみ切りの落ち方": r, "切り方": n, **v} for r, t in out["rules"].items() for n, v in t.items()])
    cnt = {n: np.bincount(upper(d), minlength=13) for n, d in list(dk.items()) + [("でたらめな山", ran)]}
    wcsv(DATA / "upper_counts.csv", [{"上の12枚に入るもとの上半分の枚数": k, **{n: int(c[k]) for n, c in cnt.items()}} for k in range(13)])

    # 図1 残る隣と散らばりを並べる
    lab = ["半分5回\n重ねただけ", "半分5回\n＋全体1回", "半分5回\n＋全体2回", "全体5回", "でたらめな\n山（式）"]; col = [BROWN, BROWN, BROWN, BLUE, "white"]
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.5))
    for ax, k, t in zip(axs, ("残る隣", "上の12枚の平均", "散らばり"), ("残る隣（組、平均）", "上の12枚に入るもとの上半分（枚、平均）", "その枚数の散らばり（枚、標準偏差）")):
        v = [r[k] for r in out["main"].values()] + [[out["random"]["式"][k]] * 3]; y = [q[0] for q in v]
        b = ax.bar(range(5), y, .62, color=col, edgecolor=[BROWN] * 3 + [BLUE, INK], yerr=yerr(v), ecolor=INK, error_kw=dict(lw=1)); b[4].set_linestyle(":")
        for i, q in enumerate(y):
            ax.text(i, q + max(y) * .025, show(q), ha="center", fontsize=10)
        ax.set_xticks(range(5), lab, fontsize=9); ax.set_ylim(0, max(y) * 1.14); ax.set_title(t, fontsize=11.5)
    fig.suptitle("残る隣はでたらめな山に近いのに、もとの上半分の札は上に寄ったまま（1枚ずつ落とす場）", fontsize=13); fig.tight_layout()
    save(fig, "a3831_main.png", SRC)

    # 図2 枚数の分布
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.1), sharey=True); x = np.arange(13)
    for ax, n, c in zip(axs, (WAYS[1][0], WAYS[2][0], WAYS[3][0]), (BROWN, BROWN, BLUE)):
        ax.bar(x, cnt[n] / RUNS * 100, .8, color=c, label="数えた山の割合"); ax.plot(x, cnt["でたらめな山"] / RUNS * 100, ":", marker="o", ms=4, color=INK, lw=1.2, label="でたらめな山")
        r = out["main"][n]; ax.set_title(f"{n}\n平均 {show(r['上の12枚の平均'][0])}枚・散らばり {show(r['散らばり'][0])}枚", fontsize=11); ax.set_xlabel("上の12枚に入るもとの上半分（枚）"); ax.set_xticks(range(0, 13, 2)); ax.set_ylim(0, 34); ax.legend(frameon=False, fontsize=9, loc="upper left")
    axs[0].set_ylabel("山の割合（%）"); fig.tight_layout()
    save(fig, "a3831_upper_counts.png", SRC)

    # 図3 全体を切る回数で決まる寄り
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3)); g5 = [r for r in grid if r["半分ずつの回数"] == 5]; g0 = [r for r in grid if r["半分ずつの回数"] == 0]
    for ax, k, z, t in ((axs[0], "残る隣", random_neighbours(), "残る隣（組、平均）"), (axs[1], "上の12枚の平均", 6, "上の12枚に入るもとの上半分（枚、平均）")):
        x0, y0 = [r["全体の回数"] for r in g0], [r[k] for r in g0]
        if k != "残る隣":
            x0, y0 = [0] + x0, [12] + y0
        ax.plot(x0, y0, "-o", color=BLUE, label="はじめから全体を切る"); ax.plot([r["全体の回数"] for r in g5], [r[k] for r in g5], "--s", color=BROWN, mfc="white", ms=8, label="半分ずつ5回切ったあと、全体を切る")
        ax.axhline(z, color=INK, ls=":", lw=1.2, label="でたらめな山（式）"); ax.set_xlabel("全体を切る回数（回）"); ax.set_title(t, fontsize=12); ax.set_ylim(0, None); ax.set_xticks(range(8)); ax.legend(frameon=False, fontsize=9.5)
    fig.suptitle("半分ずつ切っておくと残る隣は減るが、上への寄りは全体を切る回数だけで決まる", fontsize=13); fig.tight_layout()
    save(fig, "a3831_by_whole.png", SRC)


if __name__ == "__main__":
    main()
