"""2996 器が200個の場所Aと150個の場所Bを残る割合10%で比べると、多い少ないが逆に見える回は何%なのか？（かけらの数）

共通の場の作り方で、場所A（200個）と場所B（150個、同じ5:3:2）を1組とし、20,000組をつくる。
底の数・つないだ数・ふちの長さの合計・かけらの数を割り戻さずに比べ、Bの方が多い組（逆）と同じ組を数える。
場所Bだけ残る割合や割れ方を変えると、逆の割合がどう動くかも数える。
"""
import json
import time
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2996
SRC = "出典：作成者が置いた架空のデータ（記事2996、乱数の種 299600〜299609・299650〜299659）"
REMAKE = (29960100, 29960200, 29960300)    # 組を作り直す確かめの種の頭（A は +0〜4、B は +50〜54）
SMALL = (75, 45, 30)
WAYS = ("底の数", "つないだ数", "ふちの長さの合計", "かけらの数")
SH = np.array(COUNTS) / sum(COUNTS)


def m3(v):
    """回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """図に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def four(F, p):
    """4つの数え方［4×回］"""
    k = keep_even(F, p); return np.stack([count_base(k), count_linked(k), sum_rim(F, k), count_pieces(k)]).astype(float)


def rev(a, b):
    """数え方ごとの、Bの方が多い組・同じ組の割合（%）と、平均"""
    out = {}
    for i, w in enumerate(WAYS):
        out[w] = {"reversed_pct": m3(100. * (b[i] > a[i])), "same_pct": m3(100. * (b[i] == a[i])), "reversed_pairs": int((b[i] > a[i]).sum()), "pairs": len(a[i]),
                  "mean_a": float(a[i].mean()), "mean_b": float(b[i].mean()), "diff_swing": swing(a[i] - b[i])}
    return out


def base_formula(na, p, nb, q):
    """式：底の数が逆になる・同じになる割合（%）。残る・残らないの組み合わせを全部足す"""
    f = lambda n, r: np.array([comb(n, i) * r ** i * (1 - r) ** (n - i) for i in range(n + 1)])
    J = np.outer(f(na, p), f(nb, q)); i, j = np.indices(J.shape); return {"reversed_pct": float(100 * J[j > i].sum()), "same_pct": float(100 * J[j == i].sum())}


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    s0 = NO * 100; A, B = {}, {}
    put = lambda D, key, v: D.setdefault(key, []).append(v)
    for r in range(10):
        F = make_field(s0 + r); more = r < 5                     # 主な比べは10束、置き方を変えた比べは5束
        for p in (.1,) + ((.05, .2, .3) if more else ()): put(A, p, four(F, p))
        del F
        G = make_field(s0 + 50 + r, counts=SMALL)
        for p in (.1,) + ((.05, .2, .3, .11, .12, .15) if more else ()): put(B, p, four(G, p))
        del G
        if more:
            G = make_field(s0 + 50 + r, counts=SMALL, split=2); put(B, "fine", four(G, .1)); del G
            for nm, c in (("large", (30, 45, 75)), ("180", (90, 54, 36)), ("100", (50, 30, 20))): put(B, nm, four(make_field(s0 + 50 + r, counts=c), .1))
            G = make_field(s0 + r, split=2); put(A, "fine", four(G, .1)); del G
    A = {k: np.concatenate(v, 1) for k, v in A.items()}; B = {k: np.concatenate(v, 1) for k, v in B.items()}; H = 10000
    a5 = A[.1][:, :H]
    res["main"] = rev(A[.1], B[.1]); res["formula_base"] = base_formula(200, .1, 150, .1)
    lk = lambda q, split=1: 150 * (1 - none_share(q, split=split) @ SH); target = 200 * (1 - none_share(.1) @ SH); lo, hi = .1, .3
    for _ in range(60):
        c = (lo + hi) / 2; lo, hi = (c, hi) if lk(c) < target else (lo, c)
    res["formula_even"] = {"base_keep_pct_b": 100 * .1 * 200 / 150, "linked_keep_pct_b": 100 * lo, "linked_mean_a": float(target), "linked_mean_b": float(lk(.1)), "linked_mean_b_fine": float(lk(.1, 2))}
    sets = [("主な場（どちらも残る10%・同じ割れ方）", "主", A[.1], B[.1]), ("場所Bだけ片の数2倍", "割れ方", a5, B["fine"]), ("どちらも片の数2倍", "割れ方", A["fine"], B["fine"]), ("場所Bだけ大が多い（30・45・75個）", "割れ方", a5, B["large"]),
            ("場所Bだけ残る11%", "残る割合", a5, B[.11]), ("場所Bだけ残る12%", "残る割合", a5, B[.12]), ("場所Bだけ残る15%", "残る割合", a5, B[.15]), ("場所Bだけ残る20%", "残る割合", a5, B[.2][:, :H]),
            ("どちらも残る5%", "両方の残る割合", A[.05], B[.05]), ("どちらも残る20%", "両方の残る割合", A[.2], B[.2]), ("どちらも残る30%", "両方の残る割合", A[.3], B[.3]),
            ("場所Bが180個", "器の数", a5, B["180"]), ("場所Bが100個", "器の数", a5, B["100"])]
    res["settings"] = []
    for nm, kd, a, b in sets:
        z = rev(a, b); o = {"name": nm, "changed": kd, "pairs": a.shape[1]}
        for w, tag in zip(WAYS, ("base", "linked", "rim", "pieces")):
            o[tag + "_reversed_pct"] = z[w]["reversed_pct"]; o[tag + "_same_pct"] = z[w]["same_pct"][0]; o[tag + "_reversed_pairs"] = z[w]["reversed_pairs"]; o[tag + "_mean_a"] = z[w]["mean_a"]; o[tag + "_mean_b"] = z[w]["mean_b"]
        res["settings"].append(o)
    # 作り直し（1万組ずつ）
    res["remake"] = []
    for sd in REMAKE:
        a = np.concatenate([four(make_field(sd + r), .1) for r in range(5)], 1); b = []; f = []
        for r in range(5):
            b.append(four(make_field(sd + 50 + r, counts=SMALL), .1)); f.append(four(make_field(sd + 50 + r, counts=SMALL, split=2), .1))
        b, f = np.concatenate(b, 1), np.concatenate(f, 1)
        res["remake"].append({"seed_head": sd, "base": float(100 * (b[0] > a[0]).mean()), "linked": float(100 * (b[1] > a[1]).mean()), "base_b_fine": float(100 * (f[0] > a[0]).mean()), "linked_b_fine": float(100 * (f[1] > a[1]).mean())})
    json.dump(res, open(RES / "a2996_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", res["settings"]); write_csv(RES / "remake.csv", res["remake"])
    hist = []
    for i, w, st in ((0, "底の数", 2), (1, "つないだ数", 2)):
        for nm, a, b in (("同じ割れ方", A[.1], B[.1]), ("場所Bだけ片の数2倍", a5, B["fine"])):
            d = (a[i] - b[i]).astype(int); u, c = np.unique(d, return_counts=True); hist += [{"count_by": w, "place_b": nm, "a_minus_b": int(x), "pairs_pct": float(100 * y / len(d))} for x, y in zip(u, c)]
    write_csv(DATA / "difference.csv", hist)

    # 図1：割れ方で、確かに見える数え方が入れかわる
    S = {o["name"]: o for o in res["settings"]}; fig, ax = plt.subplots(figsize=(9, 4.7)); names = [sets[0][0], sets[2][0], sets[3][0], sets[1][0]]; X = np.arange(4)
    for dx, tag, c, h, lb in ((-.2, "base", ORANGE, "..", "底の数"), (.2, "linked", BLUE, "", "つないだ数")):
        v, e = err([S[n] for n in names], tag + "_reversed_pct"); ax.bar(X + dx, v, .38, yerr=e, color=c, hatch=h, edgecolor="white", error_kw={"ecolor": INK, "elinewidth": 1}, label=lb)
        for i, z in zip(X, v): ax.text(i + dx, z + 1.8, t(z, 1) + "%" if z > 0 else "1万組で0", ha="center", fontsize=10)
    ax.set_xticks(X); ax.set_xticklabels(["同じ割れ方\n（主な場）", "どちらも\n片の数2倍", "場所Bだけ\n大が多い", "場所Bだけ\n片の数2倍"]); ax.set_ylim(0, 100); ax.set_ylabel("器の少ない場所Bの方が多く見える組（%）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("場所Bだけ細かく割れていると、つないだ数の方が逆に見える")
    save(fig, "a2996_reversed.png", SRC + "。残る割合10%。縦の細い線は平均の幅")

    # 図2：場所Bだけ残る割合が違う
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); q = [10, 11, 12, 15, 20]; rs = [S[sets[0][0]]] + [S[f"場所Bだけ残る{z}%"] for z in q[1:]]
    for tag, c, ls, mk, lb in (("base", ORANGE, "--", "s", "底の数"), ("linked", BLUE, "-", "o", "つないだ数")):
        v, e = err(rs, tag + "_reversed_pct"); ax.errorbar(q, v, yerr=e, color=c, ls=ls, marker=mk, ms=7, ecolor=INK, elinewidth=1, label=lb)
        for x, z in zip(q, v): up = tag == "base"; ax.text(x + (-.15 if up else .15), z + (3 if up else -6), t(z, 1), ha="right" if up else "left", fontsize=9.5)
    ax.axhline(50, color=INK, ls=":", lw=1.2); ax.text(10, 51.5, "半分の組", fontsize=9); ax.set_xticks(q); ax.set_xlim(9.2, 21); ax.set_ylim(-7, 104); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("場所B（150個）の残る割合（%）。場所A（200個）は10%のまま"); ax.set_ylabel("場所Bの方が多く見える組（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("場所Bの方がよく残っていると、どちらの数え方でも逆が増える")
    save(fig, "a2996_by_keep.png", SRC + "。縦の細い線は平均の幅")

    # 図3：差の分布
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex="col")
    for j, (w, c, st, lim) in enumerate((("底の数", ORANGE, 1, (-22, 28)), ("つないだ数", BLUE, 2, (-46, 56)))):
        for i, nm in enumerate(("同じ割れ方", "場所Bだけ片の数2倍")):
            ax = axes[i, j]; r = [z for z in hist if z["count_by"] == w and z["place_b"] == nm]; d = np.array([z["a_minus_b"] for z in r]); y = np.array([z["pairs_pct"] for z in r]); b = np.floor(d / st) * st; u = np.unique(b); h = np.array([y[b == z].sum() for z in u])
            ax.bar(u + st / 2 - .5, h, st * .9, color=np.where(u < 0, INK, c)); ax.axvline(-.5, color=INK, ls=":", lw=1.2); ax.set_title(f"{w}・{nm}", fontsize=11.5); ax.set_xlim(*lim); ax.set_ylim(0, h.max() * 1.25)
            ax.text(.02, .88, f"逆 {t(y[d < 0].sum(), 1)}%", transform=ax.transAxes, fontsize=10)
        axes[1, j].set_xlabel(f"場所A − 場所B の{w}")
    for i in (0, 1): axes[i, 0].set_ylabel("組の割合（%）")
    fig.suptitle("場所Aと場所Bの差（黒い所が逆に見える組）", fontsize=13); fig.tight_layout()
    save(fig, "a2996_difference.png", SRC + "。残る割合10%。つないだ数は2個ごとにまとめた")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
