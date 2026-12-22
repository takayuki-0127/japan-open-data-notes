"""3076 割合が1%と1.2%で違う1つの語だけを頼りに2人を見分けるには、9割当てるのに何語の文が要るか（書き手の見分け）

主な答えは式の値（回数の出る割合を全部足す）。確かめに、10万回ずつ引いて数える（乱数の種 [3076, 1]）。
"""
import json
import time
from math import erf, sqrt
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, write_text, distance, hit, mean_band, field_check, rounded, round_half_up, save, FIELD_EXPECTED, BLOCK, DATA, RES, BLUE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3076）。"
P, Q, GOAL = .01, .012, 90
Z90 = 1.2815515655446004                          # 左右対称の山の形で、下から90%の所
LENS = (200, 500, 1000, 2000, 5000, 10000, 17000, 18000, 20000, 30000)
PAIRS = ((.01, .012), (.01, .015), (.01, .02), (.04, .048), (.00375, .0045))
REMAKE = (306901, 306902, 306903, 306904, 306905)
LOGF = np.concatenate([[0], np.cumsum(np.log(np.arange(1, 60001)))])



def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3069）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def spread(rows, key):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    v = [r[key][0] if isinstance(r[key], list) else r[key] for r in rows]
    return [min(v), max(v)]


def grow(F, lengths):
    """文を100語ずつ書き足し、lengths の長さごとに（長さ, 文での割合）を返す"""
    x = 0
    for k in range(max(lengths) // BLOCK):
        x = x + write_text(F["rate"], BLOCK, F["seed"], start=k)
        if BLOCK * (k + 1) in lengths:
            yield BLOCK * (k + 1), x / (BLOCK * (k + 1))


def pmf(n, p):
    """n 語の文に、割合 p の語が0〜n 回出る割合"""
    k = np.arange(n + 1); return np.exp(LOGF[n] - LOGF[k] - LOGF[n - k] + k * np.log(p) + (n - k) * np.log1p(-p))


def two(n, p=P, q=Q):
    """割合 p と q の2人を1語だけで見分ける当たる割合（%）。文での割合が近い方を選び、ちょうど真ん中は半分ずつ"""
    c = n * (p + q) / 2; k = np.arange(n + 1); tie = np.abs(k - c) < 1e-7; lo, hi = (k < c) & ~tie, (k > c) & ~tie; a, d = pmf(n, p), pmf(n, q)
    u, v = 100 * float(a[lo].sum() + .5 * a[tie].sum()), 100 * float(d[hi].sum() + .5 * d[tie].sum())
    return {"hit": (u + v) / 2, "hit_low": u, "hit_high": v, "tie": 50 * float(a[tie].sum() + d[tie].sum())}


def smooth_words(p, q):
    """近似の式：9割当てるのに要る語数"""
    return (Z90 * (sqrt(p * (1 - p)) + sqrt(q * (1 - q))) / abs(q - p)) ** 2


def smooth_hit(n, p=P, q=Q):
    """近似の式：n 語での当たる割合（%）。出る回数のばらつきを左右対称の山の形とみなす"""
    f = lambda r: .5 * (1 + erf(abs(q - p) / 2 * sqrt(n / (r * (1 - r))) / sqrt(2)))
    return 50 * (f(p) + f(q))


def need(p, q):
    """当たる割合が初めて9割に届く語数と、それより先でずっと9割以上になる語数（近似の値の前後7%を1語ずつ調べる）"""
    a = smooth_words(p, q); N = np.arange(int(a * .93), int(a * 1.07)); v = np.array([two(int(n), p, q)["hit"] for n in N])
    assert v[0] < GOAL <= v[-1]
    return {"low": p, "high": q, "smooth": a, "first": int(N[v >= GOAL][0]), "always": int(N[v < GOAL][-1]) + 1}, N, v


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    main_need, N, V = need(P, Q); out["main"] = main_need; n = main_need["always"]
    out["at_always"] = two(n); out["at_first"] = two(main_need["first"])
    out["between"] = {"lengths": n - main_need["first"], "below_goal": int((V[(N >= main_need["first"]) & (N < n)] < GOAL).sum())}
    out["by_length"] = [{"length": m, **two(m), "smooth_hit": smooth_hit(m)} for m in LENS]
    out["pairs"] = [main_need] + [need(p, q)[0] for p, q in PAIRS[1:]]
    # 確かめ：10万回ずつ数える
    g = np.random.default_rng([3076, 1]); k = g.binomial(n, [P, Q], (100000, 2)) / n; mid = (P + Q) / 2
    ok = np.where(np.isclose(k, mid, atol=1e-12), .5, np.stack([k[:, 0] < mid, k[:, 1] > mid], 1)); out["counted"] = {"length": n, "hit": list(mean_band(100 * ok.mean(1)))}
    out["rate_from_sample"] = []
    for s in (20000, 100000):                          # 2人の割合を手本から見込む
        h = g.binomial(s, [P, Q], (100000, 2)) / s; d = np.abs(k[:, :, None] - h[:, None]); a, b = d[:, [0, 1], [0, 1]], d[:, [0, 1], [1, 0]]
        out["rate_from_sample"].append({"sample": s, "length": n, "hit": list(mean_band(100 * np.where(a == b, .5, a < b).mean(1))), "order_flipped_pct": float(100 * (h[:, 0] > h[:, 1]).mean())})
    # 確かめ：共通の場の1人目と2人目を30個の語で見分ける
    F = make_field(); out["thirty_words"] = [{"length": m, "hit": list(mean_band(hit(distance(x[:, :2], F["sample"][:, :2]))))} for m, x in grow(F, (100, 200, 300, 400, 500))]; del F
    out["thirty_words_remake_200"] = []
    for j in REMAKE:
        G = make_field(j); x = write_text(G["rate"], 200, j) / 200; out["thirty_words_remake_200"].append({"seed": j, "hit": list(mean_band(hit(distance(x[:, :2], G["sample"][:, :2]))))}); del G, x
    out["thirty_words_remake_range"] = spread(out["thirty_words_remake_200"], "hit")
    (RES / "a3076_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_length.csv", out["by_length"]); write_csv(RES / "pairs.csv", out["pairs"])
    z = (N >= 17700) & (N <= 18100); write_csv(DATA / "near_90.csv", [{"length": int(a), "hit": float(b)} for a, b in zip(N[z], V[z])])

    # ---- 図1：文の長さと当たる割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.7)); L = np.arange(250, 30001, 250)
    ax.plot(L, [two(int(m))["hit"] for m in L], color=BLUE, lw=2, label="当たる割合（出る回数の割合を全部足した値）"); ax.plot(L, [smooth_hit(m) for m in L], color=GRAY, ls="--", lw=1.6, label="近似の式")
    ax.axhline(GOAL, color=INK, ls=":", lw=1.3, label="9割の線")
    for m, dx, dy in ((1000, 600, -3.2), (5000, 600, -3), (10000, 600, -3), (n, 500, -3.4)):
        v = two(m)["hit"]; ax.plot(m, v, "o", color=BLUE, ms=6); ax.text(m + dx, v + dy, f"{m:,}語で{num(v, 1)}%", fontsize=9.5)
    ax.set_xlim(0, 30000); ax.set_ylim(50, 100); ax.set_xticks(range(0, 30001, 5000)); ax.set_xticklabels([f"{m:,}" for m in range(0, 30001, 5000)]); ax.set_xlabel("文の長さ（語）"); ax.set_ylabel("当たる割合（%、縦軸は50%から）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("1%と1.2%の語1つでは、9割に約1万8千語かかる")
    save(fig, "a3076_hit_by_length.png", SRC + "式の値。でたらめに選ぶと50%")

    # ---- 図2：9割のあたりの細かい上下 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); ax.plot(N[z], V[z], color=BLUE, lw=1, label="当たる割合（1語刻み）"); ax.plot(N[z], [smooth_hit(m) for m in N[z]], color=GRAY, ls="--", lw=1.6, label="近似の式"); ax.axhline(GOAL, color=INK, ls=":", lw=1.3, label="9割の線")
    for m, t, dx, ha in ((main_need["first"], "初めて届く", -8, "right"), (n, "ここから先はずっと9割以上", 8, "left")):
        v = two(m)["hit"]; ax.plot(m, v, "o", color=BLUE, ms=6); ax.annotate(f"{m:,}語\n{t}", (m, v), (m + dx, 90.17 if ha == "right" else 89.84), ha=ha, fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xlim(17700, 18100); ax.set_ylim(89.7, 90.35); ax.set_xticks(range(17700, 18101, 100)); ax.set_xticklabels([f"{m:,}" for m in range(17700, 18101, 100)]); ax.set_xlabel("文の長さ（語）"); ax.set_ylabel("当たる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=3)
    ax.set_title("回数は整数なので、1語増やすと当たる割合が下がることもある")
    save(fig, "a3076_near_90.png", SRC + "式の値。縦軸は89.7〜90.35%だけを大きくして描いた")

    # ---- 図3：割合の組ごとの長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.3)); R = sorted(out["pairs"], key=lambda r: -r["always"]); ys = np.arange(5)[::-1]
    ax.barh(ys, [r["always"] for r in R], color=BLUE, height=.58, label="ずっと9割以上になる長さ"); ax.plot([r["smooth"] for r in R], ys, "D", color=GRAY, mec=INK, mew=.6, ms=7, label="近似の式")
    for y, r in zip(ys, R):
        ax.text(max(r["always"], r["smooth"]) + 900, y, f"{r['always']:,}語", va="center", fontsize=10)
    f = lambda v: f"{round_half_up(100 * v, 3):g}%"
    ax.set_yticks(ys); ax.set_yticklabels([f"{f(r['low'])}と{f(r['high'])}（{num(r['high'] / r['low'], 1)}倍）" for r in R]); ax.set_xlim(0, 57000); ax.set_xticks(range(0, 50001, 10000)); ax.set_xticklabels([f"{m:,}" for m in range(0, 50001, 10000)]); ax.set_xlabel("文の長さ（語）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("同じ1.2倍の違いでも、よく出る語ほど短い文で9割に届く")
    save(fig, "a3076_pairs.png", SRC + "式の値。2人の本当の割合は分かっているとする")
    print("all_equal", out["field_check"]["all_equal"], round(time.time() - t0, 1), "秒")


if __name__ == "__main__":
    main()
