"""3460 上がる・下がるを大きいと小さいに分けた5通りの書き方は、13音・間違い10%のとき、3通りの書き方と音の幅の書き方より、1曲に決まる割合が高いのか、低いのか、何ポイントなのか？（旋律の探し方）

共通の場（場の種3453）を使う。3つの書き方を同じ口ずさみで比べ、音の数・間違いの割合・大きいと小さいの境を替える。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の曲の目録（乱数の種 3453）"
BIAS = (("弱い", WEAK), ("主", MAIN), ("強い", STRONG))
REMAKES = tuple(345301 + i for i in range(5))
WAYS = (("three", "3通り", THREE, BLUE), ("five", "5通り", FIVE, GREEN), ("width", "音の幅", WIDTH, ORANGE))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def pct(v):
    """印（回ごと）の割合（%）と幅。幅は0〜100%で止める"""
    m, lo, hi = mean_band(v)
    return [100 * m, max(100 * lo, 0.0), min(100 * hi, 100.0)]


def gap(a, b):
    """同じ回どうしの差 a−b（ポイント）と幅"""
    return [100 * x for x in mean_band(np.asarray(a, float) - np.asarray(b, float))]


def lab(x, nd):
    """図に書く数（四捨五入）。3桁のときは終わりの0を落とす"""
    t = f"{round_half_up(round(x, 9), nd):,.{nd}f}"
    return t.rstrip("0").rstrip(".") if nd == 3 else t


def edge(ax, x, t):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5)


def plain_check(songs, x, way, who, wrong, asks=60):
    """別の作り：始めの asks 回を、目録の全部の続きと1つずつ照らして数え直し、(残る曲の数, 本当の曲があるか) を返す"""
    m = moves(songs, way); q = moves(x[:asks], way); k = q.shape[1]; r = []
    for i in range(asks):
        d = sum((m[:, j:m.shape[1] - k + 1 + j] != q[i, j]).astype(np.int8) for j in range(k)); ok = d.min(1) <= wrong; r.append((int(ok.sum()), bool(ok[who[i]])))
    return r


def differ(plain, n, has):
    """数え直しとの食い違いの数"""
    return sum(int(a != int(n[i])) + int(b != bool(has[i])) for i, (a, b) in enumerate(plain))


def border(c):
    """幅 c 以上を「大きい」とする5通りの書き方"""
    d = np.arange(-REACH, REACH + 1); return np.sign(d) * (1 + (np.abs(d) >= c)) + 2, 5


def judge(cat, x, who):
    """3つの書き方の、1曲に決まる割合・差・本当の曲が残る割合・別の1曲だけが残る割合。回ごとの値も返す"""
    r = {k: find(cat, x, way, who) for k, _, way, _ in WAYS}; h = {k: one(*v) for k, v in r.items()}
    return {"one": {k: pct(v) for k, v in h.items()}, "five_minus_three": gap(h["five"], h["three"]), "five_minus_width": gap(h["five"], h["width"]),
            "has": {k: pct(v[1]) for k, v in r.items()}, "left": {k: list(mean_band(v[0])) for k, v in r.items()}, "wrong_one": {k: pct((v[0] == 1) & ~v[1]) for k, v in r.items()}}, r, h


def main():
    out = checked(); out["by_bias"] = {}; rows = []
    for nm, b in BIAS:
        s, w, a, e = make_field(bias=b); C = s[:SONGS]; out["by_bias"][nm] = {}
        for n in range(8, 17):
            x = slip(sing(s, w, a, n), e, .1); g, r, h = judge(C, x, w); out["by_bias"][nm][str(n)] = g
            rows.append({"bias": nm, "notes": n, **{f"one_{k}": g["one"][k][0] for k in g["one"]}, "five_minus_three": g["five_minus_three"][0], "five_minus_width": g["five_minus_width"][0], "lo": g["five_minus_width"][1], "hi": g["five_minus_width"][2]})
            if n == 13:
                B = {str(c): one(*find(C, x, border(c), w)) for c in (2, 3, 4, 5)}; out.setdefault("by_border", {})[nm] = {c: {"one": pct(v), "minus_width": gap(v, h["width"])} for c, v in B.items()}
                if b == MAIN:
                    out["plain_check"] = {"asks": 60, "compared": 360, "differ": sum(differ(plain_check(C, x, way, w, 0), *r[k]) for k, _, way, _ in WAYS)}
                    write(DATA / "per_ask.csv", [{"ask": i + 1, "song": int(w[i]) + 1, "start": int(a[i]) + 1, **{f"left_{k}": int(r[k][0][i]) for k in r}, **{f"has_{k}": int(r[k][1][i]) for k in r}} for i in range(ASKS)])
        if b == MAIN:
            out["by_rate"] = {str(p): judge(C, slip(sing(s, w, a, 13), e, p), w)[0] for p in (0., .05, .1, .2)}
            d = moves(C, FIVE); out["five_share_pct"] = (100 * np.bincount(d.ravel(), minlength=5) / d.size).tolist()
    out["remake"] = []
    for z in REMAKES:
        s, w, a, e = make_field(z); r = {"seed": z}
        for n in (9, 11, 13):
            g = judge(s[:SONGS], slip(sing(s, w, a, n), e, .1), w)[0]; r |= {f"{k}_{n}": g["one"][k][0] for k in g["one"]} | {f"five_minus_three_{n}": g["five_minus_three"][0], f"five_minus_width_{n}": g["five_minus_width"][0]}
        out["remake"].append(r)
    dump(out, "a3460_main.json"); write(RES / "by_notes.csv", rows); write(RES / "remake.csv", out["remake"]); G = out["by_bias"]; MK = {"three": "o", "five": "^", "width": "s"}

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, n in zip(axs, ("9", "13")):
        for i, (k, l, _, c) in enumerate(WAYS): v = G["主"][n]["one"][k]; ax.bar(i, v[0], .6, color=c, label=f"{l}の書き方"); edge(ax, i, v); ax.text(i, v[2] + .8, lab(v[0], 3) + "%", ha="center", fontsize=10)
        ax.set_xticks(range(3), [l for _, l, _, _ in WAYS]); ax.set(ylim=(0, 42), title=f"{n}音を口ずさんだとき")
    axs[0].set_ylabel("1曲に決まる割合（%）"); axs[0].legend(frameon=False, fontsize=9, loc="upper left"); fig.suptitle("間違い10%：9音では音の幅の書き方、13音では5通りの書き方がいちばん高い", fontsize=13); fig.tight_layout(); save(fig, "a3460_9_and_13.png", SRC + "。主の偏り、目録5,000曲、4,000回。細い縦線は95%の幅")

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.7), sharey=True); S = range(8, 17)
    for ax, (nm, _) in zip(axs, BIAS):
        for k, l, _, c in WAYS: ax.plot(S, [G[nm][str(n)]["one"][k][0] for n in S], "-" + MK[k], color=c, ms=5, label=f"{l}の書き方")
        ax.set_xticks(S); ax.set(ylim=(0, 52), xlabel="口ずさんだ音の数", title=nm + ("偏り" if nm != "主" else "の偏り"))
    axs[0].set_ylabel("1曲に決まる割合（%）"); axs[0].legend(frameon=False, fontsize=9, loc="upper left"); fig.suptitle("5通りと音の幅の上下は、口ずさむ音の数で入れかわる（間違い10%）", fontsize=13); fig.tight_layout(); save(fig, "a3460_by_notes.png", SRC + "。目録5,000曲、4,000回")

    fig, ax = plt.subplots(figsize=(8.8, 4.8)); H = out["by_border"]["主"]; w0 = G["主"]["13"]["one"]["width"][0]
    for i, c in enumerate(H): v = H[c]["one"]; ax.bar(i, v[0], .55, color=GREEN, label="5通りの書き方" if i == 0 else None); edge(ax, i, v); ax.text(i, v[1] - 2.5, lab(v[0], 3) + "%", ha="center", fontsize=11, color="white")
    ax.axhline(w0, color=ORANGE, lw=1.8, label=f"音の幅の書き方（{lab(w0, 3)}%）"); ax.set_xticks(range(len(H)), [f"幅{c}から" + ("（主）" if c == "3" else "") for c in H]); ax.set(ylim=(0, 43), xlabel="「大きい」に入れる幅", ylabel="1曲に決まる割合（%）", title="13音・間違い10%：大きいと小さいの境で、音の幅より上にも下にもなる"); ax.legend(frameon=False, loc="upper left", ncols=2); save(fig, "a3460_border.png", SRC + "。主の偏り、目録5,000曲、4,000回。細い縦線は95%の幅")


if __name__ == "__main__":
    main()
