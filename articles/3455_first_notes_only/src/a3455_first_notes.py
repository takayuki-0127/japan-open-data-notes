"""3455 上がる・下がる・同じの書き方で、曲の途中のどこからでも探す目録に比べて、曲の始めの9音だけを引く目録では、残る曲は何分の1になるのか？（旋律の探し方）

共通の場（場の種3453）を使う。どちらの目録にも曲の始めの9音を口ずさむ。始まりの所の乱数は、途中から口ずさむ確かめだけに使う。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の曲の目録（乱数の種 3453）"
BIAS = (("弱い", WEAK), ("主", MAIN), ("強い", STRONG))
REMAKES = tuple(345301 + i for i in range(5))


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


def times(a, b):
    """平均どうしの比（a÷b）と幅"""
    return list(boot_band(lambda x, y: x / y, a, b))


def lab(x, nd):
    """図に書く数（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"


def edge(ax, x, t):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5)


WAYS = (("three", "3通り", THREE), ("five", "5通り", FIVE), ("width", "音の幅", WIDTH))


def pair(songs, who, n, way, bias):
    """曲の始めの n 音を、どこからでも探す目録と始めだけの目録で引く"""
    c = songs[:SONGS]; x = sing(songs, who, np.zeros_like(who), n); r, t = find(c, x, way, who), find(c, x, way, who, start=0)
    assert r[1].all() and t[1].all()      # 始めから間違えずに口ずさむので、本当の1曲はどちらにも必ず残る
    p, q = float(expect_left(x, way, bias=bias).mean()), float(expect_left(x, way, bias=bias, length=n).mean())
    return {"anywhere": list(mean_band(r[0])), "start_only": list(mean_band(t[0])), "times": times(r[0], t[0]), **({"times_others": times(r[0] - 1, t[0] - 1)} if way is THREE else {}),      # others は本当の1曲を除いた比
            "formula_anywhere": p, "formula_start_only": q, "formula_times": p / q, "formula_times_others": (p - 1) / (q - 1), "median": [int(q_inv(r[0], .5)), int(q_inv(t[0], .5))],
            "one_anywhere_pct": pct(one(*r)), "one_start_only_pct": pct(one(*t))}, r[0], t[0]


def places(songs, who):
    """曲の数でなく、同じ動きが続く所の数の比（式）"""
    x = sing(songs, who, np.zeros_like(who), 9); p, q = chance(x, THREE).mean(), chance(x, THREE, length=9).mean(); w = LEN - 9 + 1
    return {"places": w, "count_of_places_ratio": float(w * p / q)}


def middle(songs, who, at, way):
    """途中から9音を口ずさんだ人が、始めだけの目録を引く"""
    n, h = find(songs[:SONGS], sing(songs, who, at, 9), way, who, start=0)
    return {"true_song_pct": pct(h), "only_others_pct": pct((n > 0) & ~h), "none_pct": pct(n == 0), "left": list(mean_band(n))}


def main():
    out = checked(); out["by_bias"] = {}; rows = []; data = []
    for nm, b in BIAS:
        s, w, a, _ = make_field(bias=b); g = {}
        for k, _, way in WAYS:
            g[k] = {}
            for n in (6, 9, 13):
                g[k][str(n)], r, t = pair(s, w, n, way, b); v = g[k][str(n)]
                rows.append({"bias": b, "way": k, "notes": n, "anywhere": v["anywhere"][0], "start_only": v["start_only"][0], "times": v["times"][0], "times_lo": v["times"][1], "times_hi": v["times"][2], "formula_times": v["formula_times"]})
                if b == MAIN and n == 9 and k != "five": data += [{"way": k, "ask": i + 1, "song": int(w[i]) + 1, "left_anywhere": int(r[i]), "left_start_only": int(t[i])} for i in range(ASKS)]
            g[k]["middle"] = middle(s, w, a, way)
        if b == MAIN: out["naive"] = places(s, w)
        out["by_bias"][nm] = g
    out["remake"] = []
    for z in REMAKES:
        s, w, a, _ = make_field(z); g = {"seed": z}
        for k, _, way in (WAYS[0], WAYS[2]):
            v = pair(s, w, 9, way, MAIN)[0]; m = middle(s, w, a, way)
            g[k] = {"anywhere": v["anywhere"][0], "start_only": v["start_only"][0], "times": v["times"][0], "one_anywhere_pct": v["one_anywhere_pct"][0], "one_start_only_pct": v["one_start_only_pct"][0], "middle_true_song_pct": m["true_song_pct"][0], "middle_only_others_pct": m["only_others_pct"][0]}
        out["remake"].append(g)
    dump(out, "a3455_main.json"); write(RES / "a3455_by_bias.csv", rows); write(DATA / "a3455_asks.csv", data)
    M = out["by_bias"]["主"]

    # 図1：2つの目録で残る曲（書き方と偏り）
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    for ax, (k, l, _) in zip(axs, (WAYS[0], WAYS[2])):
        for i, (nm, _) in enumerate(BIAS):
            v = out["by_bias"][nm][k]["9"]; y, z = v["anywhere"], v["start_only"]
            ax.plot((i, i), (z[0], y[0]), color=INK, lw=.8, ls=":", zorder=1); ax.plot(i, y[0], "o", color=BLUE, ms=11, label="途中のどこからでも探す目録" if i == 0 else None); ax.plot(i, z[0], "o", color=LIGHT, mec=INK, mew=.9, ms=11, label="曲の始めだけの目録" if i == 0 else None)
            if y[0] < 2 * z[0]:                  # 2つの点が重なる所は、1つにまとめて書く
                ax.text(i, y[0] * 1.35, f"{lab(y[0], 2)}と{lab(z[0], 2)}\n{lab(v['times'][0], 2)}分の1", ha="center", va="bottom", fontsize=9.5); continue
            ax.text(i + .09, y[0], lab(y[0], 1), va="center", fontsize=9.5); ax.text(i + .09, z[0], lab(z[0], 2), va="center", fontsize=9.5)
            ax.text(i + .05, np.sqrt(y[0] * z[0]), lab(v["times"][0], 1) + "分の1", va="center", fontsize=10.5)
        ax.set_yscale("log"); ax.set_yticks((1, 10, 100, 1000), ["1", "10", "100", "1,000"]); ax.minorticks_off(); ax.set_ylim(.7, 5000); ax.set_xticks(range(3), ["弱い偏り", "主の偏り", "強い偏り"]); ax.set_xlim(-.3, 2.6); ax.set_title(f"{l}の書き方")
    axs[0].set_ylabel("残る曲の平均（曲、対数の目盛り）"); axs[1].legend(frameon=False, fontsize=9.5, loc="upper right"); fig.suptitle("始めだけの目録で残る曲が何分の1になるかは、書き方で大きく分かれる", fontsize=13); fig.tight_layout()
    save(fig, "a3455_two_catalogs.png", SRC + "。目録5,000曲。曲の始めの9音を口ずさんだ4,000回の平均")

    # 図2：素朴な見込みから数えた値まで
    v = M["three"]["9"]; N = out["naive"]
    L = [("素朴な見込み：探す所が192か所から1か所", N["places"]), ("式：同じ動きが続く所の数の比", N["count_of_places_ratio"]), ("式：同じ曲の中の重なりを1曲と数える\n（本当の1曲を除く）", v["formula_times_others"]), ("式：本当の1曲も入れる", v["formula_times"]), ("数えた値（3通りの書き方）", v["times"][0]), ("数えた値（音の幅の書き方）", M["width"]["9"]["times"][0])]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (_, x) in enumerate(L):
        ax.barh(i, x, .62, color="white" if i < 4 else BLUE if i == 4 else ORANGE, ec=INK if i < 4 else "none", ls=":" if i < 4 else "-", lw=1.2); ax.text(x + 4, i, lab(x, 0 if i == 0 else 1) + "分の1", va="center", fontsize=10)
    for i, q in ((4, v["times"]), (5, M["width"]["9"]["times"])): ax.hlines(i, q[1], q[2], color=INK, lw=1.3)
    ax.set_yticks(range(6), [l for l, _ in L], fontsize=9.5); ax.invert_yaxis(); ax.set(xlim=(0, 232), xlabel="始めだけの目録にすると、残る曲が何分の1になるか")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, ls=":"), plt.Rectangle((0, 0), 1, 1, fc=BLUE), plt.Rectangle((0, 0), 1, 1, fc=ORANGE)], labels=["式・見込み", "数えた値：3通り", "数えた値：音の幅"], frameon=False, fontsize=9, loc="lower right")
    ax.set_title("192分の1にはならない：本当の1曲は、どちらの目録にも残る"); save(fig, "a3455_naive.png", SRC + "。目録5,000曲、曲の始めの9音、主の偏り。細い線は95%の幅")

    # 図3：途中から口ずさんだ人が始めだけの目録を引く
    fig, ax = plt.subplots(figsize=(9, 3.7)); lb = []; i = 0
    for k, l, _ in (WAYS[0], WAYS[2]):
        for nm, p in (("始めから", (100., 0., 0.)), ("途中から", [M[k]["middle"][c][0] for c in ("true_song_pct", "only_others_pct", "none_pct")])):
            x = 0
            for u, c, h in zip(p, (LIGHT, GRAY, "white"), ("本当の曲が残る", "別の曲だけが残る", "1曲も残らない")):
                ax.barh(i, u, .6, left=x, color=c, ec=INK, lw=.8, label=h if i == 0 else None)
                if u > 5: ax.text(x + u / 2, i, lab(u, 1) + "%", ha="center", va="center", fontsize=10)
                x += u
            if p[0] < 5: ax.text(101, i, f"本当の曲が残る\n{lab(p[0], 3)}%", va="center", fontsize=9)
            lb.append(f"{l}・{nm}口ずさむ"); i += 1
    ax.set_yticks(range(4), lb); ax.invert_yaxis(); ax.set(xlim=(0, 118), xlabel="口ずさんだ回の割合（%）"); ax.set_xticks(range(0, 101, 20)); ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper center", bbox_to_anchor=(.45, -.2))
    ax.set_title("始めだけの目録は、途中から口ずさむと本当の曲がほとんど残らない"); save(fig, "a3455_middle.png", SRC + "。目録5,000曲、9音、4,000回、主の偏り", y=-.14)


if __name__ == "__main__":
    main()
