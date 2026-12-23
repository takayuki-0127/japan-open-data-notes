"""3457 1音ごとに10%で高さを間違えると、9音の続きで本当の曲が見つからない割合は、上がる・下がる・同じの書き方と音の幅の書き方とで何ポイント違うのか？（旋律の探し方）

共通の場（場の種3453）を使う。9音を1音ごとに10%で間違えて口ずさみ、3つの書き方で本当の曲が残らない回を数える。場面の乱数は使わない。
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


SIZES = (("上下1だけ", 1), ("上下2だけ", 2), ("上下5だけ", 5))


def lost(cat, y, who):
    """書き方ごとの、本当の曲が見つからない印と、残る曲の数"""
    r = {k: find(cat, y, way, who) for k, _, way, _ in WAYS}
    return {k: ~v[1] for k, v in r.items()}, r


def pack_lost(L):
    return {**{k: pct(v) for k, v in L.items()}, "width_minus_three": gap(L["width"], L["three"])}


def main():
    out = checked(); out["by_bias"] = {}; rows = []
    for nm, b in BIAS:
        s, w, a, e = make_field(bias=b); C = s[:SONGS]; x = sing(s, w, a, 9); y = slip(x, e, .1); L, R = lost(C, y, w); g = pack_lost(L)
        g["one_pct"] = {k: pct(one(*R[k])) for k in R}; g["left_mean"] = {k: list(mean_band(R[k][0])) for k in R}
        hit = e[:, :9, 0] < .1; c = hit.sum(1); sign = np.where(e[:, :9, 1] < .5, -1, 1); g["by_size"] = {}
        for t, k in SIZES: g["by_size"][t] = pack_lost(lost(C, x + k * hit * sign, w)[0])
        same = (moves(y, THREE) == moves(x, THREE)).all(1); found = ~L["three"]
        g["three_found"] = {"no_mistake": pct(c == 0), "mistake_but_same_moves": pct((c > 0) & same), "same_moves": pct(same), "elsewhere": pct(found & ~same), "found": pct(found)}
        g["found_by_mistakes"] = {str(k): {"asks": int((c == k).sum()), **{j: pct(~L[j][c == k]) for j in L}} for k in range(4)}
        ends = (c == 1) & (hit[:, 0] | hit[:, 8]); mid = (c == 1) & ~ends
        g["one_mistake_three"] = {"end": [int(ends.sum()), *pct(found[ends])], "middle": [int(mid.sum()), *pct(found[mid])]}
        out["by_bias"][nm] = g
        if b == MAIN:
            out["plain_check"] = {"asks": 60, "compared": 360, "differ": sum(differ(plain_check(C, y, way, w, 0), *R[k]) for k, _, way, _ in WAYS)}
            write(DATA / "per_ask.csv", [{"ask": i + 1, "song": int(w[i]) + 1, "start": int(a[i]) + 1, "wrong_notes": int(c[i]), **{f"lost_{k}": int(L[k][i]) for k in L}, **{f"left_{k}": int(R[k][0][i]) for k in R}} for i in range(ASKS)])
            out["by_rate"] = {}; out["by_notes"] = {}
            for p in (.05, .1, .2): out["by_rate"][str(p)] = {**pack_lost(lost(C, slip(x, e, p), w)[0]), "formula_width": 100 * (1 - (1 - p) ** 9)}
            for n in range(6, 14): out["by_notes"][str(n)] = {**pack_lost(lost(C, slip(sing(s, w, a, n), e, .1), w)[0]), "formula_width": 100 * (1 - .9 ** n)}
    out["remake"] = []
    for z in REMAKES:
        s, w, a, e = make_field(z); L, _ = lost(s[:SONGS], slip(sing(s, w, a, 9), e, .1), w); g = pack_lost(L); out["remake"].append({"seed": z, **{k: v[0] for k, v in g.items()}})
    dump(out, "a3457_main.json"); write(RES / "remake.csv", out["remake"])
    add = lambda kind, key, g: rows.extend({"setting": kind, "value": key, "way": k, "lost_pct": g[k][0], "lo": g[k][1], "hi": g[k][2]} for k in ("three", "five", "width"))
    for nm, _ in BIAS: add("偏り", nm, out["by_bias"][nm])
    for t, _ in SIZES: add("ずれ", t, out["by_bias"]["主"]["by_size"][t])
    for p, g in out["by_rate"].items(): add("間違いの割合", p, g)
    for n, g in out["by_notes"].items(): add("音の数", n, g)
    write(RES / "by_setting.csv", rows); M = out["by_bias"]["主"]; f9 = out["by_rate"]["0.1"]["formula_width"]

    def bars(ax, groups, nd=1, up=2):
        for i, (t, g) in enumerate(groups):
            for j, (k, l, _, c) in enumerate(WAYS):
                p = i + (j - 1) * .28; ax.bar(p, g[k][0], .27, color=c, label=f"{l}の書き方" if i == 0 else None); edge(ax, p, g[k]); ax.text(p, g[k][2] + up, lab(g[k][0], nd), ha="center", fontsize=8.5)
        ax.set_xticks(range(len(groups)), [t for t, _ in groups])

    fig, ax = plt.subplots(figsize=(8.8, 4.8)); bars(ax, [(nm + ("偏り" if nm != "主" else "の偏り"), out["by_bias"][nm]) for nm, _ in BIAS]); ax.axhline(f9, color=INK, ls=":", lw=1.3, label="1音も間違えない割合から出した式の値（音の幅）")
    ax.set(ylim=(0, 100), ylabel="本当の曲が見つからない割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left", ncols=2); ax.set_title("9音・間違い10%：偏りを替えても、3通りの書き方の方が見つからない回が少ない"); save(fig, "a3457_by_bias.png", SRC + "。目録5,000曲、4,000回。細い縦線は95%の幅")

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    bars(axs[0], [("上下1だけ", M["by_size"]["上下1だけ"]), ("上下1か2（主）", M), ("上下2だけ", M["by_size"]["上下2だけ"]), ("上下5だけ", M["by_size"]["上下5だけ"])]); axs[0].set(xlabel="間違えた音の高さのずれ", ylabel="本当の曲が見つからない割合（%）", ylim=(0, 108), title="ずれの大きさ（間違い10%）")
    bars(axs[1], [(f"{lab(100 * float(p), 0)}%", g) for p, g in out["by_rate"].items()]); axs[1].set(xlabel="1音ごとの間違いの割合", title="間違いの割合（ずれは上下1か2）"); axs[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("書き方の差は、ずれの大きさと間違いの割合で動く", fontsize=13); fig.tight_layout(); save(fig, "a3457_by_mistake.png", SRC + "。主の偏り、9音、目録5,000曲、4,000回。細い縦線は95%の幅")

    fig, ax = plt.subplots(figsize=(8.8, 4.8)); bars(ax, [(f"{k}音\n（{g['asks']:,}回）", g) for k, g in M["found_by_mistakes"].items()])
    ax.set(ylim=(0, 125), xlabel="9音のうち間違えた音の数", ylabel="本当の曲が見つかった割合（%）"); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("1音でも間違えると、音の幅では見つからず、3通りでは残ることがある"); save(fig, "a3457_found_by_count.png", SRC + "。主の偏り、間違い10%、目録5,000曲。細い縦線は95%の幅", y=-0.05)


if __name__ == "__main__":
    main()
