"""3459 音の幅の書き方で1か所の違いを許すと、9音・間違い5%のとき、本当の曲が残る割合は何ポイント上がり、残る曲の数は何倍になるのか？（旋律の探し方）

共通の場（場の種3453）を使う。違いを許さない決まりと、動きの違いを1か所まで許す決まりを、同じ口ずさみで比べる。場面の乱数は使わない。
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


def compare(cat, x, who, wrong=1, strict=None):
    """違いを許さないときと、wrong か所まで許すとき。値のまとめと、回ごとの値"""
    a = strict or find(cat, x, WIDTH, who); b = find_near(cat, x, WIDTH, who, wrong); q = lambda v: float(q_inv(v, .5))
    g = {"has_strict": pct(a[1]), "has_near": pct(b[1]), "has_up": gap(b[1], a[1]), "left_strict": list(mean_band(a[0])), "left_near": list(mean_band(b[0])), "left_times": list(boot_band(lambda u, v: u / v, b[0], a[0])),
         "median": [q(a[0]), q(b[0])], "one_strict": pct(one(*a)), "one_near": pct(one(*b)), "one_up": gap(one(*b), one(*a)), "others_only_strict": pct((a[0] > 0) & ~a[1]), "others_only_near": pct((b[0] > 0) & ~b[1])}
    return g, a, b


def main():
    out = checked(); out["by_bias"] = {}; rows = []
    for nm, b in BIAS:
        s, w, a, e = make_field(bias=b); C = s[:SONGS]; out["by_bias"][nm] = {}
        for n in range(8, 15) if b == MAIN else (9, 13, 14):
            x = slip(sing(s, w, a, n), e, .05); g, p, q = compare(C, x, w); out["by_bias"][nm][str(n)] = g
            if n == 9 and b == MAIN:
                m = e[:, :9, 0] < .05; c = m.sum(1); end = (c == 1) & (m[:, 0] | m[:, 8]); kinds = (("間違いなし", c == 0), ("端の1音だけ", end), ("途中の1音だけ", (c == 1) & ~end), ("2音以上", c > 1))
                out["by_kind"] = {t: {"asks": int(k.sum()), "share": pct(k), "has_strict": pct(p[1][k]), "has_near": pct(q[1][k])} for t, k in kinds}
                out["formula"] = {"end_only": 200 * .05 * .95 ** 8, "any_one": 900 * .05 * .95 ** 8, "has_strict": 100 * .95 ** 9}
                out["two_allowed"] = compare(C, x, w, 2, p)[0]; out["only_when_zero"] = {"one": pct(np.where(p[0] == 0, one(*q), one(*p))), "has": pct(np.where(p[0] == 0, q[1], p[1]))}
                out["plain_check"] = {"asks": 60, "compared": 240, "differ": differ(plain_check(C, x, WIDTH, w, 0), *p) + differ(plain_check(C, x, WIDTH, w, 1), *q)}
                write(DATA / "per_ask.csv", [{"ask": i + 1, "song": int(w[i]) + 1, "start": int(a[i]) + 1, "wrong_notes": int(c[i]), "left_strict": int(p[0][i]), "has_strict": int(p[1][i]), "left_near": int(q[0][i]), "has_near": int(q[1][i])} for i in range(ASKS)])
        if b == MAIN: out["by_rate"] = {"0.0": compare(C, sing(s, w, a, 9), w)[0], "0.05": out["by_bias"][nm]["9"], "0.1": compare(C, slip(sing(s, w, a, 9), e, .1), w)[0]}
    out["remake"] = []
    for z in REMAKES:
        s, w, a, e = make_field(z); r = {"seed": z}
        for n in (9, 13, 14):
            g = compare(s[:SONGS], slip(sing(s, w, a, n), e, .05), w)[0]; r |= {f"{k}_{n}": g[k][0] for k in ("has_strict", "has_near", "has_up", "left_strict", "left_near", "left_times", "one_strict", "one_near", "one_up")}
        out["remake"].append(r)
    dump(out, "a3459_main.json"); write(RES / "remake.csv", out["remake"])
    for nm, G in out["by_bias"].items(): rows += [{"bias": nm, "notes": int(n), **{k: g[k][0] for k in ("has_strict", "has_near", "has_up", "left_strict", "left_near", "left_times", "one_strict", "one_near", "one_up")}} for n, g in G.items()]
    write(RES / "by_notes.csv", rows); B = out["by_bias"]; T = (("strict", "違いを許さない", ORANGE, "s"), ("near", "1か所の違いまで許す", PURPLE, "o"))

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8)); X = [nm + ("偏り" if nm != "主" else "の偏り") for nm, _ in BIAS]
    for j, (k, l, c, mk) in enumerate(T):
        for i, (nm, _) in enumerate(BIAS):
            v = B[nm]["9"]["has_" + k]; p = i + (j - .5) * .36; axs[0].bar(p, v[0], .35, color=c, label=l if i == 0 else None); edge(axs[0], p, v); axs[0].text(p, v[2] + 1.5, lab(v[0], 2), ha="center", fontsize=9)
            u = B[nm]["9"]["left_" + k]; axs[1].plot(i, u[0], mk, color=c, ms=9, label=l if i == 0 else None); axs[1].text(i + .08, u[0], lab(u[0], 1) + "曲", va="center", fontsize=9.5)
    for i, (nm, _) in enumerate(BIAS): u = B[nm]["9"]; axs[1].plot((i, i), (u["left_strict"][0], u["left_near"][0]), ":", color=INK, lw=1.2, zorder=0); axs[1].text(i - .06, np.sqrt(u["left_strict"][0] * u["left_near"][0]), lab(u["left_times"][0], 2) + "倍", ha="right", va="center", fontsize=9.5)
    axs[0].set_xticks(range(3), X); axs[1].set_xticks(range(3), X); axs[0].set(ylim=(0, 100), ylabel="本当の曲が残る割合（%）", title="本当の曲が残る割合"); axs[1].set_yscale("log"); axs[1].set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"]); axs[1].set(ylim=(.3, 1000), xlim=(-.5, 2.6), ylabel="残る曲の平均（曲、目盛りは10倍ごと）", title="残る曲の数"); axs[0].legend(frameon=False, fontsize=9, loc="upper left"); axs[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("9音・間違い5%：1か所の違いを許すと、残る割合は少し、残る曲は何倍にも増える", fontsize=13); fig.tight_layout(); save(fig, "a3459_has_and_left.png", SRC + "。音の幅の書き方、目録5,000曲、4,000回。細い縦線は95%の幅")

    fig, ax = plt.subplots(figsize=(8.8, 4.8)); K = list(out["by_kind"])
    for j, (k, l, c, _) in enumerate(T):
        for i, t in enumerate(K): v = out["by_kind"][t]["has_" + k]; p = i + (j - .5) * .36; ax.bar(p, v[0], .35, color=c, label=l if i == 0 else None); edge(ax, p, v); ax.text(p, v[2] + 1.5, lab(v[0], 1), ha="center", fontsize=9)
    ax.set_xticks(range(4), [f"{t}\n（{lab(out['by_kind'][t]['share'][0], 2)}%の回）" for t in K]); ax.set(ylim=(0, 119), ylabel="本当の曲が残る割合（%）", xlabel="9音のうち間違えた音"); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("1か所の違いを許して戻るのは、ほとんどが端の1音だけを間違えた回"); save(fig, "a3459_by_kind.png", SRC + "。主の偏り、間違い5%、音の幅の書き方、4,000回。細い縦線は95%の幅", y=-0.05)

    fig, ax = plt.subplots(figsize=(8.8, 4.8)); S = [int(n) for n in B["主"]]
    for k, l, c, mk in T:
        ax.plot(S, [B["主"][str(n)]["one_" + k][0] for n in S], "-" + mk, color=c, ms=6, label=l)
        for n in S: edge(ax, n, B["主"][str(n)]["one_" + k])
    ax.set_xticks(S); ax.set(ylim=(0, 70), xlabel="続けて口ずさんだ音の数", ylabel="1曲に決まる割合（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("主の偏りでは、14音まで延ばすと1曲に決まる割合の向きが逆になる"); save(fig, "a3459_one_by_notes.png", SRC + "。主の偏り、間違い5%、音の幅の書き方、目録5,000曲、4,000回。細い縦線は95%の幅")


if __name__ == "__main__":
    main()
