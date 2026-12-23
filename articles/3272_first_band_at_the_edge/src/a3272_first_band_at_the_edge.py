"""3272 最初の帯の真ん中を面の端に合わせるのと、端から25内側に置くのとで、端から50までの平均の厚さは何%違うのか？（塗りの重ね幅）

最初の帯から内側へ同じ間隔で並べ、端の外には帯を足さない。ぶれのない値は、帯の形の足し算で全部決まる。
主の形の値は分数でも計算して照らす。手のぶれ5の確かめだけ、場面の種 3272 の乱数で数える。
"""
import json
from fractions import Fraction
import numpy as np
from common import (paint, mean_band, field_check, rounded, round_half_up, steep, gentle, broad, FIELD_EXPECTED, FIELD_SEED,
                    FACES, P25, P50, P67, RES, DATA, save, plt, BLUE, ORANGE, GREEN, GRAY, LIGHT, INK)

SRC0 = "出典：作成者が置いた架空の面（記事3272。計算で決まる値）"
SEEDS = range(326101, 326106)            # 場の作り直しの種
HEAD = 2500                              # 確かめに使う面の数（先頭から）
SHAPES = (("主の形", steep, "-"), ("なだらかな山", gentle, "--"), ("平らに近い山", broad, ":"))


def head(F, n=HEAD):
    return {k: v[:n] for k, v in F.items()}


def still(pitch, shapes, n=20000):
    """ぶれのない面の厚さ（繰り返し1つ分、両端を入れた等間隔の点）。shapes は帯の番号ごとの形の並び"""
    k = len(shapes); x = np.linspace(0, k * pitch, k * n + 1); m = k * (int(np.ceil(100 / pitch)) + 2)
    return sum(shapes[j % k]((x - j * pitch) / 50) for j in range(-m, m + k + 1)) * pitch / 100


def area_below(t, line=.8):
    """線に届かない広さ（%）。点と点の間は直線でつないで、線を横切る所を出す"""
    a, b = t[:-1] - line, t[1:] - line; low = np.maximum(-a, 0) + np.maximum(-b, 0)
    return float(100 * np.where((a < 0) & (b < 0), 1, low / np.maximum(np.abs(a) + np.abs(b), 1e-300)).mean())


def pct_range(rows, key):
    """作り直しの値の、いちばん小さい値と大きい値"""
    v = [r[key][0] if isinstance(r[key], list) else r[key] for r in rows]
    return [min(v), max(v)]


def flat_row(d):
    """値・幅の下・幅の上の並びを、csv の3列に開く"""
    out = {}
    for k, v in d.items():
        if isinstance(v, (list, tuple)):
            out[k], out[k + "_low"], out[k + "_high"] = v
        else:
            out[k] = v
    return out


def wcsv(path, rows):
    rows = [flat_row(r) for r in rows]
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入。負の符号は−"""
    return f"{round_half_up(round(v, 9), nd) + 0.0:.{nd}f}".replace("-", "−")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def whisker(ax, x, b):
    """幅の線"""
    ax.plot([x, x], b[1:], color=INK, lw=1.2)
STARTS = (0, 10, 20, 25, 30, 40, 50)


def profile(x, pitch, start, shape):
    """端から x の所の厚さ（目標＝1）。最初の帯の真ん中が start、そこから内側へ並べる"""
    return sum(shape((x - start - j * pitch) / 50) for j in range(int(500 // pitch) + 2)) * pitch / 100


def edge(pitch=P50, start=0.0, shape=steep, to=50, n=20000):
    """端から to までの平均と、いちばん薄い所（目標の%）"""
    x = (np.arange(n) + .5) / n * to; y = np.concatenate([np.linspace(0, to, n + 1), [min(to, abs(start - 50))]])
    return float(100 * profile(x, pitch, start, shape).mean()), float(100 * profile(y, pitch, start, shape).min())


def by_fraction(overlap_pitch, start, to=50):
    """主の形の、端から to までの平均（分数の計算）"""
    p, a, t = Fraction(overlap_pitch), Fraction(start), Fraction(to); s = Fraction(0)
    F = lambda u: Fraction(3, 2) * (u - u ** 3 / 3)
    for j in range(40):
        lo, hi = max(Fraction(-1), (0 - a - j * p) / 50), min(Fraction(1), (t - a - j * p) / 50)
        if hi > lo: s += (F(hi) - F(lo)) * 50
    return s / t * p / 100


def shaken(seed, pitch=P50, shape=steep):
    """手のぶれ5を入れた、端から50までの平均（10,000面）。2つの置き方で同じぶれを使う"""
    z = np.random.default_rng([3272, seed]).standard_normal((FACES, 8)); xs = np.arange(50) + .5
    a, b = (100 * paint(s + np.arange(8) * pitch + 5 * z, pitch, shape, xs=xs).mean(1) for s in (0, 25))
    return {"at_edge": list(mean_band(a)), "inside25": list(mean_band(b)), "edge_minus_inside": list(mean_band(a - b)), "faces_inside_thicker_pct": float(100 * (b > a).mean())}


def main():
    out = {"field_check": checked()}
    rows = []
    for nm, s, _ in SHAPES:
        for o, p in ((25, P25), (50, P50), (67, P67)):
            (a, la), (b, lb) = edge(p, 0, s), edge(p, 25, s)
            rows.append({"shape": nm, "overlap": o, "at_edge": a, "inside25": b, "inside_thinner_by_pct": 100 * (1 - b / a), "edge_minus_inside_points": a - b, "at_edge_lowest": la, "inside25_lowest": lb})
    out["by_overlap"] = rows; wcsv(RES / "by_overlap.csv", rows); out["main"] = rows[1]
    out["fraction_check"] = {"%s_start%d" % (o, a): {"fraction": str(by_fraction(p, a)), "pct": float(100 * by_fraction(p, a))}
                             for o, p in (("25", Fraction(75)), ("50", Fraction(50)), ("67", Fraction(100, 3))) for a in (0, 25)}
    st = [{"shape": nm, "overlap": o, **{"start%d" % a: edge(p, a, s)[0] for a in STARTS}} for nm, s, _ in SHAPES for o, p in ((25, P25), (50, P50), (67, P67))]
    out["by_start"] = st; wcsv(RES / "by_start.csv", st)
    out["start_outside25"] = edge(P50, -25)[0]
    out["by_reach"] = [{"to": t, "at_edge": edge(P50, 0, to=t)[0], "inside25": edge(P50, 25, to=t)[0]} for t in (25, 50, 100, 200, 300)]
    wcsv(RES / "by_reach.csv", out["by_reach"])
    # ---- 手のぶれ5 ----
    out["shake5"] = shaken(FIELD_SEED)
    out["shake5_others"] = [{"shape": nm, "overlap": o, **shaken(FIELD_SEED, p, s)} for nm, s, o, p in (("主の形", steep, 25, P25), ("なだらかな山", gentle, 50, P50), ("なだらかな山", gentle, 25, P25), ("平らに近い山", broad, 50, P50))]
    wcsv(RES / "shake5.csv", [{"shape": "主の形", "overlap": 50, **out["shake5"]}] + out["shake5_others"])
    re = [{"seed": s, **shaken(s)} for s in SEEDS]; out["shake5_remake"] = re
    out["shake5_remake_range"] = {k: pct_range(re, k) for k in re[0] if k != "seed"}
    dump("a3272_main.json", out)

    # ---- 図1：端の近くの断面 ----
    x = np.linspace(0, 200, 4001); fig, ax = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, sharey=True); cs = []
    for a, s0, nm in ((ax[0], 0, "真ん中を端に合わせる"), (ax[1], 25, "端から25内側に置く")):
        t = profile(x, P50, s0, steep); cs.append(t)
        for j in range(5):
            h = steep((x - s0 - 50 * j) / 50) * .5; a.plot(x[h > 0], 100 * h[h > 0], color=BLUE, lw=.8, alpha=.45)
        a.plot([], [], color=BLUE, lw=.8, alpha=.6, label="1本ずつの帯"); a.plot(x, 100 * t, color=BLUE, lw=2.2, label="足した厚さ"); a.axhline(80, color=INK, ls=":", lw=1.1, label="目標の8割")
        a.fill_between(x, 100 * t, 80, where=t < .8, color=LIGHT, edgecolor=INK, lw=.7, label="8割に届かない所"); a.axvline(50, color=INK, ls="--", lw=1)
        a.text(25, 6, "端から50までの平均 %s%%" % lab(edge(P50, s0)[0], 3), ha="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=1)); a.set_ylim(0, 155); a.set_ylabel("厚さ（目標の%）"); a.set_title(nm, fontsize=11.5)
    ax[0].legend(frameon=False, fontsize=9, ncol=4, loc="upper right"); ax[1].set_xlim(0, 200); ax[1].set_xlabel("面の端からの離れ（0が端。左の外には帯を足さない）")
    fig.suptitle("25内側に置くと、端のきわを塗る帯が1本減る（重ね幅50%・ぶれなし）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3272_section.png", SRC0)
    wcsv(DATA / "section.csv", [{"x": float(x[i]), "at_edge": float(cs[0][i]), "inside25": float(cs[1][i])} for i in range(0, 4001, 20)])
    # ---- 図2：重ね幅と山の形 ----
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.3), sharey=True)
    for ax, (nm, _, _) in zip(axes, SHAPES):
        for i, (r, c) in enumerate(zip([r for r in rows if r["shape"] == nm], (ORANGE, BLUE, GREEN))):
            for dx, k, h in ((-.2, "at_edge", None), (.2, "inside25", "///")):
                ax.bar(i + dx, r[k], .37, color="white" if h else c, edgecolor=c, hatch=h, lw=1.6); ax.text(i + dx, r[k] + 1.5, lab(r[k], 1), ha="center", fontsize=9.5, zorder=6, bbox=dict(fc="white", ec="none", pad=.4))
        ax.axhline(100, color=INK, ls=":", lw=1); ax.set_xticks(range(3)); ax.set_xticklabels(["重ね幅\n25%", "重ね幅\n50%", "重ね幅\n67%"]); ax.set_title(nm, fontsize=11.5)
    axes[0].set_ylim(0, 155); axes[0].set_ylabel("端から50までの平均の厚さ（目標の%）")
    axes[0].bar(0, 0, color=INK, label="真ん中を端に合わせる"); axes[0].bar(0, 0, color="white", edgecolor=INK, hatch="///", label="端から25内側に置く"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("主の形となだらかな山の重ね幅25%では、25内側の方が厚い（ぶれなし。点線は目標の厚さ）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3272_by_overlap.png", SRC0)
    # ---- 図3：始める位置 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True); a0 = np.arange(0, 51); data = []
    for ax, (nm, s, ls) in zip(axes, SHAPES[:2]):
        for o, p, c, mk in ((25, P25, ORANGE, "s"), (50, P50, BLUE, "o"), (67, P67, GREEN, "^")):
            v = [edge(p, float(q), s, n=2000)[0] for q in a0]; ax.plot(a0, v, color=c, ls=ls, lw=2); ax.plot([0, 25], [v[0], v[25]], mk, color=c, ms=7, ls="none"); ax.plot([], [], color=c, ls=ls, marker=mk, lw=2, label="重ね幅%d%%" % o)
            data += [{"shape": nm, "overlap": o, "start": int(q), "mean50": w} for q, w in zip(a0, v)]
        ax.axhline(100, color=INK, ls=":", lw=1); ax.set_xlabel("最初の帯の真ん中を、端からどれだけ内側に置くか"); ax.set_title(nm, fontsize=11.5); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    axes[0].set_ylim(0, 135); axes[0].set_xlim(-1, 51); axes[0].set_ylabel("端から50までの平均の厚さ（目標の%）")
    fig.suptitle("始める位置を内側にずらしたときの、端の近くの厚さ（ぶれなし。点線は目標の厚さ）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3272_by_start.png", SRC0); wcsv(DATA / "by_start.csv", data)


if __name__ == "__main__":
    main()
