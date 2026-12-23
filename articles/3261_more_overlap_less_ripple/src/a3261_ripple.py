"""3261 手のぶれがないとき、重ね幅を25%・50%・67%と増やすと厚さの振れはそれぞれ何%で、重ねるほど小さくなるのか？（塗りの重ね幅）

ぶれのない面は間隔1つ分のくり返しなので、間隔1つ分を細かく計算すれば全部決まる。答えは計算で決まる値。
共通の場の10,000面は、計算の値の確かめだけに使う。場面の種は使っていない。
"""
import json
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import *


SRC = "出典：作成者が置いた架空の面と帯（記事3261。乱数の種 3261）"
SEEDS = range(326101, 326106)
SHAPES = (("steep", steep, "端で急に薄くなる山"), ("gentle", gentle, "なだらかに薄くなる山"), ("broad", broad, "真ん中が平らに近い山"))
OVERLAPS = ((25, P25, ORANGE), (50, P50, BLUE), (67, P67, GREEN))
HEAD = 2500                              # 確かめに使う面の数（先頭から）


def head(F, n=HEAD):
    return {k: v[:n] for k, v in F.items()}


def even(F):
    """位置のぶれを、標準偏差が同じ平らな散らばりに替えた場"""
    z = [np.random.default_rng([FIELD_SEED, 9, i]).uniform(-3 ** .5, 3 ** .5, F["z"][:, i].shape) for i in (0, 1)]
    return {**F, "z": np.stack(z, 1)}


def below(pitch, shape=steep, line=LINE):
    """ぶれのない面で、目標の line 倍に届かない広さ（%）。細かい点の間は直線でつないで、線を横切る所を求める"""
    a = one_pitch(pitch, shape) - line; b = np.roll(a, -1); lo, hi = np.minimum(a, b), np.maximum(a, b); cut = (lo < 0) & (hi > 0)
    return float(100 * (np.where(hi <= 0, 1.0, 0.0) + np.where(cut, -lo / np.where(cut, hi - lo, 1), 0)).mean())


def plain(pitch, shape=steep, line=LINE):
    """ぶれのない面の計算の値：振れ・いちばん薄い所・目標の8割に届かない広さ（どれも%）。
    いちばん薄い所は、細かい点に帯の縁の位置（帯の真ん中から50）も足して探す。計算の丸めで残るごく小さい振れは0にする"""
    v = exact(pitch, shape); m = int(np.ceil(BAND / pitch)) + 1
    edge = 100 * float(sum(shape((BAND / 2 - j * pitch) / (BAND / 2)) for j in range(-m, m + 1))) * pitch / BAND
    return {"swing": 0.0 if v["swing"] < 1e-9 else v["swing"], "lowest": min(v["lowest"], edge), "thin": below(pitch, shape, line)}


def wcsv(path, rows):
    """値・幅の下・幅の上の並びは3列に開く"""
    flat = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, (list, tuple)): o[k], o[k + "_low"], o[k + "_high"] = v
            else: o[k] = v
        flat.append(o)
    with open(path, "w", encoding="utf-8") as f:
        ks = list(flat[0]); f.write(",".join(ks) + "\n")
        for x in flat: f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    return f"{round_half_up(round(v, 9), nd):.{nd}f}".replace("-", "−")


def bars(ax, x, trio):
    """幅［値・下・上］を細い線で描く"""
    v, lo, hi = trio
    ax.errorbar(x, v, [[v - lo], [hi - v]], color=INK, lw=1, capsize=3, zorder=5)


def spread(rows, key, main):
    """作り直し5通りの範囲と、主な値がその外に出るか"""
    v = [r[key][0] for r in rows]
    return {"low": min(v), "high": max(v), "main": main, "where": "下に外れる" if main < min(v) else "上に外れる" if main > max(v) else "範囲の中"}


def section(ax, x, t, color, ls="-"):
    """断面：厚さの線と、目標の8割に届かない所の塗りつぶし"""
    ax.plot(x, 100 * t, color=color, lw=1.2, ls=ls)
    ax.fill_between(x, 100 * t, 80, where=t < LINE, color=LIGHT, edgecolor=INK, lw=.5, interpolate=True)
    ax.axhline(80, color=INK, ls=":", lw=1)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


CALC_SRC = "出典：作成者が置いた架空の面と帯（記事3261）。計算の値で、乱数は使っていない"


def main():
    out = {"field_check": checked()}
    out["main"] = {k: {str(o): plain(p, s) for o, p, _ in OVERLAPS} for k, s, _ in SHAPES}
    out["steep_50_formula"] = 100 / 80 ** .5
    out["pitch_33"] = {k: plain(33.0, s) for k, s, _ in SHAPES}
    # 計算の点を10倍細かくしても変わらないこと
    out["finer"] = {k: {str(o): abs(float(100 * one_pitch(p, s, 200000).std()) - plain(p, s)["swing"]) for o, p, _ in OVERLAPS} for k, s, _ in SHAPES}
    # 場の10,000面で数えた値
    F = make_field()
    out["counted"] = {k: {str(o): float(swing(*(m.mean() for m in moments(coat(F, p, 0, s))))) for o, p, _ in OVERLAPS} for k, s, _ in SHAPES}
    out["counted_gap_max"] = max(abs(out["counted"][k][o] - out["main"][k][o]["swing"]) for k in out["main"] for o in out["main"][k])
    ov = list(range(0, 91)); curve = {k: [plain(100.0 - o, s) for o in ov] for k, s, _ in SHAPES}
    out["by_overlap"] = {str(o): {k: curve[k][o] for k in curve} for o in range(0, 91, 5)}
    wcsv(RES / "by_overlap.csv", [{"overlap_pct": o, **{f"{k}_{q}": curve[k][o][q] for k in curve for q in ("swing", "lowest", "thin")}} for o in ov])
    n = 2000; prof = {(k, o): np.tile(one_pitch(p, s, 1000), 2) for k, s, _ in SHAPES for o, p, _ in OVERLAPS}
    wcsv(DATA / "one_pitch.csv", [{"place_in_pitch": (i + .5) / 1000, **{f"{k}_{o}": float(100 * v[i]) for (k, o), v in prof.items()}} for i in range(0, 1000, 5)])
    dump("a3261_main.json", out)
    M = out["main"]

    # ---- 図1：断面 ----
    fig, ax = plt.subplots(2, 3, figsize=(10.6, 5.4), sharey=True)
    for r, (k, s, nm) in enumerate(SHAPES[:2]):
        for c, (o, p, col) in enumerate(OVERLAPS):
            q = ax[r, c]; x = np.arange(0, 200) + .5; m = int(np.ceil(350 / p)); t = sum(s((x - j * p) / 50) for j in range(-m, m + 1)) * p / BAND
            section(q, x, t, col); q.axhline(100, color=INK, ls=":", lw=.6)
            q.set_ylim(35, 178); q.set_xlim(0, 200); q.text(100, 163, f"重ね幅{o}%：振れ {lab(M[k][str(o)]['swing'])}%", ha="center", fontsize=10.5)
            if c == 0: q.set_ylabel(nm + "\n厚さ（目標の%）", fontsize=10)
            if r == 1: q.set_xlabel("面の上の位置（帯の幅＝100）")
    fig.legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, lw=.5, label="目標の8割に届かない所"), Line2D([], [], color=INK, ls=":", lw=1, label="点線：目標（100%）とその8割")],
               frameon=False, fontsize=9.5, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.05))
    fig.suptitle("ぶれのない面の断面：波の大きさは、重ね幅と山の形の組み合わせで決まる", fontsize=12.5); fig.tight_layout()
    save(fig, "a3261_sections.png", CALC_SRC, y=-.07)
    # ---- 図2：重ね幅ごとの振れ ----
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.3), sharey=True)
    for q, (k, s, nm), ls in zip(ax, SHAPES, ("-", "--", ":")):
        q.plot(ov, [v["swing"] for v in curve[k]], color=INK, lw=1.5, ls=ls)
        for o, p, col in OVERLAPS:
            v = M[k][str(o)]["swing"]; q.plot(100 - p, v, "o", color=col, ms=9, label=f"重ね幅{o}%：{lab(v)}%", zorder=4)
        q.set_title(nm, fontsize=11.5); q.set_xlabel("重ね幅（%）"); q.set_xlim(0, 90); q.set_ylim(0, 74); q.legend(frameon=False, fontsize=10, loc="upper right")
    ax[0].set_ylabel("厚さの振れ（%）")
    fig.suptitle("ぶれがなくても、振れは重ね幅を増やす間に上がり下がりする（計算の値）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3261_by_overlap.png", CALC_SRC)
    # ---- 図3：3つの形×3つの重ね幅 ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, (k, s, nm) in enumerate(SHAPES):
        for j, (o, p, col) in enumerate(OVERLAPS):
            v = M[k][str(o)]["swing"]; ax.bar(i + (j - 1) * .27, v, .25, color=col, label=f"重ね幅{o}%" if i == 0 else None); ax.text(i + (j - 1) * .27, v + .6, lab(v), ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([nm for *_, nm in SHAPES]); ax.set_ylim(0, 43); ax.set_ylabel("厚さの振れ（%）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("50%がいちばん振れる山と、50%で振れが0になる山がある（ぶれなし、計算の値）", fontsize=12)
    save(fig, "a3261_three_shapes.png", CALC_SRC)

if __name__ == "__main__":
    main()
