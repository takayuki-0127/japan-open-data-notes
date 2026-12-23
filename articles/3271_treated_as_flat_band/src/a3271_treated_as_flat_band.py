"""3271 真ん中が厚い帯を、同じ量の平らな帯と見なして重ね幅50%の厚さを見込むと、ぶれのない面でいちばん薄い所を何%厚く見るのか？（塗りの重ね幅）

ぶれのない面の値は、帯の形と間隔の計算で全部決まる（数えて分かる値ではない）。
手のぶれ5を入れた面だけ、共通の場（場の種3261）で数える。場面の種は使っていない。
"""
import json
import numpy as np
from common import (make_field, coat, thin, lowest, swing_band, mean_band, field_check, rounded, round_half_up, steep, gentle, broad,
                    FIELD_EXPECTED, P25, P50, P67, RES, DATA, save, plt, BLUE, ORANGE, GREEN, GRAY, INK)

SRC0 = "出典：作成者が置いた架空の面（記事3271。計算で決まる値）"
SRC = "出典：作成者が置いた架空の面（記事3271。乱数の種 3261）"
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


def box(u):
    """平らな帯：帯の中はどこも厚さ1"""
    return np.where(np.abs(u) < 1, 1.0, 0.0)


def flat_lowest(pitch):
    """平らな帯のいちばん薄い所（目標の%）：どこでも必ず重なる本数×間隔"""
    return float(int(np.floor(100 / pitch + 1e-9)) * pitch)


def true_lowest(pitch, shape):
    """ぶれのない面のいちばん薄い所（目標の%）。帯の縁が来る点も入れて探す"""
    x = np.concatenate([np.linspace(0, pitch, 20001), (np.arange(1, 5) * pitch - 50), (50 - np.arange(0, 5) * pitch)]) % pitch
    m = int(np.ceil(100 / pitch)) + 2
    return float(sum(shape((x - j * pitch) / 50) for j in range(-m, m + 1)).min() * pitch)


def row(overlap, pitch):
    r = {"overlap": overlap, "seen_as_flat": flat_lowest(pitch)}
    for k, s in (("steep", steep), ("gentle", gentle), ("broad", broad)):
        r[k + "_lowest"] = true_lowest(pitch, s); r[k + "_gap_pct"] = 100 * (r["seen_as_flat"] / r[k + "_lowest"] - 1)
    return r


def shaken(F, shape):
    T = coat(F, shape=shape)
    return {"lowest": list(mean_band(lowest(T))), "thin": list(mean_band(thin(T))), "swing": list(swing_band(T))}, lowest(T)


def main():
    out = {"field_check": checked()}
    table = [row(o, 100. - o) for o in (10, 25, 40, 50, 60)] + [row(67, P67), row(75, 25.)]
    out["by_overlap"] = table; wcsv(RES / "by_overlap.csv", table)
    out["main"] = {**table[3], "gap_points_of_target": table[3]["seen_as_flat"] - table[3]["steep_lowest"]}
    fine = [row(float(o), 100. - o) for o in np.arange(20, 75.01, .25)]
    wcsv(DATA / "gap_by_overlap.csv", [{k: r[k] for k in ("overlap", "seen_as_flat", "steep_gap_pct", "gentle_gap_pct", "broad_gap_pct")} for r in fine])
    # ---- ぶれ5を入れた面（10,000面） ----
    def three(seed=None):
        F = make_field(seed) if seed else make_field(); d, low = {}, {}
        for k, s in (("flat", box), ("steep", steep), ("gentle", gentle), ("broad", broad)): d[k], low[k] = shaken(F, s)
        d["flat_minus_steep_lowest"] = list(mean_band(low["flat"] - low["steep"])); d["faces_flat_thinner_pct"] = float(100 * (low["flat"] < low["steep"]).mean())
        d["flat_minus_gentle_lowest"] = list(mean_band(low["flat"] - low["gentle"])); d["flat_lowest_values_pct"] = {str(int(v)): float(100 * (np.round(low["flat"]) == v).mean()) for v in (0, 50, 100)}
        return d
    out["shake5"] = three(); re = [{"seed": s, **three(s)} for s in SEEDS]
    out["shake5_remake"] = [{"seed": r["seed"], **{a + "_" + b: r[a][b][0] for a in ("flat", "steep", "gentle", "broad") for b in ("lowest", "thin", "swing")},
                             "flat_minus_steep_lowest": r["flat_minus_steep_lowest"][0]} for r in re]
    out["shake5_remake_range"] = {k: pct_range(out["shake5_remake"], k) for k in out["shake5_remake"][0] if k != "seed"}
    wcsv(RES / "shake5.csv", [{"band": k, **out["shake5"][k]} for k in ("flat", "steep", "gentle", "broad")])
    dump("a3271_main.json", out)

    # ---- 図1：断面 ----
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 5.8), sharex=True, sharey=True); x = (np.arange(6000) + .5) / 20
    for i, (sn, s, ls) in enumerate(SHAPES[:2]):
        for j, (o, p, c) in enumerate(((25, P25, ORANGE), (50, P50, BLUE))):
            a = ax[i, j]; t, b = (100 * sum(f((x - k * p) / 50) for k in range(-3, 9)) * p / 100 for f in (s, box))
            a.plot(x, b, color=GRAY, lw=2, label="平らな帯と見た見込み"); a.plot(x, t, color=c, lw=2.2, ls=ls, label="本当の厚さ")
            r = table[1 if o == 25 else 3]; k = "steep" if s is steep else "gentle"; a.axhline(100, color=INK, ls=":", lw=.9)
            a.set_title("%s・重ね幅%d%%：最小は見込み%s%%、本当%s%%" % (sn, o, lab(r["seen_as_flat"], 0), lab(r[k + "_lowest"], 2)), fontsize=10.5)
            a.set_ylim(0, 215); a.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
            if j == 0: a.set_ylabel("厚さ（目標の%）")
            if i == 1: a.set_xlabel("横の位置")
    fig.suptitle("平らな帯と見なした見込みと、本当の厚さ（ぶれなし。点線は目標の厚さ）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3271_section.png", SRC0)
    # ---- 図2：重ね幅ごとの見込みのずれ ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); xs = [r["overlap"] for r in fine]
    for (nm, _, ls), k in zip(SHAPES, ("steep", "gentle", "broad")):
        ax.plot(xs, [r[k + "_gap_pct"] for r in fine], color=INK, ls=ls, lw=1.6 if k == "steep" else 1.2, label=nm)
    for r, c in ((table[1], ORANGE), (table[3], BLUE), (table[5], GREEN)):
        xo = 100 - 100 / 3 if r["overlap"] == 67 else r["overlap"]; v = r["steep_gap_pct"]
        ax.plot(xo, v, "o", color=c, ms=9, zorder=5, label="主の形の重ね幅%d%%" % r["overlap"])
        ax.annotate(("＋" if v > 0 else "") + lab(v) + "%", (xo, v), xytext=(9, 5) if r["overlap"] != 25 else (-18, -30), textcoords="offset points", fontsize=10)
    ax.axhline(0, color=INK, ls=":", lw=1); ax.set_ylim(-60, 150); ax.set_xlim(20, 75); ax.set_xlabel("重ね幅（%）"); ax.set_ylabel("いちばん薄い所の見込みのずれ（%）")
    ax.text(43, 4, "↑ 厚く見る", fontsize=9.5); ax.text(43, -4, "↓ 薄く見る", fontsize=9.5, va="top")
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper right"); ax.set_title("厚く見るか薄く見るかは、重ね幅で何度も入れかわる（ぶれなし）", fontsize=12.5)
    save(fig, "a3271_gap_by_overlap.png", SRC0 + "。縦の範囲の外（なだらかな山の重ね幅20%あたり）は切っている")
    # ---- 図3：ぶれ5を入れたとき ----
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2)); z = out["shake5"]; nm = ["平らな帯\n（見込み）", "主の形", "なだらかな山"]
    for a, k, v0, yl, tt in ((ax[0], "lowest", [100, table[3]["steep_lowest"], table[3]["gentle_lowest"]], "いちばん薄い所（目標の%）", "いちばん薄い所"),
                             (ax[1], "thin", [0, area_below(still(P50, [steep])), 0], "目標の8割に届かない広さ（面の%）", "薄い所の広さ")):
        for i, (b, c) in enumerate((("flat", GRAY), ("steep", BLUE), ("gentle", BLUE))):
            for dx, v, h in ((-.2, [v0[i]] * 3, None), (.2, z[b][k], "///")):
                a.bar(i + dx, v[0], .36, color=c if h is None else "white", edgecolor=c, hatch=h, lw=1.6); whisker(a, i + dx, v) if h else None
                a.text(i + dx, v[2] + (1.5 if k == "lowest" else .2), lab(v[0], 1), ha="center", fontsize=10)
        a.bar(0, 0, color=INK, label="ぶれなし（計算の値）"); a.bar(0, 0, color="white", edgecolor=INK, hatch="///", label="手のぶれ5（10,000面の平均）")
        a.set_xticks(range(3)); a.set_xticklabels(nm); a.set_ylabel(yl); a.set_title(tt, fontsize=11.5); a.set_ylim(0, 130 if k == "lowest" else 16.5); a.legend(frameon=False, fontsize=9, loc="upper right" if k == "lowest" else "upper left")
    fig.suptitle("ぶれが入ると、平らな帯のいちばん薄い所は主の形より薄くなる（重ね幅50%）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3271_with_shake.png", SRC)


if __name__ == "__main__":
    main()
