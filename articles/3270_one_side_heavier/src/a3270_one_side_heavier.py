"""3270 帯の片側が4割厚い吹き出しで、いつも同じ向きに塗るのと、行きと帰りで左右が入れかわるのとで、目標の8割に届かない広さは何ポイント違うのか？（塗りの重ね幅）

共通の場（場の種3261）を使う。帯の山に傾きを掛け、片側の量をちょうど反対側の1.4倍にする（帯の全体の量は同じ）。
いつも同じ向きに塗る面と、1本おきに左右を入れかえて塗る面を、同じ位置のぶれで比べる。
場面の種は使っていない。ぶれのない面の値は計算で出す。
"""
import json
import numpy as np
from common import (make_field, coat, thin, mean_band, boot_band, field_check, rounded, round_half_up, steep, gentle, broad,
                    FIELD_EXPECTED, P25, P50, P67, LINE, RES, DATA, save, plt, BLUE, LIGHT, INK)

SRC = "出典：作成者が置いた架空の面（記事3270。乱数の種 3261）"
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


def lean(shape, times=1.4):
    """片側の量がちょうど反対側の times 倍になる傾き"""
    u = (np.arange(200000) + .5) / 200000
    return float((times - 1) / (times + 1) * shape(u).mean() / (shape(u) * u).mean())


def tilted(shape, times=1.4):
    """片側が厚い山と、その左右を入れかえた山"""
    e = lean(shape, times); return [lambda u: shape(u) * (1 + e * u), lambda u: shape(u) * (1 - e * u)]


def stepped(shape, times=1.4):
    """真ん中で段になり、片側が一様に times 倍厚い山と、その左右を入れかえた山"""
    e = (times - 1) / (times + 1); return [lambda u: shape(u) * (1 + e * np.sign(u)), lambda u: shape(u) * (1 - e * np.sign(u))]


def compare(F, pitch=P50, shake=5, shape=steep, pair=None):
    """いつも同じ向き・1本おきに入れかわる・かたよりなし の、薄い所の広さ"""
    f, g = pair or tilted(shape)
    a, b, c = (thin(coat(F, pitch, shake, h)) for h in (f, [f, g], shape))
    return {"same": list(mean_band(a)), "swap": list(mean_band(b)), "even": list(mean_band(c)), "diff": list(mean_band(b - a)),
            "times": list(boot_band(lambda x, y: y / x if x else 0.0, a, b)), "same_minus_even": list(mean_band(a - c)),
            "faces_swap_smaller_pct": float(100 * (b < a).mean())}


def main():
    out = {"field_check": checked()}
    F = make_field()
    out["lean"] = {nm: lean(s) for nm, s, _ in SHAPES}
    out["main"] = compare(F)
    rows = [{"seed": s, **compare(make_field(s))} for s in SEEDS]
    out["remake"] = rows; out["remake_range"] = {k: pct_range(rows, k) for k in rows[0] if k != "seed"}
    # ---- ぶれのない面（計算） ----
    calc = []
    for nm, s, _ in SHAPES:
        f, g = tilted(s)
        for o, p in ((10, 90.), (25, P25), (40, 60.), (50, P50), (60, 40.), (67, P67), (75, 25.)):
            a, b, c = still(p, [f]), still(p, [f, g]), still(p, [s])
            r = {"shape": nm, "overlap": o, "even": area_below(c), "same": area_below(a), "swap": area_below(b),
                 "same_lowest": float(100 * a.min()), "swap_lowest": float(100 * b.min())}
            r["diff"] = r["swap"] - r["same"]; calc.append(r)
    out["still_face"] = calc; wcsv(RES / "still_face.csv", calc)
    # ---- 確かめ（先頭の2,500面） ----
    H = head(F); chk = []
    def add(name, **k):
        chk.append({"name": name, **compare(H, **k)})
    add("主と同じ置き方")
    for k in (2, 10): add("位置のぶれ%d" % k, shake=k)
    for o, p in ((25, P25), (67, P67)): add("重ね幅%d%%" % o, pitch=p)
    for r in (1.2, 1.8): add("片側の量が%s倍" % r, pair=tilted(steep, r))
    add("真ん中で段になる形", pair=stepped(steep))
    for nm, s, _ in SHAPES[1:]: add(nm, shape=s)
    add("なだらかな山・重ね幅25%", shape=gentle, pitch=P25); add("平らに近い山・重ね幅10%", shape=broad, pitch=90.)
    out["checks"] = chk; wcsv(RES / "checks.csv", chk)
    dump("a3270_main.json", out)

    # ---- 図1：ぶれのない面の断面 ----
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, sharey=True); f, g = tilted(steep); sec = []
    x = np.linspace(0, 400, 8001)
    for ax, fs, nm in ((axes[0], [f, f], "いつも同じ向き"), (axes[1], [f, g], "1本おきに左右が入れかわる")):
        t = np.zeros_like(x)
        for j in range(-4, 13):
            h = fs[j % 2]((x - j * 50) / 50) * .5; t += h; ax.plot(x[h > 0], 100 * h[h > 0], color=BLUE, lw=.8, alpha=.45)
        ax.plot(x, 100 * t, color=BLUE, lw=2.2, label="足した厚さ"); ax.plot([], [], color=BLUE, lw=.8, alpha=.6, label="1本ずつの帯")
        ax.axhline(80, color=INK, ls=":", lw=1.1, label="目標の8割")
        ax.fill_between(x, 100 * t, 80, where=t < .8, color=LIGHT, edgecolor=INK, lw=.7, label="8割に届かない所")
        ax.set_ylim(0, 165); ax.set_ylabel("厚さ（目標の%）"); ax.set_title(nm + "（8割に届かないのは面の%s%%）" % lab(area_below(still(P50, fs))), fontsize=11.5); sec.append(t)
    axes[1].set_xlabel("横の位置"); axes[1].set_xlim(0, 400); axes[0].legend(frameon=False, fontsize=9, ncol=4, loc="upper center")
    fig.suptitle("入れかわると、薄い側どうしが重なる所ができる（重ね幅50%・ぶれなし）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3270_section.png", "出典：作成者が置いた架空の面（記事3270。計算で決まる値）")
    wcsv(DATA / "section.csv", [{"x": float(x[i]), "same": float(sec[0][i]), "swap": float(sec[1][i])} for i in range(0, 8001, 20)])
    # ---- 図2：薄い所の広さ ----
    by = [("主の形", out["main"]), ("なだらかな山", chk[8]), ("平らに近い山", chk[9])]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (nm, r) in enumerate(by):
        for dx, k, st, tt in ((-.27, "even", dict(color="white", edgecolor=BLUE), "かたよりなし"), (0, "same", dict(color=BLUE, edgecolor=BLUE), "片側が4割厚い・いつも同じ向き"),
                              (.27, "swap", dict(color="white", edgecolor=BLUE, hatch="///"), "片側が4割厚い・1本おきに入れかわる")):
            ax.bar(i + dx, r[k][0], .25, lw=1.6, label=tt if i == 0 else None, **st); whisker(ax, i + dx, r[k])
            ax.text(i + dx, r[k][2] + .4, lab(r[k][0]), ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([b[0] for b in by]); ax.set_ylim(0, 33); ax.set_ylabel("目標の8割に届かない広さ（面の%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("左右が1本おきに入れかわると、8割に届かない所が広がる（重ね幅50%・ぶれ5）", fontsize=12)
    save(fig, "a3270_thin_area.png", SRC + "。主の形は10,000面、ほかは先頭の2,500面")
    # ---- 図3：重ね幅ごとの差（ぶれのない面） ----
    fig, ax = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for a, (nm, _, _) in zip(ax, SHAPES):
        rs = [r for r in calc if r["shape"] == nm]
        for i, r in enumerate(rs):
            v = r["diff"]; a.bar(i, v, .62, color="white", edgecolor=INK, lw=1.3); a.text(i, v + .3 if v > -.005 else v - .3, lab(v), ha="center", va="bottom" if v > -.005 else "top", fontsize=9)
        a.axhline(0, color=INK, lw=1); a.set_xticks(range(len(rs))); a.set_xticklabels(["%d" % r["overlap"] for r in rs]); a.set_xlabel("重ね幅（%）"); a.set_title(nm, fontsize=11.5)
    lo, hi = min(r["diff"] for r in calc), max(r["diff"] for r in calc); ax[0].set_ylim(min(lo - 2.5, -2.5), hi + 2.5); ax[0].set_ylabel("差（入れかわる−同じ向き、ポイント）")
    fig.suptitle("差は重ね幅で変わり、0や、わずかに逆の所もある（ぶれなし、計算の値）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3270_diff_by_overlap.png", "出典：作成者が置いた架空の面（記事3270。計算で決まる値）")


if __name__ == "__main__":
    main()
