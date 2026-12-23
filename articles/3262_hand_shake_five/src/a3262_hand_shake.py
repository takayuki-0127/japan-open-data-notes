"""3262 手のぶれ5（帯の幅の5%）が入ると、重ね幅50%の厚さの振れは、ぶれのないときの何倍になるのか？（塗りの重ね幅）

ぶれのない面の振れは計算で決まる。ぶれのある面は、計算の値と、10,000面で数えた値を並べる。場面の種は使っていない。
"""
import json
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import *


SRC = "出典：作成者が置いた架空の面と帯（記事3262。乱数の種 3261）"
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


def swing_calc(pitch, shake=5.0, shape=steep, n=400):
    """計算で出す厚さの振れ（%）。帯のぶれが互いに無関係なので、帯1本ずつの平均と散らばりを足し合わせる"""
    if shake == 0: return plain(pitch, shape)["swing"]
    x = (np.arange(n) + .5) / n * pitch; q = (np.arange(401) - 200) / 200 * 8; w = np.exp(-q * q / 2); w /= w.sum()
    m = int(np.ceil((50 + 8 * shake) / pitch)) + 1; A = np.zeros(n); V = np.zeros(n)
    for j in range(-m, m + 1):
        h = shape((x[:, None] - j * pitch - shake * q) / 50); a, b = h @ w, (h * h) @ w
        A += a; V += b - a * a
    return float(100 * np.sqrt((V + A * A).mean() - A.mean() ** 2) / A.mean())


def times(T, base):
    """ぶれのないときの振れ base の何倍か。base が0なら出せない"""
    return boot_band(lambda a, b: swing(a, b) / base, *moments(T)) if base > 0 else None


def main():
    out = {"field_check": checked()}
    F = make_field(); H = head(F); z0 = plain(P50)["swing"]; T = coat(F)
    out["main"] = {"shake0": z0, "shake5": swing_band(T), "times": times(T, z0), "calc5": swing_calc(P50), "calc_times": swing_calc(P50) / z0,
                   "swing_of_each_face": mean_band(100 * T.std(1) / T.mean(1))}
    # ---- 重ね幅とぶれの大きさ（計算と、10,000面で数えた値） ----
    out["by_shake"] = []
    for o, p, _ in OVERLAPS:
        b = plain(p)["swing"]
        for k in (0, 2, 3, 5, 7.5, 10):
            r = {"overlap": o, "shake": float(k), "calc": swing_calc(p, k), "calc_times": swing_calc(p, k) / b}
            U = coat(F, p, k); r["counted"] = swing_band(U); r["counted_times"] = times(U, b); out["by_shake"].append(r); del U
    wcsv(RES / "by_shake.csv", out["by_shake"])
    out["order_25_50"] = [{"shake": float(k), "calc_25_minus_50": swing_calc(P25, k) - swing_calc(P50, k)} for k in (0, 3, 3.5, 3.75, 4, 5, 10)]
    f = lambda a, b, c, d: swing(a, b) - swing(c, d)
    out["counted_25_minus_50"] = {str(k): boot_band(f, *moments(coat(F, P25, k)), *moments(coat(F, P50, k))) for k in (3, 5)}
    # ---- 山の形（先頭の2,500面） ----
    out["shapes"] = []
    for key, s, _ in SHAPES:
        for o, p, _ in OVERLAPS:
            b = plain(p, s)["swing"]
            for k in (5, 10):
                U = coat(H, p, k, s); t = times(U, b)
                out["shapes"].append({"shape": key, "overlap": o, "shake": k, "shake0": b, "calc": swing_calc(p, k, s), "counted": swing_band(U), "times": t if t else "出せない"})
    wcsv(RES / "shapes.csv", [{**r, "times": r["times"][0] if r["times"] != "出せない" else "出せない"} for r in out["shapes"]])
    out["other_shakes"] = {"piling_up": swing_band(coat(H, walk=True)), "even": swing_band(coat(even(H)))}
    out["remake"] = []
    for sd in SEEDS:
        U = coat(make_field(sd)); out["remake"].append({"seed": sd, "shake5": swing_band(U), "times": times(U, z0)})
    out["remake_range"] = {k: spread(out["remake"], k, out["main"][k][0]) for k in ("shake5", "times")}
    fc = F["phase"][:1]; T0 = coat(F, P50, 0)[0]; T5 = T[0]
    wcsv(DATA / "section_face1.csv", [{"place": float(x), "shake0": float(100 * a), "shake5": float(100 * b)} for x, a, b in zip(XS, T0, T5)])
    dump("a3262_main.json", out)
    B = {(r["overlap"], r["shake"]): r for r in out["by_shake"]}; S = {(r["shape"], r["overlap"], r["shake"]): r for r in out["shapes"]}

    # ---- 図1：1面目の断面 ----
    fig, ax = plt.subplots(2, 1, figsize=(9.6, 5.2), sharex=True, sharey=True)
    for q, t, nm in ((ax[0], T0, "ぶれなし"), (ax[1], T5, "ぶれ5")):
        section(q, XS, t, BLUE); q.set_ylim(40, 165); q.set_xlim(0, 1000); q.set_ylabel("厚さ（目標の%）"); q.text(8, 151, f"{nm}（1面目の振れ {lab(100 * t.std() / t.mean())}%）", fontsize=10.5)
    ax[1].set_xlabel("面の上の位置（帯の幅＝100）")
    ax[0].legend(handles=[Line2D([], [], color=BLUE, label="重ね幅50%の厚さ"), Patch(facecolor=LIGHT, edgecolor=INK, lw=.5, label="目標の8割に届かない所")], frameon=False, fontsize=9.5, ncol=2, loc="upper right")
    fig.suptitle("もともとある波に、帯ごとの位置のぶれが乗る（端で急に薄くなる山）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3262_section_face1.png", SRC)
    # ---- 図2：ぶれなしとぶれ5、3つの形 ----
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (key, s, nm) in enumerate(SHAPES):
        r = S[key, 50, 5]; v = out["main"]["shake5"] if key == "steep" else r["counted"]; b = r["shake0"]
        ax.bar(i - .19, b, .36, color="white", edgecolor=BLUE, lw=1.4); ax.bar(i + .19, v[0], .36, color=BLUE); bars(ax, i + .19, v)
        t = f"{lab(out['main']['times'][0] if key == 'steep' else r['times'][0])}倍" if b > 0 else "何倍かは出せない"
        ax.text(i - .19, b + .3, lab(b), ha="center", fontsize=10); ax.text(i + .19, v[2] + .3, lab(v[0]), ha="center", fontsize=10); ax.text(i, 19.2, t, ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels([nm for *_, nm in SHAPES]); ax.set_ylim(0, 24); ax.set_ylabel("厚さの振れ（%）")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=BLUE, label="ぶれなし（計算）"), Patch(color=BLUE, label="ぶれ5（数えた値）")], frameon=False, ncol=2, loc="upper left")
    ax.set_title("ぶれ5で何倍になるかは、もとの振れの大きさしだい（重ね幅50%）", fontsize=12)
    save(fig, "a3262_three_shapes.png", SRC + "。左は10,000面、中と右は先頭の2,500面")
    # ---- 図3：ぶれの大きさと振れ ----
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.4)); ks = np.arange(0, 10.01, .5)
    for o, p, col in OVERLAPS:
        c = [swing_calc(p, k) for k in ks]; ax[0].plot(ks, c, color=col, lw=1.6, label=f"重ね幅{o}%"); ax[1].plot(ks, np.array(c) / c[0], color=col, lw=1.6)
        for k in (2., 3., 5., 7.5, 10.):
            r = B[o, k]; ax[0].plot(k, r["counted"][0], "o", color=col, ms=6); ax[1].plot(k, r["counted_times"][0], "o", color=col, ms=6)
    ax[0].set_ylabel("厚さの振れ（%）"); ax[1].set_ylabel("ぶれのないときの何倍か"); ax[1].axhline(1, color=INK, ls=":", lw=1)
    for q in ax: q.set_xlabel("ぶれの大きさ（帯の幅＝100）"); q.set_xlim(0, 10.4)
    ax[0].set_ylim(0, 30); ax[1].set_ylim(0, 4); ax[0].legend(frameon=False, loc="upper left")
    fig.suptitle("67%は「何倍」がいちばん大きいのに、振れそのものはいちばん小さい（端で急に薄くなる山）", fontsize=12); fig.tight_layout()
    save(fig, "a3262_by_shake.png", SRC + "。線は計算、点は10,000面で数えた値（幅は点より小さい）")

if __name__ == "__main__":
    main()
