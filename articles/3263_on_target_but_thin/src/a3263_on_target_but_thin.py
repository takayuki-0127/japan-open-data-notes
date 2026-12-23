"""3263 面の平均の厚さが目標どおりでも、目標の8割に届かない所は、ぶれ5とぶれ10で面の何%ずつあるのか？（塗りの重ね幅）

ぶれのない面の広さは計算で決まる。ぶれのある面は、共通の場の10,000面で数える。場面の種は使っていない。
"""
import json
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import *


SRC = "出典：作成者が置いた架空の面と帯（記事3263。乱数の種 3261）"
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


def main():
    out = {"field_check": checked()}
    F = make_field(); H = head(F); z0 = plain(P50)["thin"]; T5, T10 = coat(F), coat(F, shake=10); a, b = thin(T5), thin(T10)
    ratio = lambda y, x: boot_band(lambda u, v: u / v, y, x)
    out["main"] = {"shake0": z0, "shake5": mean_band(a), "shake10": mean_band(b), "diff": mean_band(b - a), "times": ratio(b, a),
                   "added5": float(a.mean() - z0), "added10": float(b.mean() - z0), "share_without_shake_pct": float(100 * z0 / a.mean())}
    out["face_mean"] = {n: {"mean": mean_band(100 * T.mean(1)), "sd": float(100 * T.mean(1).std())} for n, T in (("shake5", T5), ("shake10", T10))}
    out["face_mean_set_to_100"] = {n: mean_band(thin(T / T.mean(1, keepdims=True))) for n, T in (("shake5", T5), ("shake10", T10))}
    out["each_face"] = {n: {"q10": float(q_inv(v, .1)), "q50": float(q_inv(v, .5)), "q90": float(q_inv(v, .9))} for n, v in (("shake5", a), ("shake10", b))}
    out["lines"] = [{"line_pct": int(round(100 * q)), "shake0": below(P50, line=q), "shake5": mean_band(thin(T5, q)), "shake10": mean_band(thin(T10, q))} for q in (.7, .75, .8, .85, .9)]
    wcsv(RES / "lines.csv", out["lines"])
    out["shapes"] = []
    for key, s, _ in SHAPES:
        for o, p, _ in OVERLAPS:
            out["shapes"].append({"shape": key, "overlap": o, "shake0": plain(p, s)["thin"], **{f"shake{k}": mean_band(thin(coat(H, p, k, s))) for k in (2, 5, 10)}})
    wcsv(RES / "shapes.csv", out["shapes"])
    out["gentle25_diff"] = {"5_minus_2": mean_band(thin(coat(H, P25, 5, gentle)) - thin(coat(H, P25, 2, gentle))), "10_minus_5": mean_band(thin(coat(H, P25, 10, gentle)) - thin(coat(H, P25, 5, gentle)))}
    out["overlaps_10000"] = [{"overlap": o, "shake5": mean_band(thin(coat(F, p, 5))), "shake10": mean_band(thin(coat(F, p, 10)))} for o, p, _ in OVERLAPS]
    E = even(H)
    out["other_shakes"] = {"piling_up": [mean_band(thin(coat(H, P50, k, walk=True))) for k in (5, 10)], "even": [mean_band(thin(coat(E, P50, k))) for k in (5, 10)]}
    out["remake"] = []
    for sd in SEEDS:
        G = make_field(sd); x, y = thin(coat(G)), thin(coat(G, shake=10))
        out["remake"].append({"seed": sd, "shake5": mean_band(x), "shake10": mean_band(y), "diff": mean_band(y - x), "times": ratio(y, x)})
    out["remake_range"] = {k: spread(out["remake"], k, out["main"][k][0]) for k in ("shake5", "shake10", "diff", "times")}
    S0 = coat(head(F, 1), P50, 0)[0]; faces = (S0, T5[0], T10[0])
    out["face1"] = [{"shake": k, "mean": float(100 * t.mean()), "thin": float(100 * (t < LINE).mean())} for k, t in zip((0, 5, 10), faces)]
    wcsv(DATA / "section_face1.csv", [{"place": float(x), "shake0": float(100 * u), "shake5": float(100 * v), "shake10": float(100 * w)} for x, u, v, w in zip(XS, *faces)])
    wcsv(DATA / "area_each_face.csv", [{"face": i + 1, "mean5": float(100 * T5[i].mean()), "thin5": float(a[i]), "mean10": float(100 * T10[i].mean()), "thin10": float(b[i])} for i in range(FACES)])
    dump("a3263_main.json", out)

    # ---- 図1：1面目の断面 ----
    fig, ax = plt.subplots(3, 1, figsize=(9.6, 7), sharex=True, sharey=True)
    for q, t, r in zip(ax, faces, out["face1"]):
        section(q, XS, t, BLUE); q.set_ylim(20, 195); q.set_xlim(0, 1000); q.set_ylabel("厚さ（目標の%）")
        q.text(8, 172, ("ぶれなし" if r["shake"] == 0 else f"ぶれ{r['shake']}") + f"：平均 {lab(r['mean'])}%、8割に届かない広さ {lab(r['thin'], 1)}%", fontsize=10.5)
    ax[2].set_xlabel("面の上の位置（帯の幅＝100）")
    ax[0].legend(handles=[Line2D([], [], color=BLUE, label="重ね幅50%の厚さ"), Patch(facecolor=LIGHT, edgecolor=INK, lw=.5, label="目標の8割に届かない所")], frameon=False, fontsize=9.5, ncol=2, loc="upper right")
    fig.suptitle("平均はほとんど同じでも、8割に届かない所の広さは違う（1面目）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3263_section_face1.png", SRC)
    # ---- 図2：平均と、8割に届かない広さ ----
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": (1, 2.1)}); names = ("なし", "5", "10")
    m = [100.0, out["face_mean"]["shake5"]["mean"][0], out["face_mean"]["shake10"]["mean"][0]]
    ax[0].bar(range(3), m, .6, color=("white", BLUE, BLUE), edgecolor=BLUE, lw=1.3); [ax[0].text(i, v + 2, lab(v), ha="center", fontsize=10) for i, v in enumerate(m)]
    ax[0].axhline(80, color=INK, ls=":", lw=1); ax[0].set_ylim(0, 120); ax[0].set_ylabel("面の平均の厚さ（目標の%）"); ax[0].set_xticks(range(3)); ax[0].set_xticklabels(names); ax[0].set_xlabel("ぶれの大きさ"); ax[0].set_title("端で急に薄くなる山の平均", fontsize=11)
    D = {(r["shape"], r["overlap"]): r for r in out["shapes"]}; pos = []; tl = []
    for i, (key, s, nm) in enumerate(SHAPES):
        r = D[key, 50]; vs = [(r["shake0"],) * 3, out["main"]["shake5"] if key == "steep" else r["shake5"], out["main"]["shake10"] if key == "steep" else r["shake10"]]
        for j, v in enumerate(vs):
            x = i * 3.6 + j; pos.append(x); tl.append(names[j]); ax[1].bar(x, v[0], .8, color="white" if j == 0 else BLUE, edgecolor=BLUE, lw=1.3); ax[1].text(x, v[2] + .5, lab(v[0]), ha="center", fontsize=10)
            if j: bars(ax[1], x, v)
        ax[1].text(i * 3.6 + 1, 26.6, nm, ha="center", fontsize=10.5)
    ax[1].set_xticks(pos); ax[1].set_xticklabels(tl); ax[1].set_xlabel("ぶれの大きさ"); ax[1].set_ylim(0, 32); ax[1].set_ylabel("目標の8割に届かない広さ（面の%）")
    ax[1].legend(handles=[Patch(facecolor="white", edgecolor=BLUE, label="ぶれなし（計算）"), Patch(color=BLUE, label="ぶれあり（数えた値）")], frameon=False, fontsize=9.5, ncol=2, loc="upper center")
    fig.suptitle("平均は目標どおりのまま、8割に届かない広さは山の形とぶれで変わる（重ね幅50%）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3263_mean_and_area.png", SRC + "。端で急に薄くなる山は10,000面、ほかの2つは先頭の2,500面")
    # ---- 図3：重ね幅ごと ----
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    for q, (key, s, nm), ls in zip(ax, SHAPES[:2], ("-", "--")):
        for o, p, col in OVERLAPS:
            r = D[key, o]; v = [(r["shake0"],) * 3] + [r[f"shake{k}"] for k in (2, 5, 10)]
            q.plot((0, 2, 5, 10), [t[0] for t in v], color=col, ls=ls, marker="o", ms=6, label=f"重ね幅{o}%")
        q.set_title(nm, fontsize=11.5); q.set_xlabel("ぶれの大きさ（帯の幅＝100）"); q.set_xlim(-.3, 10.5); q.set_ylim(0, 42)
    ax[0].legend(frameon=False, loc="upper left"); ax[0].set_ylabel("目標の8割に届かない広さ（面の%）")
    fig.suptitle("なだらかな山の重ね幅25%では、ぶれるほど8割に届かない広さが減る", fontsize=12.5); fig.tight_layout()
    save(fig, "a3263_by_overlap.png", SRC + "。先頭の2,500面。ぶれ0の点は計算の値")

if __name__ == "__main__":
    main()
