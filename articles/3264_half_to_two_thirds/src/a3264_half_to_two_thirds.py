"""3264 重ね幅を50%から67%にすると、送りの回数は1.5倍になり、目標の8割に届かない広さは何分の1になるのか？（塗りの重ね幅）

送りの回数は計算で決まる。8割に届かない広さは、同じ面・同じ乱数で50%と67%を塗って数える。場面の種は使っていない。
"""
import json
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import *


SRC = "出典：作成者が置いた架空の面と帯（記事3264。乱数の種 3261）"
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


def compare(F, shake=5, shape=steep, line=LINE, **w):
    """50%と67%の、線に届かない広さ・差（50−67）・50%は67%の何倍か（＝67%にすると何分の1か）。
    67%で線に届かない所のある面が100面に足りないときは、割る数がほぼ0なので「何倍か」は出さない"""
    a, b = (thin(coat(F, p, shake, shape, **w), line) for p in (P50, P67))
    return {"o50": mean_band(a), "o67": mean_band(b), "diff": mean_band(a - b), "times": boot_band(lambda x, y: x / y, a, b) if (b > 0).sum() >= 100 else "出せない",
            "wider_at_67_pct": float(100 * (b > a).mean())}


def main():
    out = {"field_check": checked()}
    F = make_field(); H = head(F)
    out["passes"] = {"pitch50": P50, "pitch67": P67, "times": P50 / P67}
    out["main"] = compare(F)
    out["by_shake"] = [{"shake": 0.0, "o50": plain(P50)["thin"], "o67": plain(P67)["thin"], "diff": plain(P50)["thin"] - plain(P67)["thin"], "times": "出せない"}]
    for k in (2, 3, 5, 7.5, 10, 15, 20): out["by_shake"].append({"shake": float(k), **compare(H, k)})
    out["shapes"] = [{"shape": key, "shake": k, "shake0_o50": plain(P50, s)["thin"], "shake0_o67": plain(P67, s)["thin"], **compare(H, k, s)} for key, s, _ in SHAPES for k in (3, 5, 10)]
    out["lines"] = [{"line_pct": int(round(100 * q)), **compare(H, line=q)} for q in (.75, .8, .85, .9)]
    out["piling_up"] = compare(H, walk=True)
    out["other_overlaps"] = [{"overlap": o, "passes_times": P50 / (100.0 - o), "thin": mean_band(thin(coat(H, 100.0 - o)))} for o in (60, 75)]
    strip = lambda rows: [{k: (v[0] if k == "times" and not isinstance(v, str) else v) for k, v in r.items() if k != "wider_at_67_pct"} for r in rows]
    with open(RES / "by_shake.csv", "w", encoding="utf-8") as f:
        f.write("shake,o50,o67,diff,times\n")
        for r in out["by_shake"]: f.write(",".join(x if isinstance(x, str) else f"{(x[0] if isinstance(x, (list, tuple)) else x):.6f}" for x in (r[k] for k in ("shake", "o50", "o67", "diff", "times"))) + "\n")
    wcsv(RES / "shapes.csv", strip(out["shapes"])); wcsv(RES / "lines.csv", strip(out["lines"]))
    out["remake"] = [{"seed": sd, **compare(make_field(sd))} for sd in SEEDS]
    out["remake_range"] = {k: spread(out["remake"], k, out["main"][k][0]) for k in ("o50", "o67", "diff", "times")}
    one = head(F, 1); faces = [coat(one, p)[0] for p in (P50, P67)]
    out["face1"] = [{"overlap": o, "thin": float(100 * (t < LINE).mean())} for o, t in zip((50, 67), faces)]
    wcsv(DATA / "section_face1.csv", [{"place": float(x), "o50": float(100 * u), "o67": float(100 * v)} for x, u, v in zip(XS, *faces)])
    dump("a3264_main.json", out)

    # ---- 図1：断面 ----
    fig, ax = plt.subplots(2, 1, figsize=(9.6, 5.2), sharex=True, sharey=True)
    for q, t, r, col in zip(ax, faces, out["face1"], (BLUE, GREEN)):
        section(q, XS, t, col); q.set_ylim(40, 170); q.set_xlim(0, 1000); q.set_ylabel("厚さ（目標の%）"); q.text(8, 155, f"重ね幅{r['overlap']}%：8割に届かない広さ {lab(r['thin'], 1)}%", fontsize=10.5)
    ax[1].set_xlabel("面の上の位置（帯の幅＝100）"); ax[0].legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, lw=.5, label="目標の8割に届かない所")], frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("同じ面・同じぶれ5で、重ね幅だけを変えた断面（1面目、端で急に薄くなる山）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3264_section_face1.png", SRC)
    # ---- 図2：山の形で並べる ----
    D = {(r["shape"], r["shake"]): r for r in out["shapes"]}; fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.5), sharey=True)
    for q, k in zip(ax, (5, 10)):
        for i, (key, s, nm) in enumerate(SHAPES):
            r = out["main"] if (key, k) == ("steep", 5) else D[key, k]
            for d, o, col in ((-.2, "o50", BLUE), (.2, "o67", GREEN)):
                v = r[o]; q.bar(i + d, v[0], .37, color=col, label=f"重ね幅{o[1:]}%" if i == 0 else None); bars(q, i + d, v); q.text(i + d, v[2] + .4, lab(v[0]), ha="center", fontsize=9.5)
            q.text(i, 25.2, f"約{lab(r['times'][0])}分の1", ha="center", fontsize=10.5)
        q.set_xticks(range(3)); q.set_xticklabels(["端で急に\n薄くなる山", "なだらかに\n薄くなる山", "真ん中が\n平らに近い山"]); q.set_ylim(0, 31); q.set_title(f"ぶれ{k}", fontsize=11.5)
    ax[0].set_ylabel("目標の8割に届かない広さ（面の%）"); ax[0].legend(frameon=False, ncol=2, loc="upper left")
    fig.suptitle("同じ1.5倍の回数でも、「何分の1」は山の形とぶれの大きさで変わる", fontsize=12.5); fig.tight_layout()
    save(fig, "a3264_three_shapes.png", SRC + "。端で急に薄くなる山のぶれ5は10,000面、ほかは先頭の2,500面")
    # ---- 図3：ぶれの大きさ ----
    R = out["by_shake"]; fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4)); x = [r["shake"] for r in R]; val = lambda v: v[0] if isinstance(v, (list, tuple)) else v
    for o, col in (("o50", BLUE), ("o67", GREEN)): ax[0].plot(x, [val(r[o]) for r in R], color=col, marker="o", ms=6, label=f"重ね幅{o[1:]}%")
    ax[0].set_xticks(range(0, 21, 5)); ax[0].set_ylim(0, 45); ax[0].set_ylabel("目標の8割に届かない広さ（面の%）"); ax[0].set_xlabel("ぶれの大きさ（帯の幅＝100）"); ax[0].legend(frameon=False, loc="upper left")
    G = [r for r in R if r["shake"] >= 5]
    for i, r in enumerate(G): ax[1].bar(i, r["times"][0], .6, color="white", edgecolor=INK); bars(ax[1], i, r["times"]); ax[1].text(i, r["times"][2] + .15, lab(r["times"][0]), ha="center", fontsize=10)
    ax[1].axhline(1, color=INK, ls=":", lw=1); ax[1].set_xticks(range(len(G))); ax[1].set_xticklabels([f"{r['shake']:g}" for r in G]); ax[1].set_xlabel("ぶれの大きさ（帯の幅＝100）"); ax[1].set_ylabel("50%の広さは67%の何倍か"); ax[1].set_ylim(0, 9)
    ax[1].text(4.4, 8.2, f"ぶれ3では約{lab(next(r for r in R if r['shake'] == 3)['times'][0], 0)}倍、ぶれ0・2では67%がほぼ0で出せない", ha="right", fontsize=10)
    fig.suptitle("ぶれが小さいほど、50%と67%の「何倍か」は極端に大きくなる（端で急に薄くなる山）", fontsize=12); fig.tight_layout()
    save(fig, "a3264_by_shake.png", SRC + "。先頭の2,500面。ぶれ0の点は計算の値")

if __name__ == "__main__":
    main()
