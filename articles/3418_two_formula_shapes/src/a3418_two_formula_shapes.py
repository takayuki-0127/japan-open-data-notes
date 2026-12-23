"""3418 響きの長さの式には、吸う割合をそのまま足す形と、はね返るたびに残る割合から出す形があり、吸う割合0.6の部屋では2つは何%違うのか？（響きの長さ）

共通の場（場の種3417）を使う。2つの式の比を出し、数えた長さが2つの式のどこに来るかを並べる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SOURCE = "出典：作成者が置いた架空の部屋（乱数の種 3417）"
REMAKES = (341701, 341702, 341703, 341704, 341705)
KINDS = (("smooth", SMOOTH), ("diffuse", DIFFUSE))
same = lambda v: (v,) * 6


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def T(room, absorb, scatter, seed=FIELD_SEED, **k):
    """響きの長さ（秒、回ごと）。種は必ず名前を付けて渡す"""
    return read_time(trace(room, absorb, scatter, seed=seed, **k))


def pct(a, b):
    """平均どうしの比を、何%長いか（負なら短い）に直したもの"""
    return tuple(100 * (v - 1) for v in boot_band(ratio_of_means, a, b))


def err(v):
    """棒や点に付ける幅の線の長さ（下・上）"""
    return [[v[0] - v[1]], [v[2] - v[0]]]


A = (.05, .1, .2, .4, .6, .8, .9)
CUBE = (6., 6., 6.)


def view(room, absorb, seed=FIELD_SEED, kinds=KINDS):
    a, l = formula_add(room, absorb), formula_left(room, absorb); v = {"mean_absorb": mean_absorb(room, absorb), "add": a, "left": l, "add_over_left_pct": 100 * (a / l - 1)}; raw = {}
    for s, sc in kinds:
        raw[s] = x = T(room, absorb, sc, seed); m = mean_band(x); v[s] = m
        v["add_over_" + s + "_pct"] = 100 * (a / m[0] - 1); v["left_over_" + s + "_pct"] = 100 * (l / m[0] - 1); v[s + "_between"] = bool(l < m[1] and m[2] < a)
    return v, raw


def main():
    out = checked(); out["by_absorb"], raw = {}, {}
    for a in A: out["by_absorb"][str(a)], raw[a] = view(ROOM, same(a))
    m = out["by_absorb"]["0.6"]; out["main"] = {"add": m["add"], "left": m["left"], "ratio": m["add"] / m["left"], "add_longer_pct": m["add_over_left_pct"], "left_shorter_pct": 100 * (1 - m["left"] / m["add"]), "ratio_from_absorb": -math.log(1 - .6) / .6}
    out["other_rooms"] = {k: view(r, ab)[0] for k, r, ab in (("long_even_0.6", LONG, same(.6)), ("cube_even_0.6", CUBE, same(.6)), ("long_even_0.2", LONG, EVEN), ("floor_only", ROOM, FLOOR))}
    out["remake"] = [{"seed": q, **{k: (v[0] if k == "diffuse" else v) for k, v in view(ROOM, same(.6), q, KINDS[1:])[0].items() if "diffuse" in k}} for q in REMAKES]
    dump(out, "a3418_main.json"); B = out["by_absorb"]; O = out["other_rooms"]
    write(RES / "by_absorb.csv", [{"absorb": k, **{c: v[c] for c in ("add", "left", "add_over_left_pct")}, "diffuse": v["diffuse"][0], "smooth": v["smooth"][0], "add_over_diffuse_pct": v["add_over_diffuse_pct"], "left_over_diffuse_pct": v["left_over_diffuse_pct"]} for k, v in B.items()])
    write(DATA / "runs_absorb_0.6.csv", [{"run": i + 1, "diffuse": float(raw[.6]["diffuse"][i]), "smooth": float(raw[.6]["smooth"][i])} for i in range(REPS)])

    # 図
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); g = np.arange(.03, .951, .01); y = [100 * (-math.log(1 - a) / a - 1) for a in g]; ax.plot(g, y, color=INK, lw=1.6, label="足す形は、残る割合の形より何%長いか")
    for a in A: v = B[str(a)]["add_over_left_pct"]; ax.plot(a, v, "o", mfc="white", mec=INK, ms=8); ax.annotate(f"{v:.1f}%", (a, v), xytext=(-6, 9), textcoords="offset points", ha="right" if a > .3 else "center", fontsize=9.5)
    ax.set(xlabel="吸う割合（全部の面が同じ）", ylabel="2つの式の差（%）", xlim=(0, 1), ylim=(0, 185)); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("2つの式の差は、吸う割合0.05なら約3%、0.6なら約53%")
    save(fig, "a3418_formula_gap.png", "出典：2つの式から計算（作成者が置いた架空の部屋）。式で決まる差で、部屋の形によらない")

    fig, ax = plt.subplots(figsize=(9.4, 4.8)); i = np.arange(len(A)); V = [B[str(a)] for a in A]
    for c, sg, kw, l in (("add_over_diffuse_pct", -1, dict(color=GRAY), "足す形の式"), ("left_over_diffuse_pct", 1, dict(color="white", edgecolor=GRAY, hatch="///"), "残る割合の形の式")):
        h = [v[c] for v in V]; ax.bar(i + .2 * sg, h, .38, label=l, **kw)
        for a, z in zip(i, h): ax.text(a + .2 * sg, z + (1.5 if z > 0 else -2), f"{z:+.1f}".replace("-", "−"), ha="center", va="bottom" if z > 0 else "top", fontsize=9)
    ax.axhline(0, color=ORANGE, lw=2.2, label="散る壁で数えた長さ（0の線）"); ax.set_xticks(i, [f"{a:g}" for a in A]); ax.set(xlabel="吸う割合（全部の面が同じ）", ylabel="散る壁で数えた長さより何%長いか", ylim=(-42, 98)); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("8×6×3mの散る部屋では、数えた長さは2つの式の間に来る"); save(fig, "a3418_between.png", SOURCE + "。100回の平均との差")

    R = [("8×6×3m・全部0.6", B["0.6"]), ("20×4×3m・全部0.6", O["long_even_0.6"]), ("6×6×6m・全部0.6", O["cube_even_0.6"]), ("8×6×3m・全部0.05", B["0.05"]), ("20×4×3m・全部0.2", O["long_even_0.2"]), ("8×6×3m・床だけ0.8", O["floor_only"])]
    fig, ax = plt.subplots(figsize=(9.4, 4.8)); y = np.arange(len(R))[::-1]
    for b, (n, v) in zip(y, R):
        k = v["add"]; ax.barh(b, 1 - v["left"] / k, .5, left=v["left"] / k, color="#e9e8e4", label="2つの式の間" if b == y[0] else None)
        ax.vlines(1, b - .32, b + .32, color=GRAY, lw=3, label="足す形の式（1倍）" if b == y[0] else None); ax.vlines(v["left"] / k, b - .32, b + .32, color=GRAY, lw=2.4, ls=(0, (2, 1)), label="残る割合の形の式" if b == y[0] else None)
        far = v["smooth"][0] / k > 2.2; ax.plot(v["diffuse"][0] / k, b, "o", color=ORANGE, ms=9, label="散る壁で数えた長さ" if b == y[0] else None); ax.plot(2.12 if far else v["smooth"][0] / k, b, ">" if far else "s", color=BLUE, ms=8, label="なめらかな壁で数えた長さ" if b == y[0] else None)
        if far: ax.text(2.08, b, f"{v['smooth'][0] / k:.2f}倍（枠の外）", ha="right", va="center", fontsize=9)
    ax.set_yticks(y, [n for n, _ in R]); ax.set(xlabel="足す形の式の値を1としたときの長さ", xlim=(.5, 2.2), ylim=(-.7, len(R) + .55)); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper right"); ax.set_title("間に来るとは限らない：なめらかな壁や、床だけが吸う部屋では外に出る")
    save(fig, "a3418_other_rooms.png", SOURCE + "。100回の平均。床だけの部屋は、ほかの面が0.05で平均0.25")


if __name__ == "__main__":
    main()
