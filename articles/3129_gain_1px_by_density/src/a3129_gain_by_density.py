"""3129 点の半径が1画素太ると、濃さ10%・40%・70%の所は、それぞれ何ポイント濃くなるのか（網点の重なり）

太りは半径に足す。増える量は円の面積の式で出し、100組の版を画素で数えた値で確かめる。
太りが0.5・1.5・2画素のとき、細るとき、いちばん増える濃さ、何倍かで見た場合も並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import (density_of, radius_for, plate, painted, make_phase, mean_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, GAP, RES, DATA, BLUE, LIGHT, GRAY, INK)

DENS = (10, 20, 30, 40, 50, 60, 70, 80, 90)
MAIN = (10, 40, 70)
GAINS = (.5, 1., 1.5, 2.)
SRC = "出典：作成者が置いた架空の場（乱数の種 3129）。間隔12画素。"


def f4(x, nd=4):
    """図や表の数字（四捨五入。後ろの0は書かない）"""
    return f"{round_half_up(x, nd):g}" if abs(x) < 1000 else str(round_half_up(x, nd))


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def tidy(o):
    """json に書く前に、小数を四捨五入で6桁にそろえる"""
    if isinstance(o, dict): return {k: tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tidy(v) for v in o]
    return round_half_up(float(o), 6) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o


def write_csv(path, rows):
    """行の並びを csv に書く。［平均, 下, 上］は3列に広げる"""
    flat = []
    for r in rows:
        q = {}
        for k, v in tidy(r).items():
            q.update({k: v[0], k + "_lo": v[1], k + "_hi": v[2]} if isinstance(v, list) else {k: "" if v is None else v})
        flat.append(q)
    ks = list(flat[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for q in flat: h.write(",".join(str(q[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def write_json(name, out):
    fc = out["field_check"]; o = tidy({k: v for k, v in out.items() if k != "field_check"})
    with open(RES / name, "w", encoding="utf-8") as h: json.dump({"field_check": fc, **o}, h, ensure_ascii=False, indent=1)


def gain(c, w):
    """式：濃さ c% の版の半径が w 画素太ったときの増え（ポイント）"""
    return float(density_of(max(radius_for(c) + w, 0)) - c)


def main():
    P = make_phase(); out = {"field_check": check_field()}; table, runs = [], []
    for c in DENS:
        r = radius_for(c); a = np.array([painted(plate(0, p[0], r)) for p in P])
        got = {w: np.array([painted(plate(0, p[0], r + w)) for p in P]) - a for w in (.5, 1., -1.)}
        table.append({"density": c, "radius": r, "after_formula": float(density_of(r + 1)), "gain_formula": gain(c, 1.), "gain_counted": band(got[1.]), "times_formula": float(density_of(r + 1)) / c,
                      "gain05_formula": gain(c, .5), "gain05_counted": band(got[.5]), "thin1_formula": gain(c, -1.), "thin1_counted": band(got[-1.]), "gain15_formula": gain(c, 1.5), "gain2_formula": gain(c, 2.)})
        if c in MAIN: runs.append(got[1.])
    # ---- いちばん増える濃さ（濃さ1〜99.99%を0.01%刻み） ----
    C = np.round(np.arange(1, 100, .01), 2); R = np.array([radius_for(c) for c in C]); peak, curve = [], {}
    for w in GAINS:
        g = density_of(R + w) - C; curve[w] = g; k = int(g.argmax())
        peak.append({"gain_px": w, "peak_density": float(C[k]), "peak_gain": float(g[k]), "touch_from_density": float(density_of(GAP / 2 - w)), "full_from_density": float(density_of(GAP / 2 ** .5 - w))})
    parts = [{"density": c, "ring": float(200 * np.pi * radius_for(c) / GAP ** 2), "corner": float(100 * np.pi / GAP ** 2), "touch_minus": float(100 * np.pi * (2 * radius_for(c) + 1) / GAP ** 2) - gain(c, 1.)} for c in DENS]
    out.update(main={str(r["density"]): r for r in table if r["density"] in MAIN}, by_density=table, peak=peak, parts_1px=parts, touch_density=float(density_of(GAP / 2)),
               max_gap_counted_vs_formula=max(abs(r[a + "_counted"][0] - r[a + "_formula"]) for r in table for a in ("gain", "gain05", "thin1")))
    write_json("a3129_main.json", out); write_csv(RES / "by_density.csv", table); write_csv(RES / "peak.csv", peak)
    write_csv(DATA / "runs_gain_1px.csv", [{"run": i + 1, "gain_10": float(runs[0][i]), "gain_40": float(runs[1][i]), "gain_70": float(runs[2][i])} for i in range(len(P))])

    # ---- 図1：元の濃さと増えた分 ----
    x = np.arange(len(DENS)); fig, ax = plt.subplots(figsize=(9.2, 4.8)); g = [r["gain_formula"] for r in table]
    ax.bar(x, DENS, .62, color=BLUE, label="元の濃さ"); ax.bar(x, g, .62, bottom=DENS, color=LIGHT, edgecolor=INK, lw=.8, hatch="///", label="1画素太って増えた分")
    for i, c in enumerate(DENS):
        ax.text(i, c + g[i] + 1.2, "+" + f4(g[i], 2), ha="center", va="bottom", fontsize=11 if c in MAIN else 9.5, fontweight="bold" if c in MAIN else "normal")
    ax.set_xticks(x); ax.set_xticklabels([f"{c}%" for c in DENS]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("元の濃さ"); ax.set_ylabel("塗られる面積（%）")
    ax.set_title("1画素太ったときの増えは、この9通りでは60%の所がいちばん大きい"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    save(fig, "a3129_gain_by_density.png", SRC + "数字は増えた分（ポイント、式どおり）")

    # ---- 図2：太りの大きさごとの増え ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True)
    for ax, w, key in zip(axes, (.5, 1.), ("gain05_counted", "gain_counted")):
        k = int(curve[w].argmax()); ax.plot(C, curve[w], color=GRAY, lw=2.2, label="式")
        ax.plot(DENS, [r[key][0] for r in table], "o", mfc="white", mec=BLUE, mew=1.7, ms=7, label="画素で数えた値（100組の平均）")
        ax.axvline(peak[GAINS.index(w)]["touch_from_density"], color=INK, ls=":", lw=1.2, label="これより濃いと、太って隣とつながる")
        ax.text(C[k], curve[w][k] + .7, f"最大 {f4(C[k], 2)}%で+{f4(curve[w][k], 2)}", ha="center", fontsize=9.5, bbox={"fc": "white", "ec": "none", "pad": 1.5})
        ax.set_title(f"半径が{w:g}画素太る", fontsize=12); ax.set_xlim(0, 100); ax.set_ylim(0, 33); ax.set_xlabel("元の濃さ（%）")
    axes[0].set_ylabel("増える量（ポイント）"); axes[0].legend(frameon=False, fontsize=9, loc="upper left"); fig.tight_layout()
    save(fig, "a3129_gain_curve.png", SRC + "点線は、太ったあとの半径が間隔の半分になる濃さ")

    # ---- 図3：塗った画素の見本 ----
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.2)); s = slice(264, 336)
    for ax, c in zip(axes, MAIN):
        r = radius_for(c); a, b = (plate(0, P[0, 0], q)[s, s] for q in (r, r + 1)); ax.imshow(np.where(a, 2, np.where(b, 1, 0)), cmap=ListedColormap(["white", LIGHT, BLUE]), vmin=0, vmax=2, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"濃さ{c}% → {f4(density_of(r + 1), 2)}%", fontsize=12)
        for z in ax.spines.values(): z.set_visible(True); z.set_color(GRAY)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=LIGHT)], labels=["元の点", "1画素太って増えた分"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .01), fontsize=10)
    fig.subplots_adjust(left=.01, right=.99, top=.9, wspace=.06, bottom=.12); save(fig, "a3129_sample.png", SRC + "画像の真ん中の72画素四方。1組目の版")


if __name__ == "__main__":
    main()
