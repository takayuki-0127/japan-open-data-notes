"""3130 点の間隔を12画素から6画素に細かくすると、同じ1画素の太りで、濃さ40%の所が濃くなる量は何倍になるのか（網点の重なり）

増える量は円の面積の式で出し、100組の版を画素で数えた値で確かめる。ほかの間隔・濃さ・太りの大きさでも倍率を並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import (density_of, radius_for, plate, painted, make_phase, mean_band, boot_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, RES, DATA, BLUE, LIGHT, GRAY, INK)

GAPS = (6., 8., 12., 16., 24.)
DENS = (10, 20, 30, 40, 50, 60, 70)
WIDTHS = (.25, .5, 1., 1.5)
SRC = "出典：作成者が置いた架空の場（乱数の種 3129）。"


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


def gain(c, gap, w=1.):
    """式：間隔 gap、濃さ c% の版の半径が w 画素太ったときの増え（ポイント）"""
    return float(density_of(radius_for(c, gap) + w, gap) - c)


def circle_gain(c, gap, w=1.):
    """隣とつながる分を引かず、円の面積だけで出した増え（ポイント）"""
    r = radius_for(c, gap); return float(100 * np.pi * (r + w) ** 2 / gap ** 2 - 100 * np.pi * r ** 2 / gap ** 2)


def counted(P, c, gap, w=1.):
    """画素で数えた増え［組］"""
    r = radius_for(c, gap); return np.array([painted(plate(0, p[0], r + w, gap)) - painted(plate(0, p[0], r, gap)) for p in P])


def ratio(a, b): return a / b


def main():
    P = make_phase(); out = {"field_check": check_field()}; V = {g: counted(P, 40, g) for g in GAPS}
    gaps = [{"gap": g, "radius": radius_for(40, g), "radius_after_over_half_gap": (radius_for(40, g) + 1) / (g / 2), "after_formula": 40 + gain(40, g), "gain_formula": gain(40, g), "gain_counted": band(V[g])} for g in GAPS]
    half = [{"from_gap": a, "to_gap": b, "times_formula": gain(40, b) / gain(40, a), "times_counted": list(boot_band(ratio, V[b], V[a]))} for a, b in ((24., 12.), (16., 8.), (12., 6.))]
    dens = []
    for c in DENS:
        a, b = (V[12.], V[6.]) if c == 40 else (counted(P, c, 12.), counted(P, c, 6.))
        dens.append({"density": c, "gain12_formula": gain(c, 12.), "gain12_counted": band(a), "gain6_formula": gain(c, 6.), "gain6_counted": band(b), "after6_formula": c + gain(c, 6.), "times_formula": gain(c, 6.) / gain(c, 12.), "times_counted": list(boot_band(ratio, b, a))})
    C = np.round(np.arange(5, 95.001, .05), 2); T = np.array([gain(c, 6.) / gain(c, 12.) for c in C]); two = float(C[np.flatnonzero(T >= 2).max()])
    wide = [{"gain_px": w, "gain12_formula": gain(40, 12., w), "gain6_formula": gain(40, 6., w), "times_formula": gain(40, 6., w) / gain(40, 12., w)} for w in WIDTHS]
    out.update(main={"gain12": gaps[2], "gain6": gaps[0], "times_formula": half[2]["times_formula"], "times_counted": half[2]["times_counted"], "circle_only_after6": 40 + circle_gain(40, 6.), "circle_only_times": circle_gain(40, 6.) / circle_gain(40, 12.)},
               by_gap=gaps, halving=half, by_density=dens, last_density_with_2_or_more=two, by_gain_px=wide, half_gap_half_gain={"gap": 6, "gain_px": .5, "gain_formula": gain(40, 6., .5)},
               max_gap_counted_vs_formula=max([abs(r["gain_counted"][0] - r["gain_formula"]) for r in gaps] + [abs(r[k + "_counted"][0] - r[k + "_formula"]) for r in dens for k in ("gain12", "gain6")]))
    write_json("a3130_main.json", out); write_csv(RES / "by_gap.csv", gaps); write_csv(RES / "by_density.csv", dens); write_csv(RES / "by_gain_px.csv", wide)
    write_csv(DATA / "runs_gain.csv", [{"run": i + 1, **{f"gap{int(g)}": float(V[g][i]) for g in GAPS}} for i in range(len(P))])

    # ---- 図1：間隔ごとの増え ----
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); x = np.arange(len(GAPS)); y = [r["gain_formula"] for r in gaps]
    ax.bar(x, 40, .58, color=BLUE, label="元の濃さ（40%）"); ax.bar(x, y, .58, bottom=40, color=LIGHT, edgecolor=INK, lw=.8, hatch="///", label="1画素太って増えた分")
    for i, v in enumerate(y): ax.text(i, 41.2 + v, "+" + f4(v, 2), ha="center", va="bottom", fontsize=11 if GAPS[i] in (6, 12) else 9.5, fontweight="bold" if GAPS[i] in (6, 12) else "normal")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(g)}画素" for g in GAPS]); ax.set_xlabel("点の間隔"); ax.set_ylabel("塗られる面積（%）"); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20))
    ax.set_title("濃さ40%の所は、間隔が細かいほど同じ1画素の太りで多く増える"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    save(fig, "a3130_gain_by_gap.png", SRC + "数字は増えた分（ポイント、式どおり）")

    # ---- 図2：濃さごとの倍率 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); ax.plot(C, T, color=GRAY, lw=2.2, label="式"); ax.plot(DENS, [r["times_counted"][0] for r in dens], "o", mfc="white", mec=BLUE, mew=1.7, ms=7.5, label="画素で数えた値（100組の平均どうしの比）")
    ax.axhline(2, color=INK, ls=":", lw=1.2, label="ちょうど2倍")
    for r in dens: ax.text(r["density"] + 1.2, r["times_formula"] + .06, f4(r["times_formula"], 2) + "倍", fontsize=11 if r["density"] == 40 else 9.5, fontweight="bold" if r["density"] == 40 else "normal")
    ax.set_xlim(0, 100); ax.set_ylim(0, 3); ax.set_xlabel("元の濃さ（%）"); ax.set_ylabel("間隔6画素の増え÷12画素の増え（倍）"); ax.set_title("間隔を12画素から6画素にしたときの倍率は、元の濃さで変わる"); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    save(fig, "a3130_times_by_density.png", SRC + "太りはどちらも1画素")

    # ---- 図3：塗った画素の見本 ----
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.6)); s = slice(264, 336)
    for ax, g in zip(axes, (12., 6.)):
        r = radius_for(40, g); a, b = (plate(0, P[0, 0], q, g)[s, s] for q in (r, r + 1)); ax.imshow(np.where(a, 2, np.where(b, 1, 0)), cmap=ListedColormap(["white", LIGHT, BLUE]), vmin=0, vmax=2, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"間隔{int(g)}画素：40% → {f4(40 + gain(40, g), 2)}%", fontsize=12)
        for z in ax.spines.values(): z.set_visible(True); z.set_color(GRAY)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=LIGHT)], labels=["元の点", "1画素太って増えた分"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .01), fontsize=10)
    fig.subplots_adjust(left=.01, right=.99, top=.9, wspace=.06, bottom=.12); save(fig, "a3130_sample.png", SRC + "画像の真ん中の72画素四方。1組目の版")


if __name__ == "__main__":
    main()
