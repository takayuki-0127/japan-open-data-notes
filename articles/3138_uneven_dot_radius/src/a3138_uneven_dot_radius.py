"""3138 点の半径が1つずつ1割ほどばらつくと、濃さ40%の版の全体の平均は動くのか、60画素四方ごとの濃さは何ポイント振れるか（網点の重なり）

点ごとに半径×（1＋0.1×平均0・標準偏差1の左右対称の山の形の値）。全体の濃さと四方ごとの濃さを、ばらつきのない同じ置き場所の版と比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import (make_phase, make_uneven, plate, plate_uneven, painted, tiles, spread, radius_for, mean_band, q_inv, round_half_up, field_check, rounded, save, _grid,
                    FIELD_EXPECTED, FIELD_SEED, GAP, SIZE, CELLS, RUNS, DATA, RES, BLUE, GREEN, GRAY, INK)

NO = 3138
REMAKE = (312901, 312902, 312903, 312904, 312905)      # 場を作り直すときの種
SIDES = (24, 60, 120)                                  # 四方の1辺（画素）
SHARES = (.05, .1, .2)                                 # 半径のばらつき（標準偏差、半径を1とした割合）
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [float(min(rows)), float(max(rows))]


def show(v, nd=2, plus=False):
    """図の数字（四捨五入。マイナスは全角の記号）"""
    x = round_half_up(v, nd)
    return ("+" if plus and x > 0 else "−" if x < 0 else "") + f"{abs(x):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3129）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def picture(ax, m, color, both=None):
    """塗った画素の見本図。both があれば、重なった所を INK で塗る"""
    z = m.astype(int) if both is None else m.astype(int) + both.astype(int)
    ax.imshow(z, cmap=ListedColormap(["white", color] + ([] if both is None else [INK])), vmin=0, vmax=1 if both is None else 2, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(GRAY)


class Neighbours:
    """1組の版の、画素ごとの近くの9個の点までの距離と点の番号。ばらつきと濃さを変えても使い回せる（塗り方は共通の場のばらつく版と同じ）"""
    def __init__(self, phase):
        u, v = _grid(0, phase, GAP, SIZE); i0, j0 = np.rint(u).astype(np.int32), np.rint(v).astype(np.int32); self.near = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                self.near.append(((u - i0 - i) ** 2 + (v - j0 - j) ** 2, ((i0 + i) % CELLS) * CELLS + (j0 + j) % CELLS))

    def count(self, z, share, r):
        """画素ごとに、いくつの点の円に入るか"""
        R = ((np.maximum(r * (1 + share * z), 0) / GAP).astype(np.float32) ** 2).ravel(); n = np.zeros((SIZE, SIZE), np.int8)
        for d2, k in self.near: n += d2 <= R.take(k)
        return n


def cases_of(P, Z, plans):
    """plans［(名前, 濃さ, ばらつき, 半径にかける値)］を100組ずつ流す。even はばらつきのない版、uneven はばらつく版"""
    got = {q[0]: ([], [], [], []) for q in plans}; evens = {c: radius_for(c) for c in {q[1] for q in plans}}
    for p, z in zip(P, Z):
        nb = Neighbours(p[0]); E = {}
        for c, r in evens.items():
            e = plate(0, p[0], r); E[c] = [painted(e)] + [spread(e, s) for s in SIDES]
        for name, c, share, shrink in plans:
            n = nb.count(z, share, evens[c] * shrink); m = n > 0; a, b, t, o = got[name]
            a.append(E[c]); b.append([painted(m)] + [spread(m, s) for s in SIDES]); t.append(tiles(m, 60).ravel())
            o.append(100.0 * float(np.maximum(n - 1, 0).sum()) / n.size)          # 隣の点と重なる面積（余分に入った回数だけ数える）
    out = {}
    for name, c, share, shrink in plans:
        a, b, t60, ov = [np.array(x) for x in got[name]]
        out[name] = {"density": c, "share": share, "even_painted": band(a[:, 0]), "uneven_painted": band(b[:, 0]), "change": band(b[:, 0] - a[:, 0]), "formula_change": float(c * share ** 2),
                     "sets_up": int((b[:, 0] > a[:, 0]).sum()), "set_sd": float(b[:, 0].std(ddof=1)), "set_min": float(b[:, 0].min()), "set_max": float(b[:, 0].max()),
                     "even_spread": {str(s): band(a[:, i + 1]) for i, s in enumerate(SIDES)}, "uneven_spread": {str(s): band(b[:, i + 1]) for i, s in enumerate(SIDES)},
                     "spread_change60": band(b[:, 2] - a[:, 2]), "tile60_q10": float(np.mean([q_inv(t, .1) for t in t60])), "tile60_q90": float(np.mean([q_inv(t, .9) for t in t60])),
                     "tile60_min": float(t60.min(1).mean()), "tile60_max": float(t60.max(1).mean()), "formula_spread60": float(c * np.sqrt(4 * share ** 2 + 2 * share ** 4) / 5), "overlap": band(ov)}
        out[name + "/t60"] = t60
    return out


def main():
    P, Z = make_phase(), make_uneven(); out = {"field_check": check_field()}
    plans = [((c, s), c, s, 1.0) for c in (10, 40, 70) for s in SHARES]
    got = cases_of(P, Z, [(f"{c}_{s}", c, s, k) for _, c, s, k in plans] + [("same", 40, .1, 1 / np.sqrt(1.01))])      # same：面積の平均が変わらないように、半径の平均を小さくする
    cases = {q[0]: got["%d_%s" % q[0]] for q in plans}; t60 = got["40_0.1/t60"]; main_ = cases[(40, .1)]; out["main"] = main_; out["same_area"] = got["same"]
    out["same_paint_as_common"] = all(np.array_equal(Neighbours(P[k, 0]).count(Z[k], s, radius_for(c)) > 0, plate_uneven(Z[k], s, 0, P[k, 0], radius_for(c))) for k in range(3) for c, s in ((40, .1), (70, .2)))
    out["same_area"]["shrink"] = float(1 / np.sqrt(1.01)); out["same_area"].pop("formula_change"); out["same_area"].pop("formula_spread60")
    out["cases"] = {f"{c}_{s}": v for (c, s), v in cases.items()}
    re = [cases_of(make_phase(k), make_uneven(k), [("x", 40, .1, 1.0)])["x"] for k in REMAKE]
    out["remake"] = {"seeds": list(REMAKE), "uneven_painted": [x["uneven_painted"][0] for x in re], "change": [x["change"][0] for x in re], "spread60": [x["uneven_spread"]["60"][0] for x in re],
                     "even_spread60": [x["even_spread"]["60"][0] for x in re], "tile60_q10": [x["tile60_q10"] for x in re], "tile60_q90": [x["tile60_q90"] for x in re]}
    out["remake_span"] = {k: span(v) for k, v in out["remake"].items() if k != "seeds"}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "cases.csv", [{"density": c, "share": s, "change": v["change"][0], "change_lo": v["change"][1], "change_hi": v["change"][2], "formula_change": v["formula_change"],
                                   "spread60_even": v["even_spread"]["60"][0], "spread60_uneven": v["uneven_spread"]["60"][0], "formula_spread60": v["formula_spread60"]} for (c, s), v in cases.items()])
    write_csv(DATA / "spread_by_side.csv", [{"side_px": s, "even": main_["even_spread"][str(s)][0], "uneven": main_["uneven_spread"][str(s)][0],
                                             "uneven_lo": main_["uneven_spread"][str(s)][1], "uneven_hi": main_["uneven_spread"][str(s)][2]} for s in SIDES])
    e60 = np.array([tiles(plate(0, p[0]), 60).ravel() for p in P]); bins = np.arange(32, 49, .5)
    he, hu = [100 * np.histogram(t, bins)[0] / t.size for t in (e60, t60)]
    write_csv(DATA / "tile60_hist.csv", [{"from": float(b), "to": float(b + .5), "even_pct": float(x), "uneven_pct": float(y)} for b, x, y in zip(bins, he, hu)])

    # 図1：60画素四方ごとの濃さ
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.6), sharex=True)
    for ax, h, col, nm in ((axes[0], he, BLUE, "半径がどれも同じ版"), (axes[1], hu, GREEN, "半径が1割ばらつく版")):
        ax.bar(bins[:-1] + .25, h, width=.46, color=col, label=nm); ax.set_ylabel("四方の割合（%）", fontsize=10); ax.set_ylim(0, max(h) * 1.25)
    for q, k in ((main_["tile60_q10"], "10%点"), (main_["tile60_q90"], "90%点")):
        axes[1].axvline(q, color=INK, ls=":", lw=1.3); axes[1].text(q + (-.12 if k == "10%点" else .12), max(hu) * 1.14, f"{k} {show(q)}%", fontsize=9, ha="right" if k == "10%点" else "left")
    axes[0].legend(fontsize=9.5, frameon=False, loc="upper right"); axes[1].legend(fontsize=9.5, frameon=False, loc="center right"); axes[1].set_xlabel("60画素四方ごとの濃さ（%）")
    fig.suptitle("全体の濃さはほとんど同じでも、四方ごとの濃さは広く散る", fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_tiles60.png", SRC + "濃さ40%、100組×100か所。2つの段で縦の軸の目盛りが違う", y=-.005)

    # 図2：全体の濃さの動き（式と数えた値）
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4), sharey=True)
    for ax, c in zip(axes, (10, 40, 70)):
        v = [cases[(c, s)] for s in SHARES]; y = [x["change"][0] for x in v]
        ax.bar(range(3), y, width=.55, color=GREEN, label="画素で数えた値"); ax.errorbar(range(3), y, [[x["change"][0] - x["change"][1] for x in v], [x["change"][2] - x["change"][0] for x in v]], fmt="none", ecolor=INK, capsize=3, lw=1, label="95%の幅")
        ax.plot(range(3), [x["formula_change"] for x in v], "D", color=GRAY, ms=7, label="隣と重ならないときの式")
        for i, x in enumerate(v): ax.text(i, (x["change"][2] if x["formula_change"] - x["change"][2] > .25 else max(x["change"][2], x["formula_change"]) + .04) + .06, show(x["change"][0], 2, True), ha="center", fontsize=9.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["5%", "10%", "20%"]); ax.set_title(f"濃さ{c}%", fontsize=11.5); ax.set_xlabel("半径のばらつき"); ax.set_ylim(0, 3.3)
    axes[0].set_ylabel("全体の濃さの動き（ポイント）"); axes[0].legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.suptitle("半径がばらつくと全体の濃さは上がる。濃さ70%では式より小さい", fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_mean_change.png", SRC + "100組の平均。棒の上の数字は数えた値", y=-.005)

    # 図3：見本図と四方の大きさ
    fig = plt.figure(figsize=(11, 4.1)); ax = [fig.add_subplot(1, 3, i) for i in (1, 2, 3)]
    picture(ax[0], plate(0, P[0, 0])[240:360, 240:360], BLUE); ax[0].set_title("半径がどれも同じ", fontsize=11)
    picture(ax[1], plate_uneven(Z[0], phase=P[0, 0])[240:360, 240:360], GREEN); ax[1].set_title("半径が1割ばらつく", fontsize=11)
    x = np.arange(3); e, u = [main_["even_spread"][str(s)][0] for s in SIDES], [main_["uneven_spread"][str(s)][0] for s in SIDES]
    ax[2].bar(x - .19, e, width=.36, color=BLUE, label="同じ半径"); ax[2].bar(x + .19, u, width=.36, color=GREEN, label="1割ばらつく")
    for i in range(3): ax[2].text(i - .19, e[i] + .06, show(e[i]), ha="center", fontsize=8.5); ax[2].text(i + .19, u[i] + .06, show(u[i]), ha="center", fontsize=8.5)
    ax[2].set_xticks(x); ax[2].set_xticklabels([f"{s}画素" for s in SIDES]); ax[2].set_xlabel("測る四方の1辺"); ax[2].set_ylabel("四方ごとの濃さの標準偏差\n（ポイント）", fontsize=9.5); ax[2].set_ylim(0, 4.2); ax[2].legend(fontsize=9, frameon=False)
    ax[2].set_title("広く測るほど散らばりは小さい", fontsize=11); fig.tight_layout()
    save(fig, f"a{NO}_sample_and_side.png", SRC + "濃さ40%。見本は1組目の真ん中の120画素四方で、色の付いた所が塗られた画素", y=-.005)


if __name__ == "__main__":
    main()
