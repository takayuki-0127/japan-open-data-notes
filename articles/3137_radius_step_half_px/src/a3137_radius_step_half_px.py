"""3137 点の半径を0.5画素刻みでしか変えられないと、狙った濃さと画素で数えた濃さは、いちばん外れる所で何ポイント違うか（網点の重なり）

狙いは1〜99%を1%ずつ。式で出した半径にいちばん近い刻みの半径を選び、版を塗って濃さを数える。版の置き方は3通りを並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from common import (make_phase, plate, painted, density_of, radius_for, mean_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, SHIFT_RUNS, DATA, RES, BLUE, GRAY, INK)

NO = 3137
AIMS = np.arange(1, 100)                    # 狙いの濃さ（%）
STEPS_R = (1.0, 0.5, 0.25, 0.1)             # 半径の刻み（画素）
JOIN = 25 * np.pi                           # 隣の点とつながる濃さ（%。半径6画素）
# 版の置き方：名前、1枚目の版との角度の差、版のずれ（None なら共通の場の初めの20組）
WAYS = {"tilt10": ("傾き10度", 0, None), "corner": ("傾き0度・点の真ん中が画素の角", -10, (0, 0)),
        "center": ("傾き0度・点の真ん中が画素の真ん中", -10, (.5 / 12, .5 / 12))}
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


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


P = make_phase()[:SHIFT_RUNS]
_seen = {}


def upright(way, r):
    """傾き0度の版の濃さ（%）。間隔12画素の1ますがくり返すので、12×12画素を整数（1/20画素を1とする）で数える。円のふちにちょうど乗る画素も入れる"""
    a = np.arange(12) * 20 + (10 if way == "corner" else 0); d = np.minimum(a, 240 - a) ** 2
    return 100.0 * np.count_nonzero(d[:, None] + d[None] <= int(round(r * 20)) ** 2) / 144


def counted(way, r):
    """半径 r の版を画素で数えた濃さ。傾き10度は20組ぶんの値、傾き0度は置き場所が決まるので1つ"""
    k = (way, round(float(r), 6))
    if k not in _seen:
        _, turn, ph = WAYS[way]
        _seen[k] = [painted(plate(turn, p[0], r)) for p in P] if ph is None else [upright(way, r)]
    return _seen[k]


def worst(d, sel=None):
    """外れ d のうち、いちばん大きいものとその狙い"""
    a = np.where(np.ones(len(d), bool) if sel is None else sel, np.abs(d), -1); i = int(a.argmax())
    return {"off": float(d[i]), "aim": int(AIMS[i])}


def measure(way, step):
    rs = np.arange(1, int(9 / step + .5) + 1) * step; aim_r = np.array([radius_for(c) for c in AIMS])
    near = np.array([rs[np.abs(rs - r).argmin()] for r in aim_r])
    level = np.array([np.mean(counted(way, r)) for r in rs])
    off = np.array([np.mean(counted(way, r)) for r in near]) - AIMS
    pick = np.array([level[np.abs(level - c).argmin()] for c in AIMS]) - AIMS
    w = worst(off); i = w["aim"] - 1
    out = {"worst": w, "worst_radius": float(near[i]), "worst_above": {"off": float(off.max()), "aim": int(AIMS[off.argmax()])},
           "worst_below": {"off": float(off.min()), "aim": int(AIMS[off.argmin()])}, "mean_abs": float(np.abs(off).mean()),
           "over_2_points": int((np.abs(off) > 2).sum()), "worst_before_join": worst(off, AIMS < JOIN), "worst_after_join": worst(off, AIMS > JOIN),
           "off_at": {str(c): float(off[c - 1]) for c in (10, 40, 70)}, "pick_by_count": {**worst(pick), "mean_abs": float(np.abs(pick).mean())}}
    if way == "tilt10":
        out["worst_band"] = band(np.array(counted(way, near[i])) - w["aim"])
    return out, off, rs, level, near


def main():
    out = {"field_check": check_field(), "join_density": JOIN}
    res, off5, lev5 = {}, {}, {}
    for way in WAYS:
        res[way] = {}
        for s in STEPS_R:
            m, off, rs, level, near = measure(way, s); res[way][str(s)] = m
            if s == 0.5: off5[way], lev5[way] = off, level; rs5, near5 = rs, near
    f = density_of(near5) - AIMS
    out["formula_half_step"] = {"worst": worst(f), "worst_above": {"off": float(f.max()), "aim": int(AIMS[f.argmax()])}, "mean_abs": float(np.abs(f).mean())}
    out["by_way"] = res
    out["ratio_corner_over_tilt10"] = res["corner"]["0.5"]["worst"]["off"] / res["tilt10"]["0.5"]["worst"]["off"]
    # 刻みを1つ上げても濃さが動かない段（すき間がなくなって100%になる前まで）
    out["same_level"] = {w: [{"from": float(rs5[i]), "to": float(rs5[i + 1]), "density": float(lev5[w][i])} for i in range(len(rs5) - 1)
                             if lev5[w][i] == lev5[w][i + 1] < 100] for w in WAYS}
    # 傾き10度の、組ごとの濃さの振れ（いちばん外れる所の半径）
    v = counted("tilt10", res["tilt10"]["0.5"]["worst_radius"]); out["tilt10_set_range_at_worst"] = float(max(v) - min(v))
    # 傾き0度の数え方の照らし合わせ：600×600画素を塗った版との差（刻み0.5画素の18の半径）。違うのは、円のふちにちょうど乗る画素がある半径だけ
    gap = {w: [abs(painted(plate(WAYS[w][1], WAYS[w][2], r)) - upright(w, r)) for r in rs5] for w in ("corner", "center")}
    out["upright_vs_plate"] = {w: {"same_radii": int(sum(g < 1e-9 for g in v)), "different_radii": [float(r) for r, g in zip(rs5, v) if g >= 1e-9]} for w, v in gap.items()}
    out["upright_vs_plate"]["center_radius_plus_0.001"] = float(max(abs(painted(plate(-10, WAYS["center"][2], r + .001)) - upright("center", r)) for r in rs5))
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_step.csv", [{"way": w, "step_px": s, "worst_off": m["worst"]["off"], "worst_aim": m["worst"]["aim"], "mean_abs": m["mean_abs"],
                                     "over_2_points": m["over_2_points"], "pick_by_count_worst": m["pick_by_count"]["off"], "pick_by_count_aim": m["pick_by_count"]["aim"]}
                                    for w in WAYS for s in STEPS_R for m in [res[w][str(s)]]])
    write_csv(DATA / "off_by_aim.csv", [{"aim": int(c), "radius_formula": float(radius_for(c)), "radius_used": float(near5[c - 1]), "formula": float(f[c - 1]),
                                         **{w: float(off5[w][c - 1]) for w in WAYS}} for c in AIMS])
    write_csv(DATA / "levels.csv", [{"radius": float(r), "formula": float(density_of(r)), **{w: float(lev5[w][i]) for w in WAYS}} for i, r in enumerate(rs5)])

    way_small = lambda m: -8 < m["off"] < 0
    # 図1：狙いごとの外れ
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 8.2), sharex=True, sharey=True)
    for ax, w in zip(axes, WAYS):
        ax.bar(AIMS, off5[w], width=.8, color=BLUE, label="画素で数えた濃さ−狙い"); ax.axhline(0, color=INK, lw=.8)
        ax.axvline(JOIN, color=INK, ls=":", lw=1.2, label="隣の点とつながる濃さ（78.54%）")
        m = res[w]["0.5"]["worst"]; ax.annotate(f"狙い{m['aim']}%で{show(m['off'], 2, True)}", (m["aim"], m["off"]), xytext=(m["aim"] - 7 if m["off"] < 0 else m["aim"] + 6, m["off"] - (2.5 if way_small(m) else 0)), ha="right" if m["off"] < 0 else "left", va="center", fontsize=9.5,
                                               arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
        ax.set_title(WAYS[w][0], fontsize=11.5, loc="left"); ax.set_ylim(-13, 13); ax.set_ylabel("外れ（ポイント）", fontsize=9.5)
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper left", ncol=2); axes[2].set_xlabel("狙いの濃さ（%）")
    fig.suptitle("半径0.5画素刻みの外れは、点の並びと画素の並びの合い方で違う", fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_off_by_aim.png", SRC + "傾き10度は20組の平均", y=-.005)

    # 図2：刻みを細かくしたとき
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(len(STEPS_R))
    for w, ls, mk in zip(WAYS, ("-", "--", ":"), ("o", "s", "^")):
        ax.plot(x, [abs(res[w][str(s)]["worst"]["off"]) for s in STEPS_R], color=BLUE, ls=ls, marker=mk, ms=7, mfc="white" if mk != "o" else BLUE, label=WAYS[w][0])
    ax.set_xticks(x); ax.set_xticklabels([f"{s:g}画素" for s in STEPS_R]); ax.set_ylim(0, 14); ax.set_xlabel("半径の刻み"); ax.set_ylabel("いちばん大きい外れの大きさ（ポイント）", fontsize=10)
    ax.set_title("刻みを0.1画素にしても、傾き0度では外れが残る"); ax.legend(fontsize=9, frameon=False, loc="lower left")
    save(fig, f"a{NO}_by_step.png", SRC + "傾き10度は20組の平均。狙い1〜99%のうち、いちばん外れる所")

    # 図3：半径を0.5画素ずつ上げたときの濃さ
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True); g = np.linspace(0, 9, 400)
    for ax, w in zip(axes, WAYS):
        ax.plot(g, density_of(g), color=GRAY, lw=1.5, label="式の濃さ"); ax.plot(rs5, lev5[w], "o", color=BLUE, ms=5, label="画素で数えた濃さ")
        ax.set_title(WAYS[w][0].replace("・", "\n"), fontsize=10.5); ax.set_xlabel("点の半径（画素）"); ax.set_ylim(0, 105); ax.set_xticks(range(0, 10))
    axes[0].set_ylabel("濃さ（%）"); axes[0].legend(fontsize=9, frameon=False, loc="upper left")
    fig.suptitle("点の真ん中が画素の角だと、半径を上げても濃さが動かない段がある", fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_levels.png", SRC + "半径は0.5画素ずつ")

    # 図4：見本図（同じ半径5.5画素）
    fig, axes = plt.subplots(1, 3, figsize=(10, 4)); r = res["tilt10"]["0.5"]["worst_radius"]
    for ax, w in zip(axes, WAYS):
        m = plate(WAYS[w][1], P[0, 0] if WAYS[w][2] is None else WAYS[w][2], r); picture(ax, m[276:324, 276:324], BLUE)
        ax.set_title(WAYS[w][0].replace("・", "\n") + f"\n画像全体の濃さ {show(painted(m))}%", fontsize=10)
    fig.legend(handles=[Patch(color=BLUE, label="塗られた画素"), Patch(fc="white", ec=GRAY, label="塗られない画素")], loc="lower center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(.5, -.04))
    fig.suptitle(f"同じ半径{r:g}画素でも、置き方で塗られる画素の数が違う（狙い72%）", fontsize=12.5, y=1.05); fig.tight_layout()
    save(fig, f"a{NO}_sample.png", SRC + "真ん中の48画素四方。傾き10度は1組目", y=-.06)


if __name__ == "__main__":
    main()
