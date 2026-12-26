"""3810 曲線12本を、1本ごとに左か右かでたらめな向きにつなぐと、向きがそろって戻る回は約26%あるのに、場所までぴったり戻る回は何%なのか？（模型の線路）

左右の選び方を全部（12本なら4,096通り）数え、最後の端の向きと場所が戻るかを見る。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *
from common import L, R, S, H, EPS

NO = 3810
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の模型の線路"


def nd(x, n=2):
    """図の字：四捨五入（いらない0は付けない）"""
    s = f"{round_half_up(x, n):.{n}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        for x in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in x.values()])


def text(one):
    return "".join("LRSH"[k] for k in one)


COLOR = {L: BLUE, R: PURPLE, S: ORANGE}


def draw_track(ax, one, deg=CURVE_DEG, lw=4.5):
    """並べ方1つの線路の絵。つなぎ目に短い線を入れる。始めの端は白い丸、最後の端は黒い丸（輪なら白い丸だけ）"""
    q, who = outline(one, deg); p, h = walk(one, deg); p, h = p[0], h[0] * np.radians(deg)
    for i, k in enumerate(one):
        e = q[np.r_[np.nonzero(who == i)[0], np.nonzero(who == i)[0][-1] + 1]]
        ax.plot(e[:, 0], e[:, 1], color=COLOR[int(k)], lw=lw, solid_capstyle="butt", zorder=2)
    n = np.c_[-np.sin(h), np.cos(h)] * .16
    for a, b in zip(p - n, p + n):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1, zorder=3)
    if np.hypot(*p[-1]) > EPS:
        ax.plot(*p[-1], "o", color=INK, ms=7, zorder=4)
    ax.plot(*p[0], "o", color="white", mec=INK, mew=1.5, ms=7, zorder=5)
    ax.set_aspect("equal"); ax.axis("off")


def every(m, deg=CURVE_DEG, part=50_000):
    """曲線 m 本の左右の選び方を全部。返り値：離れ、向きがそろうか、左の本数、輪になる並べ方"""
    gap, same, left, keep = [], [], [], []
    for i in range(0, 2 ** m, part):
        v = np.arange(i, min(2 ** m, i + part)); q = ((v[:, None] >> np.arange(m - 1, -1, -1)) & 1).astype(np.int8)
        g, s = ends(q, deg); gap.append(g); same.append(s); left.append((q == L).sum(1)); keep.append(q[(g < EPS) & s])
    return np.concatenate(gap), np.concatenate(same), np.concatenate(left), np.concatenate(keep)


def count(m, deg=CURVE_DEG):
    g, s, _, k = every(m, deg); lp = (g < EPS) & s; o = s & ~lp; rep = shapes(k)[0] if len(k) else []
    return {"curves": m, "deg": deg, "orders": len(g), "same_way": int(s.sum()), "same_way_pct": 100 * float(s.mean()), "loops": int(lp.sum()), "loops_pct": 100 * float(lp.mean()),
            "loops_in_same_way_pct": 100 * float(lp.sum() / s.sum()), "shapes": len(rep), "shapes_touching": int(sum(crosses(x, deg)[0] for x in rep)), "nearest_not_loop": float(g[o].min()), "median_not_loop": q_inv(g[o].round(9), .5),
            "near_radius_not_loop": int((o & (g < 1 - 1e-9)).sum())}


def by_whole_numbers():
    """小数を使わない確かめ：45度おきの点を（整数＋整数×√2の半分）で足し、12本の輪の数を数える"""
    cs = np.array([(2, 0), (0, 1), (0, 0), (0, -1), (-2, 0), (0, -1), (0, 0), (0, 1)]); q = ((np.arange(4096)[:, None] >> np.arange(11, -1, -1)) & 1)
    t = np.where(q == L, 1, -1); h1 = np.cumsum(t, 1); h0 = h1 - t; sn = lambda h: cs[(h - 2) % 8]; co = lambda h: cs[h % 8]
    x = (t[..., None] * (sn(h1) - sn(h0))).sum(1); y = (t[..., None] * (co(h0) - co(h1))).sum(1)
    return (h1[:, -1] % 8 == 0) & (x == 0).all(1) & (y == 0).all(1)


def main():
    out = {"field_check": checked()}; g, s, left, k = every(12); lp = (g < EPS) & s; o = s & ~lp
    rep, cnt = shapes(k); out["main"] = {**count(12), "loop_orders": [text(x) for x in k], "shape_rep": [text(x) for x in rep], "loops_left_counts": sorted(set(left[lp].tolist())), "shapes_mirror_apart": len(shapes(k, False)[0]),
                                         "all_left_gap": float(g[0]), "all_left_same_way": bool(s[0]), "farthest_same_way": float(g[o].max())}
    out["same_way_by_left"] = [{"left": int(n), "orders": int((left == n).sum()), "same_way": int((s & (left == n)).sum()), "loops": int((lp & (left == n)).sum()), "nearest_not_loop": float(g[o & (left == n)].min())} for n in range(13) if (s & (left == n)).any()]
    out["other_way_same"] = int((by_whole_numbers() == lp).sum())
    out["by_curves"] = [count(m) for m in (8, 10, 12, 14, 16, 18, 20)]
    out["by_degree"] = [count(12, d) for d in (30, 45, 60, 90)]
    out["by_left_share"] = [{"left_share_pct": p, "same_way_pct": 100 * float((w := (p / 100) ** left * (1 - p / 100) ** (12 - left))[s].sum()), "loops_pct": 100 * float(w[lp].sum())} for p in (50, 60, 70, 80, 90)]
    draw = []
    for i in range(1, 6):
        q = (np.random.default_rng([NO * 100 + i, 1]).random((400_000, 12)) < .5).astype(np.int8); a, b = ends(q); draw.append({"draw": i, "same_way_pct": 100 * float(b.mean()), "loops_pct": 100 * float(((a < EPS) & b).mean())})
    out["draws"] = draw; u, c = np.unique(g[s].round(6), return_counts=True); out["gap_kinds"] = len(u); dump(out)
    for n in ("by_curves", "by_degree"):
        wcsv(RES / f"{n}.csv", out[n])
    wcsv(DATA / "gap_when_same_way.csv", [{"gap": float(a), "orders": int(b)} for a, b in zip(u, c)])

    # ---- 図1：線路の絵 ----
    md = out["main"]["median_not_loop"]; q = ((np.arange(4096)[:, None] >> np.arange(11, -1, -1)) & 1).astype(np.int8); one = q[np.nonzero(o & (np.abs(g - md) < 1e-6))[0][0]]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.5])); draw_track(ax[0], k[0]); draw_track(ax[1], one); p = walk(one)[0][0]
    ax[1].plot([0, p[-1, 0]], [0, p[-1, 1]], color=INK, ls=":", lw=1.4); ax[0].set_title("場所まで戻る形（12通りともこの形）", fontsize=12); ax[1].set_title(f"向きだけ戻る例（離れは半径の{nd(md, 4)}倍）", fontsize=12)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=4, label="左へ曲げた曲線"), Line2D([], [], color=PURPLE, lw=4, label="右へ曲げた曲線"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="始めの端"), Line2D([], [], marker="o", ls="", color=INK, label="最後の端")], loc="lower center", bbox_to_anchor=(.5, -.06), ncol=4, frameon=False)
    save(fig, f"a{NO}_tracks.png", SRC + "。右は、離れが真ん中の値になる並べ方のうち、数え上げの順で最初のもの", y=-.09)

    # ---- 図2：本数ごと ----
    r = out["by_curves"]; x = np.arange(len(r)); fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for a, key, t, top in ((ax[0], "same_way_pct", "向きがそろう", 34), (ax[1], "loops_pct", "場所までぴったり戻る", .95)):
        a.bar(x, [v[key] for v in r], color=[BLUE if v["curves"] == 12 else GRAY for v in r], width=.62)
        for i, v in enumerate(r):
            a.text(i, v[key] + top * .015, f"{round_half_up(v[key], 2):.2f}" if top > 1 else nd(v[key], 4), ha="center", fontsize=10)
        a.set_xticks(x); a.set_xticklabels([f"{v['curves']}本" for v in r]); a.set_ylim(0, top); a.set_ylabel("左右の選び方の全部のうち（%）"); a.set_title(t + "（縦の目盛りは左右で違う）", fontsize=12); a.set_xlabel("曲線の本数")
    ax[1].legend(handles=[Patch(color=BLUE, label="主な場（12本）"), Patch(color=GRAY, label="本数を変えた値")], frameon=False); fig.tight_layout(); save(fig, f"a{NO}_by_curves.png", SRC + "。左右の選び方を全部数えた値")

    # ---- 図3：離れの散らばり ----
    fig, ax = plt.subplots(figsize=(9.4, 4.4)); b = np.arange(0, 10.01, .5); v = g[o].round(9)
    ax.hist(v, bins=b, color=LIGHT, edgecolor="white", label=f"場所は戻らない {o.sum():,}通り"); ax.bar(0, lp.sum(), width=.18, color=BLUE, label=f"場所まで戻る {lp.sum()}通り（離れ0）"); ax.axvline(1, color=INK, ls=":", lw=1.4, label="曲線の半径と同じ離れ")
    ax.set_xlim(-.3, 10); ax.set_xlabel("最後の端の、始めの端からの離れ（曲線の半径＝1。0.5ごと）"); ax.set_ylabel("左右の選び方の数（通り）"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(.12, 1))
    ax.set_title("向きがそろった1,056通りの、端の離れ（曲線12本）"); save(fig, f"a{NO}_gap.png", SRC + "。左右の選び方を全部数えた値")


if __name__ == "__main__":
    main()
