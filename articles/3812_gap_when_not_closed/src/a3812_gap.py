"""3812 輪にならなかった並べ方では、最後の端は最初の端から半径の何倍離れ、半径より近くまで戻る並べ方は何%あるのか？（模型の線路）

基本の箱（曲線8本・直線4本）の495通りから輪になる15通りを除き、480通りの端の離れを数える。
離れの小さい順と、つなぎ目を曲げて閉じるのに要る角度の小さい順がそろうかも見る。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *
from common import L, R, S, H, EPS
from other_way import left_gap, CLOSED

NO = 3812
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の模型の線路。並べる順を全部数えた値"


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


def gaps(box=BASIC, deg=CURVE_DEG, straight=STRAIGHT):
    """輪にならない並べ方の離れ（同じ離れが端数で分かれないように、小数9桁にそろえる）"""
    g, same = ends(orders(box), deg, straight); lp = (g < EPS) & same
    return g[~lp].round(9), g.round(9), same


def summary(name, box=BASIC, deg=CURVE_DEG, straight=STRAIGHT):
    x, every, same = gaps(box, deg, straight)
    return {"rule": name, "not_loops": len(x), "median": q_inv(x, .5), "mean": float(x.mean()), "near": int((x < 1).sum()), "near_pct": 100 * float((x < 1).mean()), "just_1": int((x == 1).sum()), "p10": q_inv(x, .1), "p90": q_inv(x, .9), "min": float(x.min()), "max": float(x.max()),
            "kinds": len(np.unique(x.round(6))), "same_way_pct": 100 * float(same.mean()), "with_loops_median": q_inv(every, .5), "with_loops_near_pct": 100 * float((every < 1).mean())}


def ranks(x):
    """小さい順の順位（同じ値は順位の平均）"""
    _, i, n = np.unique(x, return_inverse=True, return_counts=True); e = np.cumsum(n)
    return (e - (n - 1) / 2)[i]


def main():
    out = {"field_check": checked()}; o = orders(BASIC); lp = is_loop(o); q = o[~lp]; x, _, _ = gaps(); out["main"] = summary("主な場")
    out["within"] = [{"within": t, "orders": int((x < t).sum()), "pct": 100 * float((x < t).mean())} for t in (.5, .6, .8, 1., 1.5, 2., 3., 4.)]
    u, c = np.unique(x.round(6), return_counts=True); out["kinds"] = [{"gap": float(a), "orders": int(b)} for a, b in zip(u, c)]
    # 別の作り：曲線を使わず、向きごとの直線の本数だけで離れを出す（曲線は1周して元に戻る）
    h = np.radians(45) * np.cumsum(q == L, 1); v = np.hypot((np.cos(h) * (q == S)).sum(1), (np.sin(h) * (q == S)).sum(1)); out["other_way_max_diff"] = float(np.abs(v - x).max())
    out["by_length"] = [summary(f"直線の長さ{nd(t)}", straight=t) for t in (.5, .7, .9, .95, 1., 1.2, 1.3, 1.4)]
    out["by_box"] = [summary(n, b, d) for n, b, d in (("直線2本", (8, 0, 2, 0), 45), ("主な場（直線4本）", BASIC, 45), ("直線6本", (8, 0, 6, 0), 45), ("直線8本", (8, 0, 8, 0), 45), ("右へも曲げる箱", BOTH, 45), ("曲線90度・4本", (4, 0, 4, 0), 90), ("曲線60度・6本", (6, 0, 4, 0), 60), ("曲線30度・12本", (12, 0, 4, 0), 30))]

    # ---- 離れと、閉じるのに要る曲げ ----
    # 要る曲げは形で決まるので、始めの部品・裏返し・逆にたどるだけの違いは1つにまとめて出す（同じ形なら同じ角度）
    _, first, back = np.unique(shape_keys(q), return_index=True, return_inverse=True); b = bend_need(q[first])[0][back]; each, longer = bend_need(q)[0], bend_need(q, turns=60)[0]; ok = np.isfinite(b); b = b.round(6); r1, r2 = ranks(x), ranks(b); i, j = np.triu_indices(len(x), 1); s = np.sign(x[i] - x[j]) * np.sign(b[i] - b[j])
    near, k = x < 1, int(np.argmin(b))
    # 別の解き方（other_way.py）：26種類とも、要る曲げより0.001度広い上限で閉じ、0.001度狭い上限では閉じないか
    rng = np.random.default_rng([3812, 0]); need = bend_need(q[first])[0]; wide, narrow = (left_gap(q[first], need + w, 20, rng) for w in (.001, -.001))
    out["bend"] = {"no_answer": int((~ok).sum()), "rank_correlation": float(np.corrcoef(r1, r2)[0, 1]), "kinds": len(first), "each_no_answer": int((~np.isfinite(each)).sum()), "each_max_diff": float(np.abs(each - b)[np.isfinite(each)].max()), "longer_no_answer": int((~np.isfinite(longer)).sum()), "longer_max_diff": float(np.abs(longer - need[back]).max()), "longer_of_no_answer": sorted(set(longer[~np.isfinite(each)].round(4).tolist())),
                   "other_way": {"kinds": len(first), "starts": 20, "closed_0.001deg_wider": int((wide < CLOSED).sum()), "closed_0.001deg_narrower": int((narrow < CLOSED).sum()), "smallest_left_gap_narrower": round(float(narrow.min()), 6)}, "pairs": len(i), "pairs_same": int((s > 0).sum()), "pairs_opposite": int((s < 0).sum()), "pairs_tied": int((s == 0).sum()), "pairs_same_pct_of_untied": 100 * float((s > 0).sum() / (s != 0).sum()),
                   "smallest_bend": float(b[k]), "gap_of_smallest_bend": float(x[k]), "bend_of_nearest": [float(b[x == x.min()].min()), float(b[x == x.min()].max())], "near_bend": [float(b[near].min()), q_inv(b[near], .5), float(b[near].max())], "far_bend": [float(b[~near].min()), q_inv(b[~near], .5), float(b[~near].max())],
                   "up_to_11": {"orders": int((b <= 11).sum()), "rank_correlation": float(np.corrcoef(ranks(x[b <= 11]), ranks(b[b <= 11]))[0, 1]), "max": float(b[b <= 11].max())},
                   "by_deg": [{"bend_up_to": d, "orders": int((b <= d).sum()), "orders_near": int((b[near] <= d).sum()), "gap_max": float(x[b <= d].max())} for d in (4, 5, 6, 7, 8, 10)]}
    dump(out); wcsv(RES / "by_length.csv", out["by_length"]); wcsv(RES / "by_box.csv", out["by_box"]); wcsv(RES / "gap_kinds.csv", out["kinds"])
    wcsv(DATA / "all_480_orders.csv", [{"order": text(a), "gap": float(g), "bend_need_deg": float(d)} for a, g, d in zip(q, x, b)])

    # ---- 図1：線路の絵 ----
    m = out["main"]; pick = [(q[np.nonzero(x == v)[0][0]], v, n) for v, n in ((m["min"], "いちばん近い"), (m["median"], "真ん中の値"), (m["max"], "いちばん遠い"))]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9)); box = []
    for ax, (one, v, n) in zip(axes, pick):
        draw_track(ax, one); p = walk(one)[0][0]; ax.plot([0, p[-1, 0]], [0, p[-1, 1]], color=INK, ls=":", lw=1.6); ax.set_title(f"{n}：半径の{nd(v, 4)}倍", fontsize=12); box.append(outline(one)[0])
    w = max(np.ptp(e, axis=0).max() for e in box) * .54
    for ax, e in zip(axes, box):
        cx, cy = (e.max(0) + e.min(0)) / 2; ax.set_xlim(cx - w, cx + w); ax.set_ylim(cy - w * .75, cy + w * .75)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=4, label="曲線"), Line2D([], [], color=ORANGE, lw=4, label="直線"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="始めの端"), Line2D([], [], marker="o", ls="", color=INK, label="最後の端")], loc="lower center", bbox_to_anchor=(.5, -.03), ncol=4, frameon=False)
    save(fig, f"a{NO}_tracks.png", SRC + "。同じ離れの並べ方のうち、数え上げの順で最初のもの", y=-.05)

    # ---- 図2：離れの散らばり ----
    fig, ax = plt.subplots(figsize=(9.4, 4.5)); ax.bar(u, c, width=.05, color=LIGHT, edgecolor=GRAY, lw=.5, label="輪にならない480通り"); ax.bar(0, lp.sum(), width=.05, color="white", edgecolor=GRAY, label="輪になる15通り（離れ0）")
    ax.axvline(1, color=INK, ls=":", lw=1.3); ax.axvline(m["median"], color=BLUE, lw=1.3, ls="--", zorder=0); t = c.max() * 1.1
    ax.text(.97, t * 1.12, f"半径より近い\n{m['near']}通り（{nd(m['near_pct'], 1)}%）", ha="right", va="top", fontsize=10); ax.text(m["median"] + .04, t * 1.12, f"真ん中の値 {nd(m['median'], 1)}倍", color=BLUE, va="top", fontsize=10)
    ax.set_ylim(0, t * 1.15); ax.set_xlim(-.15, 4.2); ax.set_xlabel("最後の端の、始めの端からの離れ（曲線の半径＝1）"); ax.set_ylabel("並べる順の数（通り）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("離れは飛び飛びの値になり、0と0.5858倍の間には1つもない"); save(fig, f"a{NO}_gap.png", SRC)

    # ---- 図3：離れと要る曲げ ----
    fig, ax = plt.subplots(figsize=(8.6, 5)); pts, n = np.unique(np.c_[x, b], axis=0, return_counts=True)
    ax.scatter(pts[:, 0], pts[:, 1], s=14 * n, color=LIGHT, edgecolor=GRAY, lw=.7, label="並べる順（丸の広さは通りの数）"); ax.axvline(1, color=INK, ls=":", lw=1.3, label="曲線の半径と同じ離れ")
    ax.set_xlim(0, 4.3); ax.set_ylim(0, None); ax.set_xlabel("曲げないときの、端の離れ（曲線の半径＝1）"); ax.set_ylabel("輪に閉じるのに要る、つなぎ目の曲げ（度）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("端が近いほど小さい曲げで閉じる、とは限らない（480通り）"); save(fig, f"a{NO}_gap_and_bend.png", SRC)


if __name__ == "__main__":
    main()
