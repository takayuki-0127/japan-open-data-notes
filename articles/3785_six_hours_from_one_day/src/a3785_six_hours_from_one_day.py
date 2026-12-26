"""3785 「1年の平均で6時間以上」の場所を選ぶとき、1月・3月・6月の1日だけで決めると、選び違える場所は何%ずつあるのか？（植木の日当たり）

各月15日の日の当たる時間が6時間以上かどうかを、1年（各月15日の12日）の平均が6時間以上かどうかと比べ、
食い違う場所の割合を、300の架空の庭×192か所で数える。この場面だけの乱数はない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from common import *

MODES = {   # 場の決まりを1つだけ変える
    "北緯30度": dict(lat=30.0), "北緯40度": dict(lat=40.0), "塀なし": dict(wall=0.0), "家の高さ5〜9m": dict(height=(5.0, 9.0)),
    "家を2m遠くに（3〜6m）": dict(gap=(3.0, 6.0)), "4つの側の全部に家": dict(four=True), "地面で調べる": dict(pot=0.0),
    "高さ60cmで調べる": dict(pot=0.6), "太陽が10度より上だけ": dict(low=10.0),
}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
FINE = {"10分刻み": dict(step=10.0), "2.5分刻み": dict(step=2.5), "1.25分刻み": dict(step=1.25), "場所を25cmおき": dict(grid=0.25)}
SUNKEYS = ("step", "grid", "pot", "lat", "low")
SUN_MAP = LinearSegmentedColormap.from_list("sun", ["#ffffff", GOLD])


def hours(days, seed=FIELD_SEED, runs=RUNS, each=False, **m):
    """場の決まり m を変えた庭の、日の当たる時間"""
    s = {k: m.pop(k) for k in list(m) if k in SUNKEYS}
    return sun_hours(field_yards(seed, runs, **m), days, each=each, **s)


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})


def draw_yard(ax, boxes, value, vmax, title, ring=None):
    """庭を上から見た図。北が上。value は置き場所ごとの時間"""
    im = ax.imshow(value, origin="lower", extent=(0, WIDE, 0, DEEP), cmap=SUN_MAP, vmin=0, vmax=vmax, zorder=1)
    for k, (w, e, s, n, h) in enumerate(boxes):
        if k == 0:
            ax.plot([w, e], [s, n], color=BROWN, lw=4, zorder=3)
        else:
            ax.add_patch(Rectangle((w, s), e - w, n - s, facecolor=BROWN, alpha=0.45, edgecolor=BROWN, zorder=2))
    if ring is not None:
        xs, ys = places(DEEP / value.shape[0])
        y, x = np.nonzero(ring)
        ax.scatter(xs[x], ys[y], s=26, facecolor="none", edgecolor=INK, lw=1.1, zorder=4)
    ax.text(1.0, 1.02, "↑北", transform=ax.transAxes, ha="right", va="bottom", fontsize=10)
    ax.set_xlim(-4, 12); ax.set_ylim(-4, 10); ax.set_aspect("equal"); ax.set_title(title, fontsize=11)
    ax.set_xlabel("東西（m）", fontsize=9); ax.set_ylabel("南北（m）", fontsize=9); ax.tick_params(labelsize=8)
    return im


SRC = "出典：作成者が置いた架空の庭（乱数の種 3777）"


LINE = 6.0
NAMES = ("1月", "3月", "6月")
PICK = (0, 2, 5)
COL = [BLUE, BLUE, GREEN, GREEN, GREEN, ORANGE, ORANGE, ORANGE, GREEN, GREEN, GREEN, BLUE]


def wrong(day, year, line=LINE):
    """庭ごとの、（選び違い・落とす・余計に選ぶ）場所の割合（%）。day・year は [庭, y, x]"""
    a, b = day >= line - 1e-9, year >= line - 1e-9
    return tuple(100 * v.mean((1, 2)) for v in (a != b, ~a & b, a & ~b))


def three(line=LINE, **m):
    h = hours(MONTHS, **m); y = h.mean(1)
    return [float(wrong(h[:, k], y, line)[0].mean()) for k in PICK]


def main():
    out = {"field_check": check()}
    yards = field_yards(); h = sun_hours(yards, MONTHS); year = h.mean(1)
    share = 100 * (year >= LINE - 1e-9).mean((1, 2))
    out["year_over_line_pct"] = mean_band(share)
    out["choose_all_wrong_pct"] = mean_band(100 - share)
    rows = []
    for k in range(12):
        w, lo, ex = wrong(h[:, k], year)
        b = mean_band(w)
        rows.append({"month": k + 1, "wrong_pct": b[0], "wrong_band_low": b[1], "wrong_band_high": b[2], "drop_pct": float(lo.mean()), "extra_pct": float(ex.mean()),
                     "over_line_that_day_pct": float(100 * (h[:, k] >= LINE - 1e-9).mean())})
    out["months"] = rows
    j, m, s = (wrong(h[:, k], year)[0] for k in PICK)
    out["diff_jan_minus_jun"], out["diff_jun_minus_mar"], out["diff_mar_minus_sep"] = mean_band(j - s), mean_band(s - m), mean_band(m - wrong(h[:, 8], year)[0])
    out["yards_order_jan_jun_mar_pct"] = float(100 * ((j > s) & (s > m)).mean())
    out["two_days"] = {n: mean_band(wrong(h[:, [a, b]].mean(1), year)[0]) for n, a, b in
                       (("4月と10月", 3, 9), ("1月と7月", 0, 6), ("6月と12月", 5, 11), ("3月と9月", 2, 8))}
    out["lines"] = [{"line_hours": L, "year_over_pct": float(100 * (year >= L - 1e-9).mean()),
                     **{n: float(wrong(h[:, k], year, L)[0].mean()) for n, k in zip(NAMES, PICK)}} for L in (5.0, 6.0, 7.0)]
    # 1年の平均を、12日でなく5日おきの73日で取る
    y73 = np.concatenate([sun_hours(yards[r:r + 20], np.arange(3, 366, 5)).mean(1) for r in range(0, RUNS, 20)])
    out["year_by_73_days"] = {"line_disagree_pct": float(100 * ((y73 >= LINE - 1e-9) != (year >= LINE - 1e-9)).mean()),
                              "year_over_pct": float(100 * (y73 >= LINE - 1e-9).mean()),
                              **{n: float(wrong(h[:, k], y73)[0].mean()) for n, k in zip(NAMES, PICK)}}
    rm = [three(seed=s) for s in REMAKE]
    out["remake"] = {"seeds": REMAKE, "values": rm, "range": {n: [min(v[i] for v in rm), max(v[i] for v in rm)] for i, n in enumerate(NAMES)}}
    base = [rows[k]["wrong_pct"] for k in PICK]
    out["modes"] = [dict(zip(("name",) + NAMES, [n] + v)) for n, v in [("共通の場", base)] + [(n, three(**m)) for n, m in MODES.items()]]
    out["fine"] = [dict(zip(("name",) + NAMES, [n] + v)) for n, v in [("5分刻み・50cmおき（主）", base)] + [(n, three(**m)) for n, m in FINE.items()]]
    # 図に使う庭：主な値と同じ順（1月＞6月＞3月）になる最初の庭
    pick = int(np.nonzero((j > s) & (s > m))[0][0])
    out["sample_yard"] = {"number_from_1": pick + 1, "wrong_pct": [float(v[pick]) for v in (j, m, s)], "year_over_pct": float(share[pick])}

    json.dump(out, open(RES / "a3785_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_month.csv", rows)
    write_csv(RES / "places.csv", [{"group": g, "name": r["name"], "jan_wrong_pct": r["1月"], "mar_wrong_pct": r["3月"], "jun_wrong_pct": r["6月"]}
                                   for g, t in (("決まりを1つ変える", out["modes"]), ("刻みを変える", out["fine"])) for r in t]
              + [{"group": "庭を作り直す", "name": f"種 {s_}", "jan_wrong_pct": v[0], "mar_wrong_pct": v[1], "jun_wrong_pct": v[2]} for s_, v in zip(REMAKE, rm)])
    write_csv(DATA / "per_yard.csv", [{"yard": r + 1, "year_over_pct": float(share[r]), "jan_wrong_pct": float(j[r]), "mar_wrong_pct": float(m[r]), "jun_wrong_pct": float(s[r])} for r in range(RUNS)])

    # ---- 図1：1か月ずつの選び違い ----
    fig, ax = plt.subplots(figsize=(9, 4.6)); x = np.arange(12)
    lo, ex = np.array([r["drop_pct"] for r in rows]), np.array([r["extra_pct"] for r in rows])
    ax.bar(x, lo, color=COL, width=0.7); ax.bar(x, ex, bottom=lo, color="white", edgecolor=COL, hatch="///", width=0.7)
    for i, r in enumerate(rows):
        ax.text(i, r["wrong_pct"] + 0.9, f"{round_half_up(r['wrong_pct'], 1):.1f}", ha="center", fontsize=10 if i in PICK else 9, fontweight="bold" if i in PICK else "normal")
    ax.axhline(out["choose_all_wrong_pct"][0], color=INK, ls=":", lw=1.2)
    ax.text(5.0, out["choose_all_wrong_pct"][0] + 0.9, f"全部の場所を選んだときの選び違い {round_half_up(out['choose_all_wrong_pct'][0], 1):.1f}%", ha="center", fontsize=9)
    ax.bar(0, 0, color=GRAY, label="落とす（1年では6時間以上なのに選ばない）"); ax.bar(0, 0, color="white", edgecolor=GRAY, hatch="///", label="余計に選ぶ（1年では6時間に届かない）")
    ax.legend(fontsize=9, frameon=False, loc="upper center"); ax.set_ylim(0, 62)
    ax.set_xticks(x); ax.set_xticklabels([f"{i + 1}月" for i in x]); ax.set_ylabel("選び違える場所（%）"); ax.set_xlabel("6時間以上かを決めた日（各月の15日）")
    ax.set_title("1日だけで「6時間以上」を決めたときの選び違い（この場の300の庭）")
    save(fig, "a3785_by_month.png", SRC + "。青＝冬、緑＝春と秋、だいだい＝夏")

    # ---- 図2：1つの庭の地図 ----
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.6), layout="constrained"); vmax = 14
    for ax, v, t in zip(axes.flat, [year[pick]] + [h[pick, k] for k in PICK], ["1年の平均"] + [f"{n}15日" for n in NAMES]):
        im = draw_yard(ax, yards[pick], v, vmax, t, ring=v >= LINE - 1e-9)
    fig.colorbar(im, ax=axes, shrink=0.6, label="日の当たる時間（時間）")
    fig.suptitle(f"輪＝6時間以上の場所（{pick + 1}番目の庭。茶色の線＝塀、茶色の面＝家）", fontsize=13)
    save(fig, "a3785_map.png", SRC + "。選び違いの多い順が300の庭の平均と同じになる、最初の庭")

    # ---- 図3：決まりを1つ変える ----
    fig, ax = plt.subplots(figsize=(8.6, 5.2)); t = out["modes"]; y = np.arange(len(t))[::-1]
    for n, c, mk in zip(NAMES, (BLUE, GREEN, ORANGE), "osD"):
        ax.scatter([r[n] for r in t], y, color=c, marker=mk, s=52, label=f"{n}15日", zorder=3)
    ax.axhspan(len(t) - 1.5, len(t) - 0.5, color="#f1f0ec", zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([r["name"] for r in t]); ax.set_xlim(0, 60); ax.grid(axis="x", color="#e4e3de", zorder=0)
    ax.set_xlabel("選び違える場所（%）"); ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=3)
    ax.set_title("塀のない庭では、6月の選び違いが3月より少ない")
    save(fig, "a3785_places.png", SRC, y=-0.06)


if __name__ == "__main__":
    main()
