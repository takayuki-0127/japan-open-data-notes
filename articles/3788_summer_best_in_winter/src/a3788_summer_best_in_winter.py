"""3788 夏にいちばん日の当たる場所に鉢を置いたままにすると、冬には、その庭でいちばん当たる場所より何時間短くなるのか？（植木の日当たり）

300の架空の庭で、夏のいちばんの場所（同じ値で並ぶ場所は冬の時間を平均する）の冬の時間と、冬のいちばんの時間を比べる。
この場面だけの乱数はない。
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


def best(h):
    """いちばん長い場所のしるし（同じ値は全部）。h は [庭, 場所]"""
    return h >= h.max(1, keepdims=True) - 1e-9


def average_at(v, mark):
    """しるしの付いた場所の v の、庭ごとの平均"""
    return (v * mark).sum(1) / mark.sum(1)


def losses(**m):
    """（夏のいちばんの場所の、冬の損、冬のいちばんの場所の、夏の損、夏のいちばんで並ぶ場所の数）"""
    h = hours((WINTER, SUMMER), **m); h = h.reshape(len(h), 2, -1); w, s = h[:, 0], h[:, 1]
    return float((w.max(1) - average_at(w, best(s))).mean()), float((s.max(1) - average_at(s, best(w))).mean()), float(best(s).sum(1).mean())


def main():
    out = {"field_check": check()}
    yards = field_yards(); g = sun_hours(yards, (WINTER, SUMMER) + MONTHS); h = g.reshape(RUNS, 14, -1)
    w, s, year = h[:, 0], h[:, 1], h[:, 2:].mean(1)
    bs, bw = best(s), best(w)
    at = average_at(w, bs); lost = w.max(1) - at; back = s.max(1) - average_at(s, bw)
    out["main"] = {"winter_at_summer_best": mean_band(at), "winter_best": mean_band(w.max(1)), "loss": mean_band(lost), "loss_q10_50_90": [float(q_inv(lost, q)) for q in (.1, .5, .9)],
                   "loss_zero_yards_pct": float(100 * (lost < 1e-9).mean()), "loss_2h_or_more_yards_pct": float(100 * (lost >= 2 - 1e-9).mean()),
                   "summer_best": mean_band(s.max(1)), "summer_at_winter_best": mean_band(average_at(s, bw)), "loss_back": mean_band(back), "loss_minus_back": mean_band(lost - back),
                   "winter_yard_mean": mean_band(w.mean(1)), "summer_yard_mean": mean_band(s.mean(1)),
                   "summer_best_places": float(bs.sum(1).mean()), "winter_best_places": float(bw.sum(1).mean()), "yards_one_place_best_both_pct": float(100 * (bs & bw).any(1).mean())}
    lo, hi = np.where(bs, w, 99).min(1), np.where(bs, w, -1).max(1)
    i0 = bs.argmax(1); i1 = bs.shape[1] - 1 - bs[:, ::-1].argmax(1); r = np.arange(RUNS)
    line19 = np.sort(s, axis=1)[:, [-19]]; top = s >= line19 - 1e-9      # 19番目と同じ値の場所は全部入れる
    out["summer_top19_places"] = float(top.sum(1).mean())
    pick = [("並んだ場所の平均（主）", at), ("並んだ中で、冬にいちばん短い場所", lo), ("並んだ中で、冬にいちばん長い場所", hi),
            ("南の列の西から順に見て、最初の1か所", w[r, i0]), ("北の列の東から順に見て、最初の1か所", w[r, i1]), ("夏の上位19か所（1割）の平均。19番目と同じ値の場所は全部入れる", average_at(w, top))]
    out["tie_rules"] = [{"name": n, "winter_hours": mean_band(v), "loss": mean_band(w.max(1) - v)} for n, v in pick]
    by = average_at(year, best(year)); aty = average_at(w, best(year))
    out["other_places"] = {"winter_at_year_best": mean_band(aty), "winter_loss_at_year_best": mean_band(w.max(1) - aty),
                           "summer_at_year_best": mean_band(average_at(s, best(year))), "summer_loss_at_year_best": mean_band(s.max(1) - average_at(s, best(year)))}
    xs, ys = places(); Y = np.repeat(ys, len(xs))[None]
    out["distance_from_wall_m"] = {"summer_best": mean_band(average_at(Y * np.ones_like(w), bs)), "winter_best": mean_band(average_at(Y * np.ones_like(w), bw))}
    rm = [losses(seed=k) for k in REMAKE]
    out["remake"] = {"seeds": REMAKE, "loss": [v[0] for v in rm], "loss_back": [v[1] for v in rm], "loss_range": [min(v[0] for v in rm), max(v[0] for v in rm)], "back_range": [min(v[1] for v in rm), max(v[1] for v in rm)]}
    base = (float(lost.mean()), float(back.mean()), float(bs.sum(1).mean())); key = ("loss", "loss_back", "summer_best_places")
    out["modes"] = [{"name": n, **dict(zip(key, v))} for n, v in [("共通の場", base)] + [(n, losses(**m)) for n, m in MODES.items()]]
    out["fine"] = [{"name": n, **dict(zip(key, v))} for n, v in [("5分刻み・50cmおき（主）", base)] + [(n, losses(**m)) for n, m in FINE.items()]]
    med = float(q_inv(lost, .5)); k = 0      # 図の庭：1番目の庭が平均と同じ向き（夏のいちばんの場所の冬が、冬のいちばんより短い）なら使う
    while not (lost[k] > 0 and back[k] > 0):
        k += 1
    out["sample_yard"] = {"number_from_1": k + 1, "winter_at_summer_best": float(at[k]), "winter_best": float(w[k].max()), "loss": float(lost[k]), "summer_best_places": int(bs[k].sum()), "winter_best_places": int(bw[k].sum())}

    json.dump(out, open(RES / "a3788_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "tie_rules.csv", [{"rule": a["name"], "winter_hours": a["winter_hours"][0], "loss_hours": a["loss"][0], "loss_band_low": a["loss"][1], "loss_band_high": a["loss"][2]} for a in out["tie_rules"]])
    write_csv(RES / "places.csv", [{"group": g_, **a} for g_, t in (("決まりを1つ変える", out["modes"]), ("刻みを変える", out["fine"])) for a in t]
              + [{"group": "庭を作り直す", "name": f"種 {q}", **dict(zip(key, v))} for q, v in zip(REMAKE, rm)])
    write_csv(DATA / "per_yard.csv", [{"yard": i + 1, "winter_best": float(w[i].max()), "winter_at_summer_best": float(at[i]), "loss": float(lost[i]), "summer_best": float(s[i].max()), "summer_at_winter_best": float(s[i].max() - back[i]),
                                       "loss_back": float(back[i]), "summer_best_places": int(bs[i].sum())} for i in range(RUNS)])

    # ---- 図1：冬と夏の時間 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5)); M, O = out["main"], out["other_places"]
    for ax, c, n, v in ((axes[0], BLUE, "冬（12月21日）", (("冬のいちばん\nの場所", M["winter_best"]), ("1年の平均の\nいちばんの場所", O["winter_at_year_best"]), ("夏のいちばん\nの場所", M["winter_at_summer_best"]), ("庭の平均", M["winter_yard_mean"]))),
                        (axes[1], ORANGE, "夏（6月21日）", (("夏のいちばん\nの場所", M["summer_best"]), ("1年の平均の\nいちばんの場所", O["summer_at_year_best"]), ("冬のいちばん\nの場所", M["summer_at_winter_best"]), ("庭の平均", M["summer_yard_mean"])))):
        for i, (_, b) in enumerate(v):
            ax.bar(i, b[0], color=c, width=0.6, alpha=1 if i != 3 else 0.45); ax.plot([i, i], b[1:], color=INK, lw=1.2)
            ax.text(i, b[2] + 0.15, f"{round_half_up(b[0], 2):.2f}", ha="center", fontsize=10)
        ax.set_xticks(range(4)); ax.set_xticklabels([a for a, _ in v], fontsize=9); ax.set_ylim(0, 14.5); ax.set_ylabel("日の当たる時間（時間）"); ax.set_title(n)
    fig.suptitle("片方の季節のいちばんに合わせると、もう片方の季節で平均1〜2時間短い", y=1.02)
    save(fig, "a3788_winter_summer.png", SRC + "、300の庭の平均。黒い線は平均の幅")

    # ---- 図2：庭ごとの差 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.2)); ax.hist(lost, bins=np.arange(0, np.ceil(lost.max() * 2) / 2 + 0.51, 0.5), color=LIGHT, edgecolor=BLUE)
    top = ax.get_ylim()[1]
    for v, t, ha in ((med, f"真ん中の庭 {round_half_up(med, 2):.2f}", "right"), (M["loss"][0], f"平均 {round_half_up(M['loss'][0], 2):.2f}", "left")):
        ax.axvline(v, color=INK, ls="--" if ha == "left" else ":", lw=1.3); ax.text(v + (0.06 if ha == "left" else -0.06), top * 1.03, t, ha=ha, fontsize=9.5)
    ax.set_ylim(0, top * 1.12); ax.set_xlim(0, None); ax.set_xlabel("冬のいちばんより短い時間（時間、30分ごと）"); ax.set_ylabel("庭の数"); ax.set_title("夏のいちばんの場所の、冬の足りない時間は庭でちがう")
    save(fig, "a3788_per_yard.png", SRC + "。夏のいちばんが並ぶときは、その場所の平均")

    # ---- 図3：1つの庭の地図 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained")
    im = draw_yard(axes[0], yards[k], g[k, 1], 14, "夏（6月21日）。輪＝夏のいちばん", ring=bs[k].reshape(g.shape[2:]))
    draw_yard(axes[1], yards[k], g[k, 0], 14, "冬（12月21日）。輪＝冬のいちばん", ring=bw[k].reshape(g.shape[2:]))
    iy, ix = np.nonzero(bs[k].reshape(g.shape[2:])); xs, ys = places()
    axes[1].scatter(xs[ix], ys[iy], s=60, marker="s", facecolor="none", edgecolor=ORANGE, lw=1.8, zorder=5)
    fig.colorbar(im, ax=axes, shrink=0.8, label="日の当たる時間（時間）")
    fig.suptitle(f"{k + 1}番目の庭（茶色の線＝塀、茶色の面＝家、だいだいの四角＝夏のいちばんの場所）", fontsize=12)
    save(fig, "a3788_map.png", SRC)

    # ---- 図4：決まりを1つ変える ----
    fig, ax = plt.subplots(figsize=(8.8, 5.0)); t = out["modes"]; y = np.arange(len(t))[::-1]
    ax.axhspan(len(t) - 1.5, len(t) - 0.5, color="#f1f0ec", zorder=0)
    ax.scatter([a["loss"] for a in t], y, color=BLUE, s=52, zorder=3, label="夏のいちばんに置いたときの、冬の足りない時間")
    ax.scatter([a["loss_back"] for a in t], y, color=ORANGE, marker="D", s=46, zorder=3, label="冬のいちばんに置いたときの、夏の足りない時間")
    ax.set_yticks(y); ax.set_yticklabels([a["name"] for a in t]); ax.set_xlim(0, 2.8); ax.grid(axis="x", color="#e4e3de", zorder=0)
    ax.set_xlabel("その季節のいちばんより短い時間（時間）"); ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.45, -0.32)); ax.set_title("どの決まりでも、両方の季節で足りない時間が残る")
    save(fig, "a3788_places.png", SRC, y=-0.09)


if __name__ == "__main__":
    main()
